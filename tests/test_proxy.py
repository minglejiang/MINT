"""MINT's proxy: its horizon, its declaration, its fingerprint, and what the base receives."""
from pathlib import Path
import types

import numpy as np
import pytest

from mint import proxy
from mint.router import GROUPS, RouteConfig, RoutedInput

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_config.json"
ROLES = {"third_person": ("view_left", "view_right"), "wrist": ("view_wrist",)}
CAMERAS = ("view_left", "view_right", "view_wrist")


def base_identity(**overrides):
    identity = {
        "ok": True, "protocol": "mcr-policy-v1", "model_id": "base", "model_revision": "deadbeef",
        "inventory_sha256": "a" * 64, "policy_visible_cameras": list(CAMERAS),
        "availability_consumed_by_policy": True, "predicted_action_chunk": 16,
        "native_execution_horizon": 16, "action_dimension": 12, "stateful_policy": False,
        "reset_semantics": "stateless", "policy_determinism": "deterministic",
        "training_regime": "availability-aware fine-tune",
        "runtime_fingerprint": {"x": 1},
    }
    identity.update(overrides)
    return identity


def routed(logical, images):
    return RoutedInput(images=images, logical_availability=logical, trace={})


def test_execution_horizon_follows_the_base_or_an_explicit_override():
    base = base_identity()
    assert proxy.resolve_execution_horizon(base, "base") == 16
    assert proxy.resolve_execution_horizon(base, "8") == 8
    for value in ("17", "0"):
        with pytest.raises(RuntimeError, match="must be in"):
            proxy.resolve_execution_horizon(base, value)


def test_the_declaration_keeps_the_base_interface_and_discloses_the_router():
    suites = {field: f"suite_{index}" for index, field in enumerate(proxy.SUITE_FIELDS.values())}
    declared = proxy.declaration(base_identity(adaptation_recipe="a recipe", **suites), horizon=8, roles=ROLES)
    assert declared["model_id"] == "base+mint" and declared["policy_visible_cameras"] == list(CAMERAS)
    assert declared["predicted_action_chunk"] == 16 and declared["action_dimension"] == 12
    assert declared["native_execution_horizon"] == 8
    assert declared["stateful_policy"] is True and declared["reset_semantics"] == "clears_all_state"
    assert declared["availability_consumed_by_policy"] is True
    assert declared["training_regime"] == f"availability-aware fine-tune; {proxy.WRAPPER_DISCLOSURE}"
    assert declared["adaptation_recipe"] == f"a recipe; {proxy.WRAPPER_DISCLOSURE}"
    assert declared["policy_determinism"] == "deterministic"
    assert all(declared[field] == value for field, value in suites.items())
    # The weights, the revision and the runtime fingerprint are the template's to add.
    assert not set(declared) & {"ok", "model_revision", "runtime_fingerprint", "inventory_sha256",
                                "checkpoint_sha256"}
    plain = proxy.declaration(base_identity(), horizon=16, roles=ROLES, model_id="custom")
    assert plain["model_id"] == "custom" and plain["adaptation_recipe"] == proxy.WRAPPER_DISCLOSURE
    cached = proxy.declaration(base_identity(stateful_policy=True, reset_semantics="clears_policy_state_only"),
                               horizon=8, roles=ROLES)
    assert cached["reset_semantics"] == "clears_policy_state_only"


def test_the_runtime_fingerprint_holds_both_bound_parts_of_the_base_identity():
    identity = base_identity(upstream={"git_commit": "c" * 40})
    policy = proxy.MintPolicy(types.SimpleNamespace(server_identity=identity), config=RouteConfig.load(CONFIG_PATH),
                              horizon=8, roles=ROLES, connect_world=lambda: None, route_log=proxy.RouteLog(None),
                              log=print)
    assert policy.runtime_facts()["mint_base"] == proxy.identity_parts(identity)


def test_the_revision_composes_the_base_revision_and_requires_it():
    assert proxy.composed_revision(base_identity(), "0123456") == "deadbeef+mint@0123456"
    with pytest.raises(SystemExit, match="announces no model_revision"):
        proxy.composed_revision(base_identity(model_revision=None), "0123456")


def test_the_roles_are_those_of_the_platform_the_declared_cameras_identify():
    platforms = list(proxy.SUITE_FIELDS)
    for platform in platforms:
        roles = proxy.roles_for(platform)
        cameras = [camera for group in GROUPS for camera in roles[group]]
        assert proxy.platform_roles(cameras) == {group: tuple(roles[group]) for group in GROUPS}
    shared = set.intersection(*({camera for group in GROUPS for camera in proxy.roles_for(platform)[group]}
                                for platform in platforms))
    for cameras in (["view_left"], sorted(shared)):
        with pytest.raises(SystemExit, match="identify one platform"):
            proxy.platform_roles(cameras)


def test_forwarding_keeps_real_frames_serves_generated_ones_and_marks_the_rest_missing():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    generated = np.ones((4, 4, 3), dtype=np.uint8)
    message = {
        "type": "act", "step": 24, "language": "open", "robot_state": [0.0],
        "cameras": {"view_left": frame, "view_right": frame, "view_wrist": None},
        "availability": {"view_left": True, "view_right": True, "view_wrist": False},
    }
    granted = routed({"third_person": True, "wrist": True}, {"view_wrist": generated})
    forwarded, kinds = proxy.forward_observation(message, granted, ROLES)
    assert kinds == {"view_left": "real", "view_right": "real", "view_wrist": "generated"}
    assert forwarded["cameras"]["view_left"] is frame
    assert np.array_equal(forwarded["cameras"]["view_wrist"], generated)
    assert forwarded["availability"]["view_wrist"] is True
    assert forwarded["language"] == "open" and forwarded["step"] == 24

    withdrawn = routed({"third_person": True, "wrist": False}, {})
    forwarded, kinds = proxy.forward_observation(message, withdrawn, ROLES)
    assert kinds["view_wrist"] == "missing"
    assert forwarded["cameras"]["view_wrist"] is None and forwarded["availability"]["view_wrist"] is False

    # A camera the base does not declare reaches it as the kernel sent it.
    forwarded, kinds = proxy.forward_observation(message, granted, ROLES, base_cameras=("view_left", "view_right"))
    assert kinds["view_wrist"] == "unseen" and forwarded["cameras"]["view_wrist"] is None


def test_forwarding_refuses_a_frame_that_contradicts_its_availability_flag():
    frame = np.zeros((4, 4, 3), dtype=np.uint8)
    message = {
        "cameras": {"view_left": frame, "view_right": frame, "view_wrist": frame},
        "availability": {"view_left": True, "view_right": True, "view_wrist": False},
    }
    with pytest.raises(ValueError, match="marked unavailable but carries a frame"):
        proxy.forward_observation(message, routed({"third_person": True, "wrist": False}, {}), ROLES)
    message["cameras"]["view_wrist"] = None
    message["availability"]["view_wrist"] = True
    with pytest.raises(ValueError, match="marked available but carries no frame"):
        proxy.forward_observation(message, routed({"third_person": True, "wrist": True}, {}), ROLES)
    message["availability"]["view_wrist"] = False
    with pytest.raises(RuntimeError, match="produced no frame"):
        proxy.forward_observation(message, routed({"third_person": True, "wrist": True}, {}), ROLES)
