"""The router and the world-model route's client, on the CPU."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from multiprocessing import AuthenticationError
from multiprocessing.connection import Listener
from pathlib import Path
import threading
import time
from typing import Any, NamedTuple, Optional, Sequence

import numpy as np
from PIL import Image
import pytest

from mint.router import GROUPS, MintRouter, RouteConfig, RoutedInput, classify_missing, is_infrastructure_failure
from mint.world_model import TimedRPCClient, WorldModel, WorldPrediction, WorldRPCTimeout, resize_generated


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "route_config.json"
H = W = 64
THIRD_CAMERAS = ("view_left", "view_right")
WRIST_CAMERA = "view_wrist"
CAMERAS = (*THIRD_CAMERAS, WRIST_CAMERA)
ROLES = {"third_person": THIRD_CAMERAS, "wrist": (WRIST_CAMERA,)}
CHUNK = np.zeros((50, 12), dtype=np.float32)


def frame(shift: int, seed: int = 0) -> np.ndarray:
    """A textured frame moved by ``shift`` pixels, which flow can follow."""
    rng = np.random.default_rng(seed)
    texture = rng.integers(40, 220, size=(H, W + 64, 3), dtype=np.uint8)
    texture = np.repeat(np.repeat(texture[::4, ::4], 4, axis=0), 4, axis=1)[:H, :W + 64]
    return np.ascontiguousarray(texture[:, shift:shift + W])


def state(eef=(0.0, 0.0, 0.0), base=(0.0, 0.0, 0.0)) -> np.ndarray:
    return np.asarray([*eef, 0, 0, 0, 1, *base, 0, 0, 0, 1, 0.02, 0.02], dtype=np.float32)


def observation(step: int, missing: Sequence[str] = (), *, shift: Optional[int] = None,
                eef=(0.0, 0.0, 0.0)) -> dict[str, Any]:
    shift = step // 8 if shift is None else shift
    cameras = {camera: (None if camera in missing else frame(shift, seed=index))
               for index, camera in enumerate(CAMERAS)}
    return {"step": step, "cameras": cameras,
            "availability": {camera: camera not in missing for camera in CAMERAS},
            "robot_state": state(eef=eef), "language": "open the drawer"}


def digest(array: Any) -> tuple[str, tuple[int, ...], str]:
    """An array by its dtype, shape and content."""
    array = np.ascontiguousarray(array)
    return array.dtype.str, array.shape, hashlib.sha256(array.tobytes()).hexdigest()


class FakeWorld(WorldModel):
    """A world model with set predictions; it records every call."""

    def __init__(self, *, innovation: float = 0.05, ood: float = 0.0,
                 translation: float = 0.02, rotation: float = 0.0) -> None:
        self.innovation = innovation
        self.metadata = {"metric_semantics": "normalized_temporal_innovation_not_uncertainty",
                         "state_ood_fraction": ood, "translation_horizon_m": translation,
                         "rotation_horizon_rad": rotation}
        self.received: list[tuple] = []     # every call, its arrays as digests
        self.generations = 0                # predictions since the last reset

    def reset(self, trusted_frames, state, *, seed=None) -> None:
        assert set(trusted_frames) == set(CAMERAS)
        self.generations = 0
        self.received.append(("reset", {camera: digest(image) for camera, image in trusted_frames.items()},
                              digest(state), seed))

    def step(self, *, visible_frames, unavailable, state, chunk, instruction) -> WorldPrediction:
        assert set(visible_frames).isdisjoint(unavailable)
        assert chunk.shape[0] >= 8
        self.received.append(("step", {camera: digest(image) for camera, image in visible_frames.items()},
                              tuple(unavailable), digest(state), digest(chunk), instruction))
        self.generations += 1
        generated = {camera: np.full((48, 96, 3), 128 + 10 * self.generations, dtype=np.uint8)
                     for camera in unavailable}
        # A static view, which the router compares with what the cameras deliver.
        validation = {camera: np.asarray(image).copy() for camera, image in visible_frames.items()}
        return WorldPrediction(frames=generated,
                               innovation={camera: self.innovation for camera in unavailable},
                               metadata=dict(self.metadata), validation_frames=validation)

    def received_in(self, kind: str) -> list[tuple]:
        """What each ``"reset"`` or ``"step"`` received."""
        return [call[1:] for call in self.received if call[0] == kind]


class FailingWorld(FakeWorld):
    """Its ``step`` raises ``errors`` in order before it works."""

    def __init__(self, errors, **kwargs) -> None:
        super().__init__(**kwargs)
        self.errors = list(errors)

    def step(self, **kwargs) -> WorldPrediction:
        if self.errors:
            raise self.errors.pop(0)
        return super().step(**kwargs)


def with_third_cap(config: RouteConfig, cap: int) -> RouteConfig:
    """The shipped config with another generation cap."""
    return dataclasses.replace(config, world_model=dataclasses.replace(config.world_model, third_max_generations=cap))


def make_router(world: Optional[WorldModel] = None, *, config: Optional[RouteConfig] = None,
                **kwargs) -> tuple[MintRouter, list[str]]:
    config = config or RouteConfig.load(CONFIG_PATH)
    if world is None:
        config = config.without_world_model()
    logs: list[str] = []
    router = MintRouter(config, roles=ROLES, replan_steps=8, world=world, log=logs.append, **kwargs)
    return router, logs


def run_healthy_prefix(router: MintRouter, until: int, start: int = 0) -> None:
    """Healthy queries on the replan grid, from ``start`` to below ``until``."""
    for step in range(start, until, 8):
        routed = router.route(**observation(step))
        assert routed.logical_availability == {"third_person": True, "wrist": True}
        assert all(np.array_equal(routed.images[c], observation(step)["cameras"][c]) for c in CAMERAS)


def third_outage(router: MintRouter, steps, **kwargs) -> list[tuple[RoutedInput, Optional[dict[str, Any]]]]:
    """The queries of ``steps`` without the third-person cameras, and each note."""
    results = []
    for step in steps:
        routed = router.route(**observation(step, missing=list(THIRD_CAMERAS), **kwargs))
        results.append((routed, router.after_policy(step, CHUNK)))
    return results


# --------------------------------------------------------------------------- #
# The route config and the missing states
# --------------------------------------------------------------------------- #
def test_config_loads_the_shipped_values():
    config = RouteConfig.load(CONFIG_PATH)
    assert config.sections == {"wrist_missing": "lightweight", "agentview_missing": "world_model",
                               "all_vision_missing": "lightweight"}
    assert config.lightweight.min_generate_prefix_steps == 64
    assert (config.lightweight.wrist_flow_confidence_threshold,
            config.lightweight.third_flow_confidence_threshold) == (0.05, 0.08)
    assert (config.lightweight.wrist_translation_budget_m,
            config.lightweight.wrist_rotation_budget_rad) == (0.15, 0.70)
    assert config.world_model.third_max_generations == 8
    degraded = config.without_world_model()
    assert degraded.sections["agentview_missing"] == "structural"
    with pytest.raises(ValueError):
        MintRouter(config, roles=ROLES, replan_steps=8)


@pytest.mark.parametrize("block, key", [("world_model", "third_max_generation"), (None, "motions")])
def test_a_route_config_with_an_unknown_key_is_refused(tmp_path, block, key):
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    (payload[block] if block else payload)[key] = 4
    path = tmp_path / "route.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown keys"):
        RouteConfig.load(path)


def test_classify_and_motion_slices():
    assert classify_missing([WRIST_CAMERA], ROLES) == "wrist_missing"
    assert classify_missing(list(THIRD_CAMERAS), ROLES) == "agentview_missing"
    assert classify_missing(list(CAMERAS), ROLES) == "all_vision_missing"
    # Partial combinations.
    assert classify_missing([THIRD_CAMERAS[0]], ROLES) == "partial"
    assert classify_missing([WRIST_CAMERA, THIRD_CAMERAS[1]], ROLES) == "partial"
    assert RouteConfig.load(CONFIG_PATH).route_for("partial") == "structural"
    assert classify_missing([], ROLES) is None
    motion = RouteConfig.load(CONFIG_PATH).motion
    vector = state(eef=(1, 2, 3), base=(4, 5, 6))
    assert vector[slice(*motion.end_effector_position)].tolist() == [1, 2, 3]
    assert vector[slice(*motion.base_position)].tolist() == [4, 5, 6]
    assert motion.state_length() == 14


# --------------------------------------------------------------------------- #
# Queries
# --------------------------------------------------------------------------- #
def test_step_must_not_go_backwards_within_an_episode():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    router.route(**observation(8))
    with pytest.raises(RuntimeError, match="query interval -8"):
        router.route(**observation(0))


def test_query_interval_must_match_the_declared_execution_profile():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    router.route(**observation(0))
    with pytest.raises(RuntimeError, match="8 actions are executed per query"):
        router.route(**observation(5))          # a kernel that replans at 5
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    router.route(**observation(0))
    with pytest.raises(RuntimeError, match="8 actions are executed per query"):
        router.route(**observation(16))         # more actions executed than declared
    # An early re-query is accepted when the availability changed, a late one never.
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 17)              # 0, 8, 16
    router.route(**observation(19, missing=[WRIST_CAMERA]))     # onset re-query
    router.route(**observation(27, missing=[WRIST_CAMERA]))
    router.route(**observation(30))                              # recovery, 3 steps later: accepted
    with pytest.raises(RuntimeError, match="8 actions are executed per query"):
        router.route(**observation(33))         # no change, off the grid
    # A refused query leaves the episode where it was.
    assert router.route(**observation(38)).trace["step"] == 38


def test_a_loss_after_an_unqueried_return_is_an_early_re_query():
    """The kernel re-queries at every loss, also of a camera that returned in between."""
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 17)                                  # 0, 8, 16
    router.route(**observation(19, missing=[WRIST_CAMERA]))         # onset re-query
    router.route(**observation(27, missing=[WRIST_CAMERA]))         # back at 30 without a query, lost again at 33
    assert router.route(**observation(33, missing=[WRIST_CAMERA])).trace["step"] == 33


def test_onset_and_minimum_prefix_from_act_step():
    """Both count from the kernel's re-query, off the replan grid."""
    router, _ = make_router()
    router.reset(seed=7, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    routed = router.route(**observation(299, missing=[WRIST_CAMERA]))
    trace = routed.trace
    assert (trace["onset_step"], trace["failure_state"], trace["section"]) == (299, "wrist_missing", "lightweight")
    assert trace["group_onsets"] == {"third_person": None, "wrist": 299}
    assert routed.logical_availability == {"third_person": True, "wrist": True}
    assert routed.images[WRIST_CAMERA].shape == (H, W, 3) and routed.images[WRIST_CAMERA].mean() > 10
    reasons = {0: trace["groups"]["wrist"]["reason"]}
    for step in range(307, 299 + 72, 8):
        routed = router.route(**observation(step, missing=[WRIST_CAMERA]))
        reasons[step - 299] = routed.trace["groups"]["wrist"]["reason"]
    assert all(reasons[age] == "minimum_generated_prefix" for age in range(0, 64, 8))
    assert reasons[64] == "wrist_motion_within_budget"


# --------------------------------------------------------------------------- #
# The lightweight route
# --------------------------------------------------------------------------- #
def test_the_wrist_stays_generated_while_its_flow_and_motion_checks_pass():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=1, official_horizon=400)
    run_healthy_prefix(router, 200)
    reasons = []
    for step in range(200, 400, 8):
        routed = router.route(**observation(step, missing=[WRIST_CAMERA], shift=25))
        reasons.append(routed.trace["groups"]["wrist"]["reason"])
        assert routed.trace["groups"]["wrist"]["outcome"] == "generated"
    # Still generated at age 192.
    assert reasons[-1] == "wrist_motion_within_budget"
    assert not router.episode_summary()["groups"]["wrist"]["withdrawn"]


def test_unreliable_flow_withdraws_the_group_and_names_the_camera():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 289)
    # The last healthy view moves 12 pixels: the warp soon leaves the image.
    router.route(**observation(296, shift=48))
    for step in range(299, 299 + 72, 8):
        routed = router.route(**observation(step, missing=[WRIST_CAMERA], shift=48))
    wrist = routed.trace["groups"]["wrist"]
    assert (wrist["outcome"], wrist["reason"], wrist["camera"]) == ("missing", "flow_unreliable", WRIST_CAMERA)
    assert wrist["threshold"] == 0.05 and wrist["confidence"] < 0.05
    assert wrist["confidence"] == pytest.approx(wrist["flow"][WRIST_CAMERA]["confidence"], abs=1e-6)
    assert routed.logical_availability["wrist"] is False and WRIST_CAMERA not in routed.images
    group = router.episode_summary()["groups"]["wrist"]
    assert (group["withdrawn"], group["withdraw_step"], group["withdraw_reason"]) == (True, 363, "flow_unreliable")


def test_motion_budget_withdraws_after_minimum_prefix():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=2, official_horizon=900)
    run_healthy_prefix(router, 400)
    wrist = {}
    for index, step in enumerate(range(400, 560, 8)):
        # 0.05 m of end-effector travel per query.
        routed = router.route(**observation(step, missing=[WRIST_CAMERA], shift=50,
                                            eef=(0.05 * index, 0.0, 0.0)))
        wrist[step - 400] = routed.trace["groups"]["wrist"]
    # Above the 0.15 m budget, which is not checked in the prefix.
    assert wrist[56]["reason"] == "minimum_generated_prefix"
    assert wrist[64]["reason"] == "wrist_translation_budget_exhausted"
    assert wrist[64]["translation"] == pytest.approx(0.4, abs=1e-6) and wrist[64]["budget"] == 0.15
    assert wrist[72]["reason"] == "withdrawn_latched"


def test_motion_budget_is_not_charged_for_the_onset_delta():
    """The motion up to the onset query is healthy motion."""
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=2, official_horizon=900)
    run_healthy_prefix(router, 400)
    # A large jump at the onset query.
    routed = router.route(**observation(397, missing=[WRIST_CAMERA], shift=50, eef=(1.0, 0.0, 0.0)))
    assert routed.trace["onset_step"] == 397
    assert routed.trace["motion"]["eef_translation"] == 0.0
    routed = router.route(**observation(405, missing=[WRIST_CAMERA], shift=50, eef=(1.03, 0.0, 0.0)))
    assert routed.trace["motion"]["eef_translation"] == pytest.approx(0.03, abs=1e-6)
    # Past the minimum prefix only the motion since the onset counts.
    for step in range(413, 397 + 80, 8):
        routed = router.route(**observation(step, missing=[WRIST_CAMERA], shift=50, eef=(1.03, 0.0, 0.0)))
    assert routed.trace["groups"]["wrist"]["reason"] == "wrist_motion_within_budget"


def test_staggered_failure_charges_each_group_from_its_own_onset():
    """The agentviews fail at 299, the wrist at 315."""
    router, _ = make_router()
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    for step, eef in ((299, 0.0), (307, 0.06)):
        router.route(**observation(step, missing=list(THIRD_CAMERAS), shift=37, eef=(eef, 0.0, 0.0)))
    # 0.12 m before the wrist's onset, 0.10 m after it.
    for index, step in enumerate(range(315, 315 + 72, 8)):
        routed = router.route(**observation(step, missing=list(CAMERAS), shift=37,
                                            eef=(0.12 + 0.0125 * index, 0.0, 0.0)))
    assert routed.trace["group_onsets"] == {"third_person": 299, "wrist": 315}
    assert routed.trace["motion"]["eef_translation"] == pytest.approx(0.22, abs=1e-6)    # above the wrist's 0.15
    assert routed.trace["groups"]["wrist"]["reason"] == "wrist_motion_within_budget"


def test_a_robot_without_a_mobile_base_is_charged_its_end_effector_motion(tmp_path):
    """Its base pairs are null, and its state ends after the end effector."""
    payload = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    payload["motion"].update(base_position=None, base_rotation=None)
    path = tmp_path / "route.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    router, _ = make_router(config=RouteConfig.load(path))
    router.reset(seed=1, task="task", episode_index=2, official_horizon=900)

    def short(step, missing=(), **kwargs):
        query = observation(step, missing, **kwargs)
        query["robot_state"] = query["robot_state"][:7]
        return query

    for step in range(0, 400, 8):
        router.route(**short(step))
    reasons = {}
    for index, step in enumerate(range(400, 560, 8)):
        routed = router.route(**short(step, [WRIST_CAMERA], shift=50, eef=(0.05 * index, 0.0, 0.0)))
        reasons[step - 400] = routed.trace["groups"]["wrist"]["reason"]
    assert reasons[64] == "wrist_translation_budget_exhausted"
    assert routed.trace["motion"]["base_translation"] == 0.0
    with pytest.raises(ValueError, match="motion slices read 7"):
        router.route(**{**short(560), "robot_state": np.zeros(6, dtype=np.float32)})


def test_all_vision_missing_routes_both_groups_lightweight():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=3, official_horizon=750)
    run_healthy_prefix(router, 300)
    routed = router.route(**observation(300, missing=list(CAMERAS), shift=37))
    assert (routed.trace["failure_state"], routed.trace["section"]) == ("all_vision_missing", "lightweight")
    assert routed.logical_availability == {"third_person": True, "wrist": True}
    assert all(routed.trace["groups"][group]["outcome"] == "generated" for group in GROUPS)
    assert all(routed.images[camera].mean() > 10 for camera in CAMERAS)


# --------------------------------------------------------------------------- #
# The world-model route
# --------------------------------------------------------------------------- #
def world_model_outage() -> tuple[FakeWorld, MintRouter, list[tuple[Any, Any]]]:
    """Eight queries from 299 without the third-person cameras, under a cap of 4: the world model, the router, and each
    query's input and note."""
    world = FakeWorld()
    router, _ = make_router(world=world, config=with_third_cap(RouteConfig.load(CONFIG_PATH), 4))
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    return world, router, third_outage(router, range(299, 299 + 8 * 8, 8), shift=37)


def test_the_generation_cap_skips_a_generation_then_withdraws_the_group():
    """The fifth generation is skipped, the next query withdraws the group, and the withdrawal holds."""
    world, router, queries = world_model_outage()
    groups = [routed.trace["groups"]["third_person"] for routed, _ in queries]
    assert all(routed.trace["section"] == "world_model" for routed, _ in queries)
    assert [(group["outcome"], group["reason"]) for group in groups] == [
        ("missing", "bootstrap_missing"), *[("generated", "accepted")] * 4,
        ("missing", "generation_horizon_exhausted"), *[("missing", "withdrawn_latched")] * 2]
    assert [routed.logical_availability["third_person"] for routed, _ in queries] == [False] + [True] * 4 + [False] * 3
    assert [note for _, note in queries][4:] == [{"skipped": "generation_cap_reached"}, None, None, None]
    summary = router.episode_summary()
    group = summary["groups"]["third_person"]
    assert (group["withdrawn"], group["withdraw_step"], group["withdraw_reason"]) == (
        True, 339, "generation_horizon_exhausted")
    assert (summary["world_queries"], summary["world_accepted"], len(world.received_in("step"))) == (4, 4, 4)


def test_an_accepted_world_model_view_carries_its_generation():
    """It has its camera's size; the note has the generation and the innovation."""
    _, _, queries = world_model_outage()
    groups = [routed.trace["groups"]["third_person"] for routed, _ in queries]
    assert [group["generation"] for group in groups[1:5]] == [1, 2, 3, 4]
    assert all(routed.images[c].shape == (H, W, 3) for routed, _ in queries[1:5] for c in THIRD_CAMERAS)
    assert queries[0][1] == {"generated": list(THIRD_CAMERAS), "generation": 1,
                             "innovation": {c: 0.05 for c in THIRD_CAMERAS}}


def test_a_predicted_view_of_another_shape_is_served_whole():
    """It is resized to its camera's size, also where the middle of the available camera's prediction fits better."""
    wide = {c: np.asarray(Image.fromarray(frame(37, seed=i)).resize((W + 40, H))) for i, c in enumerate(THIRD_CAMERAS)}
    wrist = frame(37, seed=2)
    around = np.pad(wrist, ((0, 0), (20, 20), (0, 0)), constant_values=128)

    class WideWorld(FakeWorld):
        def step(self, **kwargs) -> WorldPrediction:
            return dataclasses.replace(super().step(**kwargs), frames=wide, validation_frames={WRIST_CAMERA: around})

    router, _ = make_router(world=WideWorld())
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 296)
    _, (served, _) = third_outage(router, (296, 304), shift=37)
    third = served.trace["groups"]["third_person"]
    error = np.abs(resize_generated(around, wrist).astype(float) - wrist).mean() / 255
    assert third["reason"] == "accepted"
    assert third["visible_validation_error"] == pytest.approx(error) and error > 0.05
    for index, camera in enumerate(THIRD_CAMERAS):
        assert np.abs(served.images[camera].astype(float) - frame(37, seed=index)).mean() / 255 < 0.02


def test_the_world_model_starts_from_the_last_fully_healthy_query_with_the_reset_seed():
    """It is reset once; each prediction is asked with the query's frames, lost cameras, state, chunk and language."""
    world, _, _ = world_model_outage()
    healthy, outage = observation(296), observation(299, missing=list(THIRD_CAMERAS), shift=37)
    assert world.received[0] == ("reset", {c: digest(healthy["cameras"][c]) for c in CAMERAS},
                                 digest(healthy["robot_state"].astype(np.float64)), 3)
    assert world.received[1:] == [("step", {WRIST_CAMERA: digest(outage["cameras"][WRIST_CAMERA])}, THIRD_CAMERAS,
                                   digest(outage["robot_state"].astype(np.float64)), digest(CHUNK),
                                   "open the drawer")] * 4


def test_a_world_model_gate_rejection_withdraws_the_group():
    world = FakeWorld(innovation=0.9)   # above max_innovation 0.35
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 296)
    (first, _), (second, note) = third_outage(router, (296, 304), shift=37)
    assert first.trace["groups"]["third_person"]["reason"] == "bootstrap_missing"
    rejected = second.trace["groups"]["third_person"]
    assert (rejected["outcome"], rejected["reason"]) == ("missing", "excessive_visual_drift")
    assert rejected["camera"] == THIRD_CAMERAS[0] and rejected["innovation"] == {c: 0.9 for c in THIRD_CAMERAS}
    assert rejected["gate"] == {c: "excessive_visual_drift" for c in THIRD_CAMERAS}
    assert second.logical_availability["third_person"] is False
    assert set(second.images) == {WRIST_CAMERA}
    assert note is None and len(world.received_in("step")) == 1
    third = router.route(**observation(312, missing=list(THIRD_CAMERAS), shift=39))
    assert third.trace["groups"]["third_person"]["reason"] == "withdrawn_latched"


def test_an_early_re_query_refunds_the_unconsumed_generation():
    """A prediction is checked at the query ``replan_steps`` later alone."""
    world = FakeWorld()
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    [(_, note)] = third_outage(router, [299], shift=37)
    assert note["generation"] == 1
    # Back without a query and lost again at 303: the prediction made for 307 does not serve this query.
    [(routed, note)] = third_outage(router, [303], shift=37)
    assert routed.trace["groups"]["third_person"]["reason"] == "bootstrap_missing"
    assert note["generation"] == 1
    # The wrist fails at 306: the lightweight section asks for no prediction.
    routed = router.route(**observation(306, missing=list(CAMERAS), shift=37))
    assert routed.trace["groups"]["third_person"]["outcome"] == "generated"
    assert router.after_policy(306, CHUNK) is None
    # It returns at 314: after the refund the next generation is the first.
    [(routed, note)] = third_outage(router, [314], shift=37)
    assert routed.trace["groups"]["third_person"]["reason"] == "bootstrap_missing"
    assert note["generation"] == 1


def test_a_prediction_a_section_change_leaves_unchecked_is_refunded():
    """Only the world-model section checks a prediction."""
    world = FakeWorld()
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    third_outage(router, (299, 307), shift=37)       # one prediction accepted at 307, the next one made for 315
    routed = router.route(**observation(315, missing=list(CAMERAS), shift=38))
    assert routed.trace["section"] == "lightweight"
    # The generation made for 315 was refunded, so the next one is the second.
    [(routed, note)] = third_outage(router, [323], shift=39)
    assert routed.trace["groups"]["third_person"]["reason"] == "bootstrap_missing"
    assert note["generation"] == 2


def test_staggered_failure_moves_wrist_to_lightweight_and_off_the_world_model():
    world = FakeWorld()
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    # The agentviews fail first: one accepted generation.
    queries = third_outage(router, (299, 307), shift=37)
    assert all(note is not None for _, note in queries)
    assert queries[1][0].trace["groups"]["third_person"]["reason"] == "accepted"
    # Then the wrist: both groups take the lightweight route.
    routed = router.route(**observation(315, missing=list(CAMERAS), shift=38))
    trace = routed.trace
    assert (trace["onset_step"], trace["failure_state"], trace["section"]) == (299, "all_vision_missing", "lightweight")
    assert trace["group_onsets"] == {"third_person": 299, "wrist": 315}
    assert trace["groups"]["wrist"] == {"outcome": "generated", "reason": "minimum_generated_prefix",
                                        "flow": trace["groups"]["wrist"]["flow"]}
    assert trace["groups"]["third_person"]["outcome"] == "generated"
    assert routed.logical_availability == {"third_person": True, "wrist": True}
    assert routed.images[WRIST_CAMERA].shape == (H, W, 3) and routed.images[WRIST_CAMERA].mean() > 10
    # The world model was never asked for the wrist.
    assert router.after_policy(315, CHUNK) is None
    assert [unavailable for _, unavailable, *_ in world.received_in("step")] == [THIRD_CAMERAS] * 2
    summary = router.episode_summary()
    assert summary["section_transitions"] == [{
        "step": 315, "from": "agentview_missing", "to": "all_vision_missing",
        "from_section": "world_model", "to_section": "lightweight", "missing": sorted(CAMERAS)}]
    assert not any(group["withdrawn"] for group in summary["groups"].values())


def test_partial_combination_is_structural_for_the_lost_camera_only():
    """The available agentview keeps its real frame."""
    world = FakeWorld()
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    lost, kept = THIRD_CAMERAS[0], THIRD_CAMERAS[1]
    for step in (299, 307, 315):
        obs = observation(step, missing=[lost], shift=37)
        routed = router.route(**obs)
        assert (routed.trace["failure_state"], routed.trace["section"]) == ("partial", "structural")
        assert routed.trace["groups"]["third_person"] == {"outcome": "missing", "reason": "partial_structural_missing"}
        assert routed.logical_availability == {"third_person": False, "wrist": True}
        assert lost not in routed.images
        assert np.array_equal(routed.images[kept], obs["cameras"][kept])
        assert np.array_equal(routed.images[WRIST_CAMERA], obs["cameras"][WRIST_CAMERA])
        assert router.after_policy(step, CHUNK) is None
    assert world.received == []
    summary = router.episode_summary()
    assert summary["failure_state"] == "partial" and not summary["groups"]["third_person"]["withdrawn"]
    # The wrist and one agentview are a partial combination too.
    router.reset(seed=4, task="task", episode_index=1, official_horizon=750)
    run_healthy_prefix(router, 297)
    obs = observation(299, missing=[WRIST_CAMERA, lost], shift=37)
    routed = router.route(**obs)
    assert routed.trace["failure_state"] == "partial"
    assert routed.logical_availability == {"third_person": False, "wrist": False}
    assert set(routed.images) == {kept}
    assert np.array_equal(routed.images[kept], obs["cameras"][kept])
    assert router.after_policy(299, CHUNK) is None and world.received_in("step") == []


# --------------------------------------------------------------------------- #
# World-model errors
# --------------------------------------------------------------------------- #
def test_is_infrastructure_failure_classifies_service_faults_not_model_anomalies():
    assert is_infrastructure_failure(WorldRPCTimeout("did not answer"))
    assert is_infrastructure_failure(ConnectionRefusedError(111, "refused"))
    assert is_infrastructure_failure(ConnectionResetError())
    assert is_infrastructure_failure(EOFError())
    assert is_infrastructure_failure(AuthenticationError("another authkey"))
    assert is_infrastructure_failure(ModuleNotFoundError("No module named 'numpy._core'"))
    assert is_infrastructure_failure(RuntimeError("world-model service error: OutOfMemoryError: CUDA out of memory"))
    assert is_infrastructure_failure(
        RuntimeError("world-model service error: RuntimeError: CUDA error: device-side assert"))
    assert not is_infrastructure_failure(
        RuntimeError("world-model service error: RuntimeError: unexpected three-view latent shape"))
    assert not is_infrastructure_failure(ValueError("state must be a finite vector"))


def test_three_soft_world_errors_withdraw_the_group():
    """Its views stay missing for the rest of the episode, and the world model is not asked again."""
    world = FailingWorld([])
    router, logs = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    third_outage(router, [299], shift=37)
    world.errors = [RuntimeError("world-model service error: RuntimeError: unexpected three-view latent shape")] * 3
    queries = third_outage(router, (307, 315, 323, 331), shift=37)
    assert [routed.trace["groups"]["third_person"]["reason"] for routed, _ in queries] == [
        "accepted", "bootstrap_missing", "bootstrap_missing", "withdrawn_latched"]
    assert all("unexpected three-view latent shape" in note["error"] for _, note in queries[:3])
    assert queries[3][1] is None and set(queries[3][0].images) == {WRIST_CAMERA}
    assert any("withdrawal" in line and "world_model_error" in line for line in logs)
    summary = router.episode_summary()
    group = summary["groups"]["third_person"]
    assert (group["withdrawn"], group["withdraw_reason"], group["withdraw_step"]) == (True, "world_model_error", 323)
    assert (summary["world_errors"], summary["world_infrastructure_errors"], summary["world_queries"]) == (3, 0, 1)
    assert not summary["groups"]["wrist"]["withdrawn"]


def test_a_successful_generation_resets_the_soft_error_counter():
    """After an error the world model goes on from its last prediction: it is not reset."""
    anomaly = RuntimeError("world-model service error: ValueError: bad latent")
    world = FailingWorld([])
    router, _ = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    for steps in ((299, 307, 315), (323, 331, 339)):
        third_outage(router, steps[:1], shift=37)
        world.errors = [anomaly, anomaly]
        third_outage(router, steps[1:], shift=37)
    summary = router.episode_summary()
    assert summary["world_errors"] == 4 and not summary["groups"]["third_person"]["withdrawn"]
    assert len(world.received_in("reset")) == 1
    # A world model that has worked stays trusted in the next episode.
    router.reset(seed=4, task="task", episode_index=1, official_horizon=750)
    run_healthy_prefix(router, 297)
    world.errors = [anomaly]
    assert "bad latent" in third_outage(router, [299], shift=37)[0][1]["error"]


@pytest.mark.parametrize("error", [
    WorldRPCTimeout("world-model service did not answer op 'step' within 120s"),
    ConnectionRefusedError(111, "Connection refused"),
    RuntimeError("world-model service error: OutOfMemoryError: CUDA out of memory. Tried to allocate 1.2 GiB"),
])
def test_infrastructure_failure_fails_the_act_instead_of_degrading(error):
    """The group keeps its route, and nothing is pending."""
    world = FailingWorld([])
    router, logs = make_router(world=world)
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 297)
    third_outage(router, [299], shift=37)
    world.errors = [error]
    router.route(**observation(307, missing=list(THIRD_CAMERAS), shift=37))
    with pytest.raises(RuntimeError, match="the world model failed at step 307") as raised:
        router.after_policy(307, CHUNK)
    assert raised.value.__cause__ is error
    assert any("infrastructure" in line for line in logs)
    summary = router.episode_summary()
    assert (summary["world_errors"], summary["world_infrastructure_errors"]) == (1, 1)
    assert not summary["groups"]["third_person"]["withdrawn"]
    [(routed, note)] = third_outage(router, [315], shift=37)
    assert routed.trace["groups"]["third_person"]["reason"] == "bootstrap_missing" and "generated" in note


def test_a_world_model_that_has_never_worked_fails_the_act():
    world = FailingWorld([ValueError("bad latent"), ValueError("bad latent")])
    router, _ = make_router(world=world)
    for seed in (3, 4):
        router.reset(seed=seed, task="task", episode_index=0, official_horizon=750)
        run_healthy_prefix(router, 297)
        router.route(**observation(299, missing=list(THIRD_CAMERAS), shift=37))
        with pytest.raises(RuntimeError, match="the world model failed at step 299: ValueError: bad latent"):
            router.after_policy(299, CHUNK)


# --------------------------------------------------------------------------- #
# A camera that returns and is lost again
# --------------------------------------------------------------------------- #
def test_a_second_loss_starts_the_world_model_from_its_own_last_real_views():
    """The cap counts from the second loss."""
    world = FakeWorld()
    router, _ = make_router(world=world, config=with_third_cap(RouteConfig.load(CONFIG_PATH), 2))
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 40)
    third_outage(router, (40, 48), shift=5)
    run_healthy_prefix(router, 72, start=56)
    queries = third_outage(router, (72, 80, 88), shift=9)
    assert [note.get("generation") for _, note in queries] == [1, 2, None]
    assert [routed.trace["groups"]["third_person"]["reason"] for routed, _ in queries] == [
        "bootstrap_missing", "accepted", "accepted"]
    assert queries[0][0].trace["group_onsets"]["third_person"] == 72
    assert [frames for frames, *_ in world.received_in("reset")] == [
        {camera: digest(observation(step)["cameras"][camera]) for camera in CAMERAS} for step in (32, 64)]


def test_a_second_loss_has_a_minimum_prefix_and_a_motion_budget_of_its_own():
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 40)
    router.route(**observation(40, missing=[WRIST_CAMERA], shift=5))
    for step in range(48, 160, 8):          # 0.4 m of healthy motion
        router.route(**observation(step, shift=5, eef=(0.4, 0.0, 0.0)))
    queries = [router.route(**observation(step, missing=[WRIST_CAMERA], shift=5, eef=(0.4, 0.0, 0.0)))
               for step in range(160, 232, 8)]
    assert [routed.trace["groups"]["wrist"]["reason"] for routed in queries] == (
        ["minimum_generated_prefix"] * 8 + ["wrist_motion_within_budget"])
    # The view goes on from the last two real frames, which are the same.
    last = observation(152, shift=5)["cameras"][WRIST_CAMERA]
    assert all(np.abs(routed.images[WRIST_CAMERA].astype(int) - last).mean() < 1 for routed in queries)


def test_a_withdrawn_group_stays_withdrawn_when_its_cameras_are_lost_again():
    router, _ = make_router(world=FakeWorld(innovation=0.9))
    router.reset(seed=3, task="task", episode_index=0, official_horizon=750)
    run_healthy_prefix(router, 40)
    third_outage(router, (40, 48), shift=5)
    run_healthy_prefix(router, 72, start=56)
    [(routed, note)] = third_outage(router, [72], shift=9)
    assert routed.trace["groups"]["third_person"]["reason"] == "withdrawn_latched" and note is None


def test_a_robot_that_stands_still_is_not_a_lost_camera():
    """The view is extrapolated from the last two real frames, which are the same."""
    router, _ = make_router()
    router.reset(seed=1, task="task", episode_index=0, official_horizon=750)
    for step, shift in ((0, 0), (8, 3), (16, 3), (24, 3)):
        router.route(**observation(step, shift=shift))
    routed = router.route(**observation(32, missing=[WRIST_CAMERA]))
    last = observation(24, shift=3)["cameras"][WRIST_CAMERA]
    assert np.abs(routed.images[WRIST_CAMERA].astype(int) - last).mean() < 1


# --------------------------------------------------------------------------- #
# First-query outages and episode resets
# --------------------------------------------------------------------------- #
# A group that is lost at the first query has nothing to be predicted from.
@pytest.mark.parametrize("missing_cameras, group", [([WRIST_CAMERA], "wrist"), (list(THIRD_CAMERAS), "third_person")])
def test_outage_at_first_query_is_structural_missing_without_generation(missing_cameras, group):
    router, logs = make_router()
    router.reset(seed=3, task="task", episode_index=20, official_horizon=450)
    routed = router.route(**observation(0, missing=missing_cameras))
    other = "wrist" if group == "third_person" else "third_person"
    assert routed.trace["onset_step"] == 0 and routed.trace["group_onsets"][group] == 0
    assert routed.trace["groups"][group] == {"outcome": "missing", "reason": "no_healthy_frame_at_onset"}
    assert routed.trace["groups"][other]["outcome"] == "observed"
    assert routed.logical_availability[group] is False and routed.logical_availability[other] is True
    assert set(routed.images) == set(CAMERAS) - set(missing_cameras)
    assert any("withdrawal" in line and f"group={group}" in line and "no_healthy_frame_at_onset" in line
               for line in logs)
    # The withdrawal holds; the other group stays real.
    for step in (8, 16):
        later = router.route(**observation(step, missing=missing_cameras))
        assert later.trace["groups"][group]["reason"] == "withdrawn_latched"
        assert later.logical_availability[group] is False and set(later.images) == set(routed.images)
    summary = router.episode_summary()
    assert summary["groups"][group] == {"onset_step": 0, "withdrawn": True, "withdraw_step": 0,
                                        "withdraw_reason": "no_healthy_frame_at_onset", "generated_queries": 0}
    assert summary["world_queries"] == 0


def test_first_query_outage_in_the_world_section_never_queries_the_world():
    world = FakeWorld()
    router, _ = make_router(world)
    router.reset(seed=3, task="task", episode_index=20, official_horizon=450)
    routed = router.route(**observation(0, missing=list(THIRD_CAMERAS)))
    assert routed.trace["section"] == "world_model"
    assert routed.trace["groups"]["third_person"]["reason"] == "no_healthy_frame_at_onset"
    assert routed.logical_availability["third_person"] is False
    assert router.after_policy(0, np.zeros((16, 12), dtype=np.float32)) is None
    assert world.received == [] and router.episode_summary()["world_queries"] == 0


def end_an_episode_mid_outage(router: MintRouter, world: FakeWorld) -> None:
    """An episode that ends with the wrist withdrawn, the world model primed and a prediction pending."""
    router.reset(seed=5, task="task", episode_index=0, official_horizon=750, instruction="open the drawer")
    router.route(**observation(0, missing=[WRIST_CAMERA]))      # no healthy wrist frame: the wrist is withdrawn
    run_healthy_prefix(router, 296, start=8)
    third_outage(router, (296, 304), shift=37)                  # primed, one accepted, one more pending
    summary = router.episode_summary()
    assert summary["instruction"] == "open the drawer" and summary["groups"]["wrist"]["withdrawn"]
    assert [seed for _, _, seed in world.received_in("reset")] == [5] and summary["world_accepted"] == 1


class Episode(NamedTuple):
    """What a test sees of an episode."""

    rows: list[dict[str, Any]]
    images: list[dict[str, tuple]]
    notes: list[Optional[dict[str, Any]]]
    summary: dict[str, Any]
    calls: list[tuple]


def next_episode(router: MintRouter, world: FakeWorld, queries: Sequence[tuple[int, list[str]]]) -> Episode:
    """Reset ``router`` and route ``queries``, each a step and its lost cameras."""
    first_call = len(world.received)
    router.reset(seed=6, task="task", episode_index=1, official_horizon=600)
    rows, images, notes = [], [], []
    for step, missing in queries:
        routed = router.route(**observation(step, missing=missing))
        rows.append(routed.trace)
        images.append({camera: digest(image) for camera, image in routed.images.items()})
        notes.append(router.after_policy(step, CHUNK))
    return Episode(rows, images, notes, router.episode_summary(), world.received[first_call:])


def reset_and_fresh(queries: Sequence[tuple[int, list[str]]]) -> tuple[Episode, Episode]:
    """``next_episode`` on a used router and on a fresh one."""
    world = FakeWorld()
    router, _ = make_router(world=world)
    end_an_episode_mid_outage(router, world)
    fresh_world = FakeWorld()
    fresh, _ = make_router(world=fresh_world)
    return next_episode(router, world, queries), next_episode(fresh, fresh_world, queries)


def test_reset_starts_the_next_episode_as_a_new_router_does():
    queries = [(step, [WRIST_CAMERA] if step == 0 else list(THIRD_CAMERAS) if step >= 40 else [])
               for step in range(0, 64, 8)]
    episode, fresh = reset_and_fresh(queries)
    assert episode == fresh
    assert episode.rows[0]["groups"]["wrist"]["reason"] == "no_healthy_frame_at_onset"
    assert [row["groups"]["third_person"]["reason"] for row in episode.rows[5:]] == [
        "bootstrap_missing", "accepted", "accepted"]
    assert episode.summary["instruction"] is None and episode.summary["seed"] == 6
    assert [call[0] for call in episode.calls] == ["reset", "step", "step", "step"] and episode.calls[0][3] == 6


def test_reset_clears_the_extrapolation_history():
    """An outage after one healthy query is extrapolated from that query alone."""
    episode, fresh = reset_and_fresh([(0, []), (8, list(CAMERAS)), (16, list(CAMERAS))])
    assert episode == fresh
    assert all(row["section"] == "lightweight" and row["groups"][group]["reason"] == "minimum_generated_prefix"
               for row in episode.rows[1:] for group in GROUPS)


def test_reset_clears_the_trusted_frames():
    """An outage before any healthy query has nothing to start the world model from."""
    episode, fresh = reset_and_fresh([(0, [WRIST_CAMERA]), (8, list(THIRD_CAMERAS))])
    assert episode == fresh
    assert episode.notes == [None, {"skipped": "no_query_with_every_camera"}]
    assert episode.calls == []


# --------------------------------------------------------------------------- #
# The world-model route's client
# --------------------------------------------------------------------------- #
def test_timed_rpc_client_times_out_on_a_hung_service_and_reconnects():
    listener = Listener(("127.0.0.1", 0), authkey=b"mint")
    port = listener.address[1]
    hang = {"seconds": 1.5}
    closed = {"listener": False}

    def serve() -> None:
        while not closed["listener"]:
            try:
                conn = listener.accept()
            except (OSError, EOFError):
                # A client that gave up during the handshake does not end the service.
                continue
            with conn:
                try:
                    while True:
                        request = conn.recv()
                        time.sleep(hang["seconds"])
                        conn.send({"status": "ok", "echo": request["op"]})
                except (EOFError, OSError):
                    continue

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    client = TimedRPCClient("127.0.0.1", port, "mint", timeout_seconds=0.4)
    with pytest.raises(WorldRPCTimeout, match="did not answer op 'hello' within"):
        client.request({"op": "hello"})
    # While the service is busy, the reconnect times out as a call does.
    with pytest.raises(WorldRPCTimeout, match="reconnect handshake"):
        client.request({"op": "hello"})
    time.sleep(2.0)                              # the service noticed the closed socket
    hang["seconds"] = 0.0
    reply = client.request({"op": "hello"})      # reconnected transparently
    assert reply["echo"] == "hello"
    client.close()
    closed["listener"] = True
    listener.close()
