"""MINT as a MAIL-Bench policy server, in front of a base policy server.

The router decides what the base receives for each camera; the base's actions go back unchanged.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import AuthenticationError
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from mail_bench.kernel.cellerrors import InvalidActionShape, NonFiniteAction
from mail_bench.kernel.semantic_states import roles_for
from mail_bench.policy_api import GenericSocketPolicyAdapter
from mail_bench.policy_api.contract import SUITE_FIELDS, TRAINING_REGIME_DISCLOSURE_FIELDS
from mail_bench.policy_api.identity import identity_parts
from mail_bench.policy_api.template import ChunkRefused, ServedPolicy, serve
from mail_bench.run.runtime import source_sha256

from mint.router import GROUPS, MintRouter, RouteConfig, RoutedInput
from mint.world_model import WorldModelRoute

#: Added to the base's training regime and adaptation recipe.
WRAPPER_DISCLOSURE = "wrapper: MINT router (predicted views for missing cameras while they pass its checks)"


def platform_roles(cameras: Sequence[str]) -> dict[str, tuple[str, ...]]:
    """The camera roles of the platform that has every camera the base declares."""
    declared = {str(camera) for camera in cameras}
    matches = []
    for platform in SUITE_FIELDS:
        roles = roles_for(platform)
        if declared <= {camera for group in GROUPS for camera in roles[group]}:
            matches.append({group: tuple(roles[group]) for group in GROUPS})
    if len(matches) != 1:
        raise SystemExit(f"the base declares cameras {sorted(declared)}, which {len(matches)} MAIL-Bench platforms "
                         "provide; MINT serves a base whose declared cameras identify one platform")
    return matches[0]


def composed_revision(base: Mapping[str, Any], mint_revision: str) -> str:
    """``<base model_revision>+mint@<MINT commit>``."""
    revision = base.get("model_revision")
    if not revision:
        raise SystemExit("the base policy server announces no model_revision; MINT announces "
                         "<base model_revision>+mint@<MINT commit>, which an official run pins")
    return f"{revision}+mint@{mint_revision}"


def resolve_execution_horizon(base: Mapping[str, Any], requested: str) -> int:
    """The actions executed per query: the base's own for ``"base"``, or the integer given."""
    predicted = int(base["predicted_action_chunk"])
    if str(requested).strip().lower() == "base":
        horizon = int(base["native_execution_horizon"])
    else:
        horizon = int(requested)
    if not 1 <= horizon <= predicted:
        raise RuntimeError(f"execution horizon {horizon} must be in [1, predicted_action_chunk="
                           f"{predicted}] of the base server")
    return horizon


def declaration(base: Mapping[str, Any], *, horizon: int, roles: Mapping[str, Sequence[str]],
                model_id: Optional[str] = None) -> dict[str, Any]:
    """MINT's declaration: the base's, with MINT's state and horizon and every camera the router reads."""
    cameras = [str(camera) for camera in base["policy_visible_cameras"]]
    declared: dict[str, Any] = {
        "model_id": model_id or f"{base['model_id']}+mint",
        "policy_visible_cameras": cameras + [camera for group in GROUPS for camera in roles[group]
                                             if camera not in cameras],
        "availability_consumed_by_policy": True,
        "predicted_action_chunk": int(base["predicted_action_chunk"]),
        "native_execution_horizon": int(horizon),
        "action_dimension": int(base["action_dimension"]),
        "stateful_policy": True,
        # A cache the base keeps through its resets survives MINT's reset too.
        "reset_semantics": ("clears_policy_state_only" if base.get("reset_semantics") == "clears_policy_state_only"
                            else "clears_all_state"),
        "training_regime": f"{base['training_regime']}; {WRAPPER_DISCLOSURE}",
    }
    for field in TRAINING_REGIME_DISCLOSURE_FIELDS:
        if base.get(field) is not None:
            declared[field] = base[field]
    recipe = declared.get("adaptation_recipe")
    declared["adaptation_recipe"] = f"{recipe}; {WRAPPER_DISCLOSURE}" if recipe else WRAPPER_DISCLOSURE
    if base.get("policy_determinism") in ("deterministic", "stochastic"):
        declared["policy_determinism"] = base["policy_determinism"]
    for field in SUITE_FIELDS.values():
        if base.get(field) is not None:
            declared[field] = base[field]
    return declared


def forward_observation(message: Mapping[str, Any], routed: RoutedInput, roles: Mapping[str, Sequence[str]],
                        base_cameras: Optional[Sequence[str]] = None) -> tuple[dict[str, Any], dict[str, str]]:
    """The cameras and availability the base receives, and what each camera carries: a ``real`` frame, a ``generated``
    one, none (``missing``), or a camera ``unseen`` by the base."""
    cameras = message["cameras"]
    availability = message["availability"]
    group_of = {camera: group for group, members in roles.items() for camera in members}
    seen = set(cameras) if base_cameras is None else {str(camera) for camera in base_cameras}
    forwarded_cameras: dict[str, Any] = {}
    forwarded_availability: dict[str, bool] = {}
    kinds: dict[str, str] = {}
    for camera in cameras:
        available = bool(availability[camera])
        frame = cameras[camera]
        if available and frame is None:
            raise ValueError(f"{camera} is marked available but carries no frame")
        if not available and frame is not None:
            raise ValueError(f"{camera} is marked unavailable but carries a frame; refusing to forward it")
        if camera not in seen:
            forwarded_cameras[camera] = frame
            forwarded_availability[camera] = available
            kinds[camera] = "unseen"
        elif available:
            forwarded_cameras[camera] = frame
            forwarded_availability[camera] = True
            kinds[camera] = "real"
        elif bool(routed.logical_availability.get(group_of.get(camera))):
            generated = routed.images.get(camera)
            if generated is None:
                raise RuntimeError(f"router supplies {camera} but produced no frame")
            forwarded_cameras[camera] = np.ascontiguousarray(generated)
            forwarded_availability[camera] = True
            kinds[camera] = "generated"
        else:
            forwarded_cameras[camera] = None
            forwarded_availability[camera] = False
            kinds[camera] = "missing"
    forwarded = dict(message)
    forwarded["cameras"] = forwarded_cameras
    forwarded["availability"] = forwarded_availability
    # A frame is forwarded exactly when its camera is marked available.
    for camera in forwarded_cameras:
        assert (forwarded_cameras[camera] is not None) == forwarded_availability[camera]
    return forwarded, kinds


class RouteLog:
    """JSON lines, flushed per row."""

    def __init__(self, path: Optional[Path]) -> None:
        self._handle = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = path.open("a", encoding="utf-8")
        self._lock = threading.Lock()

    def write(self, row: dict[str, Any]) -> None:
        if self._handle is None:
            return
        with self._lock:
            self._handle.write(json.dumps(row, sort_keys=True, default=str) + "\n")
            self._handle.flush()


class MintPolicy(ServedPolicy):
    """The router in front of the base."""

    def __init__(self, base: GenericSocketPolicyAdapter, *, config: RouteConfig, horizon: int,
                 roles: Mapping[str, Sequence[str]], connect_world: Callable[[], Optional[WorldModelRoute]],
                 route_log: RouteLog, log: Callable[[str], None]) -> None:
        identity = base.server_identity or {}
        self.base = base
        # The base's identity as the run binding holds it.
        self.base_identity = identity_parts(identity)
        self.config, self.horizon = config, horizon
        self.roles = {group: tuple(roles[group]) for group in GROUPS}
        self.base_cameras = tuple(str(camera) for camera in identity["policy_visible_cameras"])
        self.base_stateful = bool(identity.get("stateful_policy"))
        self.route_log = route_log
        self._connect_world = connect_world
        self._log = log
        self.world: Optional[WorldModelRoute] = None
        self.router: Optional[MintRouter] = None
        self.episode_open = False

    def load(self) -> None:
        self.world = self._connect_world()
        self.router = MintRouter(self.config, roles=self.roles, replan_steps=self.horizon, world=self.world,
                                 log=self._log)

    def runtime_facts(self) -> Mapping[str, Any]:
        return {"mint_route_config": dataclasses.asdict(self.config),
                "mint_source_sha256": source_sha256(*sorted(Path(__file__).parent.glob("*.py"))),
                "opencv": cv2.__version__,
                "mint_world_model": None if self.world is None else dict(self.world.provenance),
                "mint_base": self.base_identity}

    def announce_episode(self, episode) -> None:
        super().announce_episode(episode)
        self.base.announce_episode(episode)

    def reset(self, seed: int) -> None:
        self.finish_episode()
        # The base first: if its reset fails, no episode is open.
        self._base(self.base.reset, seed)
        episode = self.episode
        self.router.reset(seed=seed, task=episode.task, episode_index=episode.episode_index,
                          official_horizon=episode.official_horizon, instruction=episode.instruction)
        self.episode_open = True
        self.route_log.write({"reset": {"seed": int(seed), "task": episode.task,
                                        "episode_index": episode.episode_index,
                                        "official_horizon": episode.official_horizon,
                                        "instruction": episode.instruction}})

    def act(self, observation) -> np.ndarray:
        step = int(observation.step)
        routed = self.router.route(step=step, cameras=observation.cameras, availability=observation.availability,
                                   robot_state=np.asarray(observation.robot_state, dtype=np.float32),
                                   language=observation.language)
        forwarded, kinds = forward_observation(
            {"cameras": observation.cameras, "availability": observation.availability},
            routed, self.roles, self.base_cameras)
        self.route_log.write({**routed.trace, "forwarded": kinds})
        output = self._base(self.base.act, dataclasses.replace(
            observation, cameras=forwarded["cameras"], availability=forwarded["availability"]))
        actions = np.asarray(output.actions)
        note = self.router.after_policy(step, actions)
        if note:
            self.route_log.write({"world": note, "step": step, "task": self.router.task,
                                  "episode_index": self.router.episode_index})
        return actions

    def invalidate(self, reason: str, step: int) -> None:
        """Tell a stateful base that its queued actions were dropped; the router keeps none."""
        if self.base_stateful:
            self._base(self.base.invalidate_action_chunk, reason, step)

    def finish_episode(self) -> None:
        if self.episode_open:
            self.route_log.write({"episode_summary": self.router.episode_summary()})
            self.episode_open = False

    def close(self) -> None:
        if self.router is not None:
            self.finish_episode()
        if self.world is not None:
            self.world.close()
        self.base.close()

    def _base(self, call: Callable[..., Any], *args: Any) -> Any:
        try:
            return call(*args)
        except (NonFiniteAction, InvalidActionShape) as error:
            # The kernel sees the base's own reason.
            raise ChunkRefused(str(error), error.reason) from error
        except (OSError, EOFError):
            # The next call reconnects, held to the first identity.
            self.base.close()
            raise


def connect_base(host: str, port: int, *, timeout: float, connect_timeout: float,
                 log: Callable[[str], None]) -> GenericSocketPolicyAdapter:
    """The kernel's client of the base; it retries while the base loads."""
    base = GenericSocketPolicyAdapter(host=host, port=port, timeout_seconds=timeout)
    deadline = time.monotonic() + max(0.0, connect_timeout)
    announced = 0.0
    while True:
        try:
            base.connect()
            return base
        except (OSError, EOFError, RuntimeError) as error:
            # A subclass of RuntimeError is a refusal of the server, and final.
            if not isinstance(error, (OSError, EOFError)) and type(error) is not RuntimeError:
                raise
            if time.monotonic() >= deadline:
                raise RuntimeError(f"base policy server did not become ready on {host}:{port} within "
                                   f"{connect_timeout:.0f}s: {type(error).__name__}: {error}") from error
            if time.monotonic() - announced > 60:
                announced = time.monotonic()
                log(f"[MINT] waiting for the base policy server on {host}:{port} "
                    f"({type(error).__name__}: {error})")
            time.sleep(3.0)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-host", default="127.0.0.1")
    parser.add_argument("--base-port", type=int, required=True)
    parser.add_argument("--base-timeout", type=float, default=600.0,
                        help="per-request timeout against the base server (s)")
    parser.add_argument("--base-connect-timeout", type=float, default=3600.0,
                        help="seconds to keep retrying while the base server loads")
    parser.add_argument("--model-id", help="the model_id MINT declares (default: <base model_id>+mint)")
    parser.add_argument("--model-revision", required=True,
                        help="the MINT commit being served; MINT announces <base model_revision>+mint@<this>")
    parser.add_argument("--route-config", type=Path, required=True)
    parser.add_argument("--execution-horizon", default="base",
                        help="actions executed per query (default: the base's native_execution_horizon); a world model "
                             "needs its control_horizon")
    parser.add_argument("--no-world-model", action="store_true",
                        help="serve without a world model: when only the third-person views are missing, "
                             "they stay missing")
    parser.add_argument("--world-host", default="127.0.0.1")
    parser.add_argument("--world-port", type=int)
    parser.add_argument("--world-authkey")
    parser.add_argument("--world-connect-timeout", type=float, default=3600.0,
                        help="seconds to keep retrying while the world model loads")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--route-log", type=Path, help="JSON lines: every routed query and episode summary")
    return parser.parse_args(argv)


def run(args: argparse.Namespace) -> None:
    def log(message: str) -> None:
        print(message, flush=True)

    config = RouteConfig.load(args.route_config)
    if args.no_world_model:
        config = config.without_world_model()
    world_route = "world_model" in config.sections.values()
    if world_route and (args.world_port is None or not args.world_authkey):
        raise SystemExit("the world_model section needs --world-port and --world-authkey (or --no-world-model)")

    base = connect_base(args.base_host, args.base_port, timeout=args.base_timeout,
                        connect_timeout=args.base_connect_timeout, log=log)
    identity = dict(base.server_identity or {})
    roles = platform_roles(identity["policy_visible_cameras"])
    # Every reconnect is checked against the platform's cameras too.
    base.environment_cameras = tuple(camera for group in GROUPS for camera in roles[group])
    base.verify_identity(identity)
    revision = composed_revision(identity, args.model_revision)
    horizon = resolve_execution_horizon(identity, args.execution_horizon)
    digest = base.declaration.weight_digest_field
    log(f"[MINT] base {identity['model_id']} ({digest}={identity[digest][:12]}); {horizon} of "
        f"{identity['predicted_action_chunk']} actions executed per query; roles {roles}")

    def connect_world() -> Optional[WorldModelRoute]:
        if not world_route:
            return None
        route = WorldModelRoute(host=args.world_host, port=args.world_port, authkey=args.world_authkey,
                                timeout_seconds=config.world_model.rpc_timeout_seconds, replan_steps=horizon,
                                connect_timeout_seconds=args.world_connect_timeout, log=log)
        log(f"[MINT] world-model service ready: {json.dumps(route.provenance, sort_keys=True, default=str)}")
        return route

    policy = MintPolicy(base, config=config, horizon=horizon, roles=roles, connect_world=connect_world,
                        route_log=RouteLog(args.route_log), log=log)
    # SIGTERM becomes SystemExit, so that close() writes the last summary.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(0))
    try:
        serve(policy, declaration(identity, horizon=horizon, roles=roles, model_id=args.model_id), host=args.host,
              port=args.port, model_revision=revision, **{digest: identity[digest]})
    finally:
        policy.close()


def main(argv: Optional[list[str]] = None) -> None:
    try:
        run(parse_args(argv))
    except (AuthenticationError, OSError, RuntimeError, ValueError) as error:
        raise SystemExit(f"mint.proxy: {error}") from error
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
