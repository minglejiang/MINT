"""The MINT router: the route of each camera group at every query.

``lightweight`` is optical flow, ``world_model`` the prediction asked for at the previous query, ``structural`` no view.
A group that fails its route's checks is withdrawn for the rest of the episode.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import json
import math
from multiprocessing import AuthenticationError
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from mint.extrapolation import FlowExtrapolator
from mint.quality_gate import decide
from mint.world_model import WorldModel, WorldPrediction, resize_generated, visible_view_validation


#: MAIL-Bench's camera roles.
GROUPS = ("third_person", "wrist")
MISSING_STATES = ("wrist_missing", "agentview_missing", "all_vision_missing")
PARTIAL_STATE = "partial"
ROUTES = ("lightweight", "world_model", "structural")

# The reasons of the route log. A rejected prediction has the reason that mint.quality_gate gives.
HEALTHY = "healthy"
NO_HEALTHY_FRAME_AT_ONSET = "no_healthy_frame_at_onset"     # lost from the start
WITHDRAWN_LATCHED = "withdrawn_latched"                     # at an earlier query
STRUCTURAL_MISSING = "structural_missing"
PARTIAL_STRUCTURAL_MISSING = "partial_structural_missing"   # one of two third-person cameras, for example
# The lightweight route.
MINIMUM_GENERATED_PREFIX = "minimum_generated_prefix"       # served before the checks begin
FLOW_UNRELIABLE = "flow_unreliable"
# Its motion budgets.
WRIST_TRANSLATION_BUDGET_EXHAUSTED = "wrist_translation_budget_exhausted"
WRIST_ROTATION_BUDGET_EXHAUSTED = "wrist_rotation_budget_exhausted"
WRIST_MOTION_WITHIN_BUDGET = "wrist_motion_within_budget"
THIRD_TRANSLATION_BUDGET_EXHAUSTED = "third_translation_budget_exhausted"
THIRD_ROTATION_BUDGET_EXHAUSTED = "third_rotation_budget_exhausted"
THIRD_RELIABILITY_WITHIN_BUDGET = "third_reliability_within_budget"
# The world-model route.
BOOTSTRAP_MISSING = "bootstrap_missing"                     # no prediction yet
GENERATION_HORIZON_EXHAUSTED = "generation_horizon_exhausted"
ACCEPTED = "accepted"
WORLD_MODEL_ERROR = "world_model_error"                     # too many soft errors in a row

#: In the service's error text: the machine failed, not one generation.
INFRASTRUCTURE_ERROR_MARKERS = ("out of memory", "CUDA error", "CUBLAS_STATUS", "cuDNN error",
                                "device-side assert")


def is_infrastructure_failure(error: BaseException) -> bool:
    """Whether the service, the link to it or its machine failed, rather than one generation."""
    if isinstance(error, (OSError, EOFError, AuthenticationError, ImportError)):
        return True
    text = f"{type(error).__name__}: {error}"
    return any(marker.lower() in text.lower() for marker in INFRASTRUCTURE_ERROR_MARKERS)


def quaternion_angle(first: np.ndarray, second: np.ndarray) -> float:
    """The angle between two quaternions; for rotation values of another width, their distance."""
    if first.size != 4 or second.size != 4:
        return float(np.linalg.norm(second - first))
    first_norm = float(np.linalg.norm(first))
    second_norm = float(np.linalg.norm(second))
    if min(first_norm, second_norm) < 1e-8:
        return 0.0
    cosine = float(abs(np.dot(first / first_norm, second / second_norm)))
    return float(2.0 * math.acos(np.clip(cosine, -1.0, 1.0)))


def classify_missing(missing: Sequence[str], roles: Mapping[str, Sequence[str]]) -> Optional[str]:
    """The missing state of a set of lost cameras: one of MAIL-Bench's three, or ``partial``."""
    lost = frozenset(missing)
    if not lost:
        return None
    wrist, third = frozenset(roles["wrist"]), frozenset(roles["third_person"])
    for state, cameras in (("wrist_missing", wrist), ("agentview_missing", third),
                           ("all_vision_missing", wrist | third)):
        if lost == cameras:
            return state
    return PARTIAL_STATE


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class LightweightConfig:
    min_generate_prefix_steps: int = 64
    wrist_flow_confidence_threshold: float = 0.05
    third_flow_confidence_threshold: float = 0.08
    wrist_translation_budget_m: float = 0.15
    wrist_rotation_budget_rad: float = 0.70
    third_translation_budget_m: float = 0.30
    third_rotation_budget_rad: float = 0.70

    def validate(self) -> None:
        if self.min_generate_prefix_steps < 0:
            raise ValueError("min_generate_prefix_steps cannot be negative")
        for name in ("wrist_flow_confidence_threshold", "third_flow_confidence_threshold"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("wrist_translation_budget_m", "wrist_rotation_budget_rad",
                     "third_translation_budget_m", "third_rotation_budget_rad"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")


@dataclass(frozen=True)
class MotionConfig:
    """Where the robot state holds the poses that the motion budgets read, as ``[start, stop)``; the base's are null for
    a robot without a mobile base."""
    end_effector_position: tuple[int, int] = (0, 3)
    end_effector_rotation: tuple[int, int] = (3, 7)
    base_position: Optional[tuple[int, int]] = (7, 10)
    base_rotation: Optional[tuple[int, int]] = (10, 14)

    def validate(self) -> None:
        for name in ("end_effector_position", "end_effector_rotation", "base_position", "base_rotation"):
            pair = getattr(self, name)
            if pair is None and name.startswith("base_"):
                continue
            if (pair is None or len(pair) != 2 or not all(isinstance(index, int) for index in pair)
                    or not 0 <= pair[0] < pair[1]):
                raise ValueError(f"motion.{name} must be a [start, stop) index pair, got {pair!r}")

    def state_length(self) -> int:
        """The shortest robot state every pair fits in."""
        return max(pair[1] for pair in (self.end_effector_position, self.end_effector_rotation,
                                        self.base_position, self.base_rotation) if pair is not None)


@dataclass(frozen=True)
class WorldModelConfig:
    third_max_generations: int = 8
    max_innovation: float = 0.35
    max_state_ood_fraction: float = 0.35
    max_visible_validation_error: float = 0.20
    third_min_innovation_when_moving: float = 0.002
    moving_translation_metres: float = 0.012
    moving_rotation_radians: float = 0.12
    max_consecutive_world_errors: int = 3
    #: Per call: a hung service fails the act.
    rpc_timeout_seconds: float = 120.0

    def validate(self) -> None:
        if min(self.third_max_generations, self.max_consecutive_world_errors) < 1:
            raise ValueError("generation caps and the error budget must be positive")
        if not self.rpc_timeout_seconds > 0:
            raise ValueError("rpc_timeout_seconds must be positive")
        fractions = (self.max_state_ood_fraction, self.max_innovation, self.max_visible_validation_error,
                     self.third_min_innovation_when_moving)
        if any(not np.isfinite(value) or value < 0 for value in fractions):
            raise ValueError("quality thresholds must be finite and non-negative")
        if max(self.max_state_ood_fraction, self.max_innovation, self.max_visible_validation_error) > 1:
            raise ValueError("fraction thresholds must not exceed one")
        if min(self.moving_translation_metres, self.moving_rotation_radians) < 1e-12:
            raise ValueError("motion thresholds must be positive")


@dataclass(frozen=True)
class RouteConfig:
    sections: Mapping[str, str] = field(default_factory=lambda: {
        "wrist_missing": "lightweight",
        "agentview_missing": "world_model",
        "all_vision_missing": "lightweight",
    })
    lightweight: LightweightConfig = field(default_factory=LightweightConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    motion: MotionConfig = field(default_factory=MotionConfig)

    def validate(self) -> None:
        unknown = set(self.sections) - set(MISSING_STATES)
        missing = set(MISSING_STATES) - set(self.sections)
        if unknown or missing:
            raise ValueError(f"sections must name exactly {MISSING_STATES}; "
                             f"unknown={sorted(unknown)} missing={sorted(missing)}")
        for state, route in self.sections.items():
            if route not in ROUTES:
                raise ValueError(f"section {state!r} names unknown route {route!r}")
            if route == "world_model" and state != "agentview_missing":
                raise ValueError(f"the world-model route serves the third-person section only, not {state!r}")
        self.lightweight.validate()
        self.world_model.validate()
        self.motion.validate()

    def route_for(self, state: str) -> str:
        """The route of a missing state; a partial one is ``structural``."""
        return "structural" if state == PARTIAL_STATE else self.sections[state]

    @classmethod
    def load(cls, path: Path | str) -> "RouteConfig":
        """The config of a JSON file; a key that is not known is refused."""
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            blocks = {"lightweight": LightweightConfig, "world_model": WorldModelConfig, "motion": MotionConfig}
            unknown = [key for key in payload if key != "sections" and key not in blocks] + [
                f"{name}.{key}" for name, block in blocks.items() for key in payload.get(name, {})
                if key not in block.__dataclass_fields__]
            if unknown:
                raise ValueError(f"unknown keys {sorted(unknown)}")
            values = {name: {key: tuple(value) if isinstance(value, list) else value
                             for key, value in payload.get(name, {}).items()} for name in blocks}
            config = cls(dict(payload.get("sections", {})), **{name: blocks[name](**values[name]) for name in blocks})
            config.validate()
        except (AttributeError, TypeError, ValueError) as error:
            raise ValueError(f"route config {path}: {error}") from error
        return config

    def without_world_model(self) -> "RouteConfig":
        """The config with ``structural`` in place of ``world_model``."""
        return replace(self, sections={state: "structural" if route == "world_model" else route
                                       for state, route in self.sections.items()})


# --------------------------------------------------------------------------- #
# Per-group state, queries and decisions
# --------------------------------------------------------------------------- #
@dataclass
class GroupState:
    """A camera group over one episode."""

    onset_step: int = -1        # the first query of its present or last loss
    withdrawn: bool = False
    withdraw_reason: str = ""
    withdraw_step: int = -1
    generated_queries: int = 0
    #: The episode's motion at the group's onset, which is not charged to the group.
    motion_baseline: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True, eq=False)
class RoutedQuery:
    """A query as ``route`` saw it."""

    step: int
    state: np.ndarray
    real: dict[str, np.ndarray]         # the available cameras' frames
    missing: list[str]
    language: str


@dataclass
class Decision:
    """A camera group's decision at one query."""

    outcome: str                                                  # "observed", "generated" or "missing"
    reason: str
    detail: dict[str, Any] = field(default_factory=dict)          # the values it was taken on
    frames: dict[str, np.ndarray] = field(default_factory=dict)   # the generated views
    withdraws: bool = False     # for the rest of the episode
    gated: bool = False         # a prediction was checked, accepted or not


@dataclass
class RoutedInput:
    """The real and generated views at one query, and the query's trace row."""

    images: dict[str, np.ndarray]
    logical_availability: dict[str, bool]   # by group
    trace: dict[str, Any]


def _rounded_flow(diagnostics: Mapping[str, Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """The flow diagnostics, rounded for the trace."""
    return {camera: {key: round(float(value), 6) for key, value in values.items()}
            for camera, values in diagnostics.items()}


class MintRouter:
    """Routes one episode after another; ``reset`` clears everything."""

    def __init__(self, config: RouteConfig, *, roles: Mapping[str, Sequence[str]], replan_steps: int,
                 world: Optional[WorldModel] = None, log: Optional[Callable[[str], None]] = None) -> None:
        """``roles``: the cameras of each of :data:`GROUPS`; ``replan_steps``: the steps from one query to the next."""
        config.validate()
        if world is None and "world_model" in config.sections.values():
            raise ValueError("a world_model section needs a world-model route; use "
                             "RouteConfig.without_world_model() to degrade it")
        if set(roles) != set(GROUPS):
            raise ValueError(f"roles must name exactly {GROUPS}, got {sorted(roles)}")
        self.roles = {group: tuple(str(camera) for camera in roles[group]) for group in GROUPS}
        self.cameras = tuple(camera for group in GROUPS for camera in self.roles[group])
        if not all(self.roles.values()) or len(set(self.cameras)) != len(self.cameras):
            raise ValueError(f"each role needs cameras of its own, got {self.roles}")
        self.config = config
        self.replan_steps = int(replan_steps)
        self.world = world
        self._world_works = False
        self._log = log or (lambda message: None)
        self.extrapolator = FlowExtrapolator()
        self._clear_episode()

    # ---------------------------------------------------------------- episode
    def _clear_episode(self) -> None:
        self.task: Optional[str] = None
        self.episode_index: Optional[int] = None
        self.seed: Optional[int] = None
        self.official_horizon: Optional[int] = None
        self.instruction: Optional[str] = None
        self.onset_step: Optional[int] = None
        self.failure_state: Optional[str] = None
        self.section_route: Optional[str] = None
        self.section_transitions: list[dict[str, Any]] = []
        self.groups = {name: GroupState() for name in GROUPS}
        self.stats: dict[str, int] = {"queries": 0, "world_queries": 0, "world_accepted": 0, "world_errors": 0,
                                      "world_infrastructure_errors": 0}
        self.extrapolator.reset()
        self._last_query: Optional[RoutedQuery] = None
        self._motion = {"eef_translation": 0.0, "eef_rotation": 0.0, "base_translation": 0.0, "base_rotation": 0.0}
        self._trusted: Optional[RoutedQuery] = None     # the last query with every camera
        self._world_primed = False
        self._consecutive_world_errors = 0
        self._generations = 0                           # predictions since the third-person onset
        self._pending: Optional[WorldPrediction] = None

    def reset(self, *, seed: int, task: Optional[str], episode_index: Optional[int],
              official_horizon: Optional[int], instruction: Optional[str] = None) -> None:
        """Start an episode. Of its facts only ``seed`` is used; the others are recorded."""
        self._clear_episode()
        self.seed = int(seed)
        self.task = task
        self.episode_index = episode_index
        self.official_horizon = None if official_horizon is None else int(official_horizon)
        self.instruction = None if instruction is None else str(instruction)

    # ------------------------------------------------------------------ route
    def route(self, *, step: int, cameras: Mapping[str, Any], availability: Mapping[str, bool],
              robot_state: Any, language: str) -> RoutedInput:
        """Each group's decision at the query at ``step``: what the policy receives, and the trace row."""
        missing = [camera for camera in self.cameras if not bool(availability[camera])]
        real = {camera: np.ascontiguousarray(np.asarray(cameras[camera], dtype=np.uint8))
                for camera in self.cameras if camera not in missing}
        query = RoutedQuery(int(step), self._state_vector(robot_state), real, missing, str(language))
        self._check_query_interval(query)
        self.stats["queries"] += 1
        self._update_section(query)
        self._update_motion(query)
        if not missing:
            self._trusted = query
        extrapolated = self.extrapolator.extrapolate(real, missing)
        decisions = {group: self._decide(group, query, extrapolated) for group in self.roles}
        images, logical = self._apply_decisions(decisions, query)
        trace = self._trace_row(query, decisions, logical)
        self._spend_or_refund(decisions)
        self._last_query = query
        return RoutedInput(images=images, logical_availability=logical, trace=trace)

    def _state_vector(self, robot_state: Any) -> np.ndarray:
        flat = np.array(robot_state, dtype=np.float64).reshape(-1)
        if flat.size < self.config.motion.state_length():
            raise ValueError(f"the robot state has {flat.size} values; the route config's motion slices "
                             f"read {self.config.motion.state_length()}")
        return flat

    def _check_query_interval(self, query: RoutedQuery) -> None:
        """A query comes ``replan_steps`` after the previous one, or earlier while a camera is missing or when one
        returns."""
        previous = self._last_query
        if previous is None:
            return
        interval = query.step - previous.step
        early = (query.missing or previous.missing) and 0 < interval < self.replan_steps
        if interval != self.replan_steps and not early:
            raise RuntimeError(
                f"query interval {interval} at act.step {query.step} (previous {previous.step}): {self.replan_steps} "
                f"actions are executed per query, fewer only when a camera is lost or returns "
                f"(missing={sorted(query.missing)}, before {sorted(previous.missing)})")

    def _update_section(self, query: RoutedQuery) -> None:
        """Record each group's onset and the missing state, which a second loss or a return changes."""
        before = self._last_query.missing if self._last_query else []
        for group, cameras in self.roles.items():
            if any(camera in query.missing for camera in cameras) and not any(camera in before for camera in cameras):
                self.groups[group].onset_step = query.step
                if group == "third_person":
                    # Every loss starts from the last real views.
                    self._world_primed, self._generations = False, 0
        state = classify_missing(query.missing, self.roles)
        if state == self.failure_state:
            return
        section = None if state is None else self.config.route_for(state)
        if self.onset_step is None:
            self.onset_step = query.step
        else:
            self.section_transitions.append({"step": query.step, "from": self.failure_state, "to": state,
                                             "from_section": self.section_route, "to_section": section,
                                             "missing": sorted(query.missing)})
        self.failure_state, self.section_route = state, section

    def _update_motion(self, query: RoutedQuery) -> None:
        """Add the pose change since the previous query. The change up to the onset query is left out."""
        if self.onset_step is not None and query.step > self.onset_step:
            motion, state, previous = self.config.motion, query.state, self._last_query.state
            position, rotation = slice(*motion.end_effector_position), slice(*motion.end_effector_rotation)
            self._motion["eef_translation"] += float(np.linalg.norm(state[position] - previous[position]))
            self._motion["eef_rotation"] += quaternion_angle(previous[rotation], state[rotation])
            if motion.base_position is not None:
                base = slice(*motion.base_position)
                self._motion["base_translation"] += float(np.linalg.norm(state[base] - previous[base]))
            if motion.base_rotation is not None:
                base = slice(*motion.base_rotation)
                self._motion["base_rotation"] += quaternion_angle(previous[base], state[base])
        for group_state in self.groups.values():
            if group_state.onset_step == query.step:
                group_state.motion_baseline = dict(self._motion)

    def group_motion(self, group: str) -> dict[str, float]:
        """The motion since the group's onset."""
        baseline = self.groups[group].motion_baseline
        return {key: value - baseline.get(key, 0.0) for key, value in self._motion.items()}

    # -------------------------------------------------- the pending prediction
    def _prediction_for(self, query: RoutedQuery) -> Optional[WorldPrediction]:
        """A prediction is only for the query ``replan_steps`` after the one that asked for it."""
        if self._pending is None or query.step != self._last_query.step + self.replan_steps:
            return None
        return self._pending

    def _spend_or_refund(self, decisions: Mapping[str, Decision]) -> None:
        """The cap counts only the predictions that were checked."""
        if self._pending is not None and not any(decision.gated for decision in decisions.values()):
            self._generations -= 1
        self._pending = None

    # -------------------------------------------------------------- decisions
    def _decide(self, group: str, query: RoutedQuery, extrapolated: Mapping[str, np.ndarray]) -> Decision:
        """The group's decision, by the section's route."""
        lost = [camera for camera in self.roles[group] if camera in query.missing]
        if not lost:
            return Decision("observed", HEALTHY)
        if self.groups[group].withdrawn:
            return Decision("missing", WITHDRAWN_LATCHED)
        if any(camera not in extrapolated for camera in lost):
            return Decision("missing", NO_HEALTHY_FRAME_AT_ONSET, withdraws=True)
        if self.section_route == "lightweight":
            return self._lightweight_decision(group, query.step, extrapolated)
        if self.section_route == "world_model":
            return self._world_model_decision(query)
        reason = PARTIAL_STRUCTURAL_MISSING if self.failure_state == PARTIAL_STATE else STRUCTURAL_MISSING
        return Decision("missing", reason)

    def _lightweight_decision(self, group: str, step: int, extrapolated: Mapping[str, np.ndarray]) -> Decision:
        """Serve the extrapolated views through the minimum prefix, then while the checks pass."""
        lightweight = self.config.lightweight
        flow = {camera: self.extrapolator.flow_diagnostics(camera) for camera in self.roles[group]}
        detail: dict[str, Any] = {"flow": _rounded_flow(flow)}
        frames = {camera: extrapolated[camera] for camera in flow}
        if step - self.groups[group].onset_step < int(lightweight.min_generate_prefix_steps):
            return Decision("generated", MINIMUM_GENERATED_PREFIX, detail, frames)
        threshold = (lightweight.wrist_flow_confidence_threshold if group == "wrist"
                     else lightweight.third_flow_confidence_threshold)
        worst = min(flow, key=lambda camera: flow[camera]["confidence"])
        confidence = float(flow[worst]["confidence"])
        if confidence < threshold:
            detail.update(camera=worst, confidence=confidence, threshold=threshold)
            return Decision("missing", FLOW_UNRELIABLE, detail, withdraws=True)
        return self._motion_decision(group, detail, frames)

    def _motion_decision(self, group: str, detail: dict[str, Any], frames: dict[str, np.ndarray]) -> Decision:
        """The wrist moves with the end effector and the base, the third-person views with the base."""
        motion = self.group_motion(group)
        lightweight = self.config.lightweight
        if group == "wrist":
            translation = motion["eef_translation"] + motion["base_translation"]
            rotation = motion["eef_rotation"] + motion["base_rotation"]
            if translation > lightweight.wrist_translation_budget_m:
                detail.update(translation=translation, budget=lightweight.wrist_translation_budget_m)
                return Decision("missing", WRIST_TRANSLATION_BUDGET_EXHAUSTED, detail, withdraws=True)
            if rotation > lightweight.wrist_rotation_budget_rad:
                detail.update(rotation=rotation, budget=lightweight.wrist_rotation_budget_rad)
                return Decision("missing", WRIST_ROTATION_BUDGET_EXHAUSTED, detail, withdraws=True)
            return Decision("generated", WRIST_MOTION_WITHIN_BUDGET, detail, frames)
        translation, rotation = motion["base_translation"], motion["base_rotation"]
        if translation > lightweight.third_translation_budget_m:
            detail.update(translation=translation, budget=lightweight.third_translation_budget_m)
            return Decision("missing", THIRD_TRANSLATION_BUDGET_EXHAUSTED, detail, withdraws=True)
        if rotation > lightweight.third_rotation_budget_rad:
            detail.update(rotation=rotation, budget=lightweight.third_rotation_budget_rad)
            return Decision("missing", THIRD_ROTATION_BUDGET_EXHAUSTED, detail, withdraws=True)
        return Decision("generated", THIRD_RELIABILITY_WITHIN_BUDGET, detail, frames)

    def _world_model_decision(self, query: RoutedQuery) -> Decision:
        """Check the prediction made for this query; without one the views stay missing until the next."""
        prediction = self._prediction_for(query)
        if prediction is not None:
            return self._check_prediction(prediction, query.real)
        if self._pending is None and self._generations >= self.config.world_model.third_max_generations:
            return Decision("missing", GENERATION_HORIZON_EXHAUSTED, withdraws=True)
        return Decision("missing", BOOTSTRAP_MISSING)

    def _check_prediction(self, prediction: WorldPrediction, real: Mapping[str, np.ndarray]) -> Decision:
        """One rejected camera withdraws the group. Accepted views are resized to their cameras' size."""
        cameras = self.roles["third_person"]
        error = visible_view_validation(prediction.validation_frames, real)
        metadata = {**prediction.metadata, "visible_validation_error": error}
        innovation = {camera: float(prediction.innovation.get(camera, float("nan"))) for camera in cameras}
        verdicts = {camera: decide(innovation=innovation[camera], metadata=metadata, config=self.config.world_model)
                    for camera in cameras}
        detail = {"visible_validation_error": error, "innovation": innovation, "generation": self._generations,
                  "gate": {camera: reason for camera, (_, reason) in verdicts.items()}}
        rejected = [camera for camera, (accepted, _) in verdicts.items() if not accepted]
        if rejected:
            detail["camera"] = rejected[0]
            return Decision("missing", verdicts[rejected[0]][1], detail, withdraws=True, gated=True)
        frames = {camera: resize_generated(prediction.frames[camera], self._trusted.real[camera])
                  for camera in cameras}
        return Decision("generated", ACCEPTED, detail, frames, gated=True)

    def _apply_decisions(self, decisions: Mapping[str, Decision],
                         query: RoutedQuery) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
        """Carry the decisions out; the views and the group availability that the policy receives."""
        images = dict(query.real)
        for group, decision in decisions.items():
            if decision.withdraws:
                self._withdraw(group, decision.reason, query.step)
            if decision.outcome == "generated":
                self.groups[group].generated_queries += 1
                if decision.gated:
                    self.stats["world_accepted"] += 1
                images.update(decision.frames)
        return images, {group: decision.outcome != "missing" for group, decision in decisions.items()}

    def _withdraw(self, group: str, reason: str, step: int) -> None:
        """Withdraw the group for the rest of the episode."""
        state = self.groups[group]
        state.withdrawn = True
        state.withdraw_reason = reason
        state.withdraw_step = int(step)
        self._log(f"[MINT] withdrawal task={self.task} episode={self.episode_index} "
                  f"group={group} step={step} outage_age={step - state.onset_step} "
                  f"reason={reason} -> structural missing for the rest of the episode")

    def _trace_row(self, query: RoutedQuery, decisions: Mapping[str, Decision],
                   logical: Mapping[str, bool]) -> dict[str, Any]:
        """The query's row of the route log."""
        return {
            "task": self.task, "episode_index": self.episode_index, "step": query.step, "missing": query.missing,
            "failure_state": self.failure_state, "section": self.section_route, "onset_step": self.onset_step,
            "group_onsets": {group: (None if state.onset_step < 0 else state.onset_step)
                             for group, state in self.groups.items()},
            "groups": {group: {"outcome": decision.outcome, "reason": decision.reason, **decision.detail}
                       for group, decision in decisions.items()},
            "motion": {key: round(value, 6) for key, value in self._motion.items()},
            "logical_availability": dict(logical),
        }

    # ------------------------------------------------------- world-model route
    def after_policy(self, step: int, chunk: np.ndarray) -> Optional[dict[str, Any]]:
        """Ask the world model for the next query's views. The note says what was generated, skipped or failed."""
        if self.section_route != "world_model" or self.groups["third_person"].withdrawn:
            return None
        query = self._last_query
        if query is None or query.step != int(step):
            raise RuntimeError("after_policy must follow route() for the same step")
        if self._generations >= self.config.world_model.third_max_generations:
            return {"skipped": "generation_cap_reached"}
        if self._trusted is None:
            return {"skipped": "no_query_with_every_camera"}
        chunk = np.asarray(chunk, dtype=np.float32)
        if chunk.ndim != 2 or chunk.shape[0] < self.replan_steps:
            raise ValueError("the world-model route needs the full predicted chunk")
        try:
            return self._predict(query, chunk)
        except Exception as error:  # noqa: BLE001 - counted, or raised again
            return self._handle_world_model_error(query.step, error)

    def _predict(self, query: RoutedQuery, chunk: np.ndarray) -> dict[str, Any]:
        """Predict the next query's views and keep them pending; the note."""
        if not self._world_primed:
            # The benchmark's reset seed: the fault conditions of a scene share one stream.
            self.world.reset(self._trusted.real, self._trusted.state, seed=self.seed)
            self._world_primed = True
        prediction = self.world.step(visible_frames=query.real, unavailable=list(query.missing),
                                     state=query.state, chunk=chunk, instruction=query.language)
        self._pending, self._world_works = prediction, True
        self._generations += 1
        self._consecutive_world_errors = 0
        self.stats["world_queries"] += 1
        return {"generated": sorted(prediction.frames), "generation": self._generations,
                "innovation": {camera: float(value) for camera, value in prediction.innovation.items()}}

    def _handle_world_model_error(self, step: int, error: Exception) -> dict[str, Any]:
        """An infrastructure failure fails the act; ``max_consecutive_world_errors`` soft errors in a row withdraw the
        group."""
        self._consecutive_world_errors += 1
        self.stats["world_errors"] += 1
        # A world model that has never worked is broken.
        infrastructure = not self._world_works or is_infrastructure_failure(error)
        self._log(f"[MINT] world-model error task={self.task} episode={self.episode_index} "
                  f"step={step} ({self._consecutive_world_errors}"
                  f"{', infrastructure' if infrastructure else ''}): "
                  f"{type(error).__name__}: {error}")
        if infrastructure:
            self.stats["world_infrastructure_errors"] += 1
            # A failure that --retry-invalid runs again: the load on a machine is not the policy's result.
            raise RuntimeError(f"the world model failed at step {step}: {type(error).__name__}: {error}") from error
        if self._consecutive_world_errors >= self.config.world_model.max_consecutive_world_errors:
            self._withdraw("third_person", WORLD_MODEL_ERROR, step)
        return {"error": f"{type(error).__name__}: {error}"}

    # ---------------------------------------------------------------- report
    def episode_summary(self) -> dict[str, Any]:
        """The episode's row of the route log."""
        return {
            "task": self.task, "episode_index": self.episode_index, "seed": self.seed,
            "instruction": self.instruction, "official_horizon": self.official_horizon,
            "onset_step": self.onset_step, "failure_state": self.failure_state, "section": self.section_route,
            "groups": {name: {"onset_step": state.onset_step, "withdrawn": state.withdrawn,
                              "withdraw_step": state.withdraw_step, "withdraw_reason": state.withdraw_reason,
                              "generated_queries": state.generated_queries}
                       for name, state in self.groups.items()},
            "section_transitions": list(self.section_transitions),
            **self.stats,
        }
