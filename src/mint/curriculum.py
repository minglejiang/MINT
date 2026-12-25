"""The availability curriculum: which camera groups each training episode loses, and when."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Literal, Mapping

import numpy as np

CameraScope = Literal["clean", "wrist", "third_person", "both"]
FaultMode = Literal["clean", "missing"]
CAMERAS = ("third_person", "wrist")
SCOPES: tuple[CameraScope, ...] = ("clean", "wrist", "third_person", "both")


def h01(*keys: object) -> float:
    payload = "|".join(str(key) for key in keys).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") / 2**64


@dataclass(frozen=True)
class ScopeCompleteSchedule:
    salt: str
    scope_rates: tuple[float, float, float, float] = (0.60, 0.17, 0.17, 0.06)
    p_sustained: float = 0.7
    onset_fraction_low: float = 0.3
    onset_fraction_high: float = 0.7
    burst_frames: int = 15
    burst_available_rate: float = 0.5

    def validate(self) -> None:
        probabilities = (*self.scope_rates, self.p_sustained, self.burst_available_rate)
        if any(value < 0.0 or value > 1.0 for value in probabilities):
            raise ValueError("schedule probabilities must lie in [0, 1]")
        if len(self.scope_rates) != len(SCOPES) or abs(sum(self.scope_rates) - 1.0) > 1e-8:
            raise ValueError("scope_rates must contain four probabilities summing to one")
        if not 0.0 <= self.onset_fraction_low <= self.onset_fraction_high <= 1.0:
            raise ValueError("invalid onset interval")
        if self.burst_frames < 1:
            raise ValueError("burst_frames must be positive")


def scope_for_episode(task: object, episode: int, schedule: ScopeCompleteSchedule) -> CameraScope:
    """The episode's availability state."""
    schedule.validate()
    value = h01(task, int(episode), "scope", schedule.salt)
    cumulative = 0.0
    for scope, rate in zip(SCOPES, schedule.scope_rates):
        cumulative += rate
        if value < cumulative:
            return scope
    return SCOPES[-1]


def scope_contains(scope: CameraScope, camera: str) -> bool:
    if camera not in CAMERAS:
        raise ValueError(f"unknown camera: {camera}")
    return scope == "both" or scope == camera


def fault_mode(task: object, episode: int, frame: int, episode_length: int, camera: str,
               schedule: ScopeCompleteSchedule) -> FaultMode:
    """``clean`` or ``missing`` for one camera group at one frame."""
    episode, frame = int(episode), int(frame)   # one text for every integer type
    if episode_length < 1 or frame < 0 or frame >= episode_length:
        raise ValueError("frame must lie inside a non-empty episode")
    scope = scope_for_episode(task, episode, schedule)
    if not scope_contains(scope, camera):
        return "clean"
    if h01(task, episode, "regime", schedule.salt) < schedule.p_sustained:
        fraction = schedule.onset_fraction_low + (
            schedule.onset_fraction_high - schedule.onset_fraction_low
        ) * h01(task, episode, "onset", schedule.salt)
        onset = max(1, min(episode_length - 1, int(fraction * episode_length)))
        if frame < onset:
            return "clean"
    else:
        burst = frame // schedule.burst_frames
        if h01(task, episode, burst, "available", schedule.salt) < schedule.burst_available_rate:
            return "clean"
    return "missing"


def availability(task: object, episode: int, frame: int, episode_length: int,
                 schedule: ScopeCompleteSchedule) -> dict[str, bool]:
    """Whether each camera group is available at one frame."""
    return {
        camera: fault_mode(task, episode, frame, episode_length, camera, schedule) == "clean"
        for camera in CAMERAS
    }


def apply_availability(images: Mapping[str, np.ndarray], view_groups: Mapping[str, str],
                       available: Mapping[str, bool]) -> tuple[dict[str, np.ndarray], dict[str, bool]]:
    """The images with each missing view zeroed, and each view's availability flag."""
    if set(view_groups) != set(images) or not set(view_groups.values()) <= set(CAMERAS):
        raise ValueError("view_groups must map every image to one of the camera groups")
    flags = {view: bool(available[group]) for view, group in view_groups.items()}
    return {view: image if flags[view] else np.zeros_like(image) for view, image in images.items()}, flags
