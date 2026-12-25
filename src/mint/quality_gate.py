"""The world-model route's reliability checks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from mint.world_model_service import METRIC_SEMANTICS

if TYPE_CHECKING:
    from mint.router import WorldModelConfig


def _finite_float(metadata: Mapping[str, Any], key: str) -> float:
    try:
        value = float(metadata[key])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"world-model metadata is missing finite {key}") from error
    if not np.isfinite(value):
        raise ValueError(f"world-model metadata {key} is not finite")
    return value


def decide(*, innovation: float, metadata: Mapping[str, Any], config: "WorldModelConfig") -> tuple[bool, str]:
    """``(accepted, reason)`` for a predicted view."""
    change = float(innovation)
    if not np.isfinite(change) or change < 0:
        raise ValueError("innovation must be finite and non-negative")
    ood = _finite_float(metadata, "state_ood_fraction")
    translation = _finite_float(metadata, "translation_horizon_m")
    rotation = _finite_float(metadata, "rotation_horizon_rad")
    moving = translation >= config.moving_translation_metres or rotation >= config.moving_rotation_radians

    reason = "accepted"
    if metadata.get("metric_semantics") != METRIC_SEMANTICS:
        reason = "unknown_metric_semantics"
    elif not 0 <= ood <= config.max_state_ood_fraction:
        reason = "action_state_out_of_domain"
    elif metadata.get("visible_validation_error") is not None and (
            _finite_float(metadata, "visible_validation_error") > config.max_visible_validation_error):
        reason = "visible_view_prediction_mismatch"
    elif change > config.max_innovation:
        reason = "excessive_visual_drift"
    elif moving and change < config.third_min_innovation_when_moving:
        reason = "temporal_collapse"
    return reason == "accepted", reason
