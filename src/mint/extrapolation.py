"""The lightweight route: optical-flow extrapolation of a missing view.

The flow between the last two real frames warps the view at every query. The confidence falls with the flow's error, its
drift and the part of the view that has left the image.
"""
from __future__ import annotations

import math
from typing import Mapping, Sequence

import cv2
import numpy as np


class FlowExtrapolator:
    """Extrapolates each missing camera from its last two real frames."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._real: dict[str, list[np.ndarray]] = {}         # the last two real frames
        self._view: dict[str, np.ndarray] = {}               # the extrapolated view
        self._flow: dict[str, np.ndarray] = {}
        self._steps: dict[str, int] = {}                     # warps since the onset
        self._stats: dict[str, dict[str, float]] = {}

    def extrapolate(self, real: Mapping[str, np.ndarray], missing: Sequence[str]) -> dict[str, np.ndarray]:
        """The next view of each missing camera that has delivered a frame. A real frame starts its camera afresh."""
        for camera, frame in real.items():
            self._real[camera] = [*self._real.get(camera, [])[-1:], frame]
            self._flow.pop(camera, None)
        return {camera: self._next_view(camera) for camera in missing if camera in self._real}

    def _next_view(self, camera: str) -> np.ndarray:
        if camera not in self._flow:
            before, last = self._real[camera][0], self._real[camera][-1]
            flow = cv2.calcOpticalFlowFarneback(
                cv2.cvtColor(before, cv2.COLOR_RGB2GRAY), cv2.cvtColor(last, cv2.COLOR_RGB2GRAY),
                None, 0.5, 3, 15, 3, 5, 1.2, 0)
            magnitude = np.linalg.norm(flow, axis=-1)
            predicted = self._warp(before, flow)
            self._view[camera], self._flow[camera], self._steps[camera] = last, flow, 0
            self._stats[camera] = {
                "photometric_error": float(
                    np.mean(np.abs(predicted.astype(np.float32) - last.astype(np.float32))) / 255.0),
                "flow_median_pixels": float(np.median(magnitude)),
                "flow_p95_pixels": float(np.percentile(magnitude, 95)),
            }
        self._steps[camera] += 1
        self._view[camera] = self._warp(self._view[camera], self._flow[camera])
        return self._view[camera]

    def flow_diagnostics(self, camera: str) -> dict[str, float | int]:
        """The confidence of a missing camera's view, and what it is made of."""
        flow, steps, stats = self._flow[camera], self._steps[camera], self._stats[camera]
        height, width = flow.shape[:2]
        gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        source_x = gx - steps * flow[..., 0]
        source_y = gy - steps * flow[..., 1]
        support = (source_x >= 0) & (source_x <= width - 1) & (source_y >= 0) & (source_y <= height - 1)
        cumulative_p95 = float(stats["flow_p95_pixels"] * steps)
        diagonal = math.hypot(height, width)
        photo_confidence = math.exp(-stats["photometric_error"] / 0.12)
        drift_confidence = math.exp(-cumulative_p95 / max(0.5 * diagonal, 1.0))
        valid_support = float(np.mean(support))
        confidence = float(np.clip(photo_confidence * drift_confidence * math.sqrt(valid_support), 0.0, 1.0))
        return {"steps": steps, **stats, "valid_support_fraction": valid_support,
                "cumulative_p95_pixels": cumulative_p95, "confidence": confidence}

    @staticmethod
    def _warp(image: np.ndarray, flow: np.ndarray) -> np.ndarray:
        height, width = flow.shape[:2]
        gx, gy = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
        return cv2.remap(image, gx - flow[..., 0], gy - flow[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REPLICATE)
