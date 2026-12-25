"""The world-model service: a backend behind MINT's contract, over a local connection."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
import json
from multiprocessing import AuthenticationError
from multiprocessing.connection import Connection, Listener
import traceback
from typing import Any, Mapping, Optional, Protocol, Sequence

import numpy as np

PROTOCOL = "mint_world_model_rpc"
#: ``innovation`` is the pixel change from the frame a prediction starts at.
METRIC_SEMANTICS = "normalized_temporal_innovation_not_uncertainty"


@dataclass(frozen=True)
class WorldModelPrediction:
    """What a backend returns.

    ``frames`` is one HxWx3 uint8 view for every camera of the reset: the camera's whole view, at any size. The
    reliability checks read ``metadata``: ``state_ood_fraction``, the share of conditioning values outside the model's
    training range, and ``translation_horizon_m`` and ``rotation_horizon_rad``, the end-effector motion that the chunk
    commands, in metres and radians. The service adds the other fields.
    """

    frames: Mapping[str, np.ndarray]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    innovation: Mapping[str, float] = field(default_factory=dict)
    validation_frames: Mapping[str, np.ndarray] = field(default_factory=dict)


class WorldModelBackend(Protocol):
    """What a world model implements to be served.

    Every set of frames is a dict by camera name. Frames, states and actions are MAIL-Bench's, described in its
    docs/REFERENCE_ENVIRONMENT.md. The model runs deterministically, so that two processes predict the same views.
    """

    #: Control steps from the state a prediction starts at to the views it predicts.
    control_horizon: int

    def reset(self, frames: Mapping[str, np.ndarray], state: np.ndarray, *, seed: Optional[int] = None) -> None:
        """Start from the last view of every camera before a loss, and the robot state at those views. Every random
        number comes from ``seed``, an unsigned 64-bit integer."""

    def predict(self, seed_frames: Mapping[str, np.ndarray], state: np.ndarray, chunk: np.ndarray,
                instruction: str) -> WorldModelPrediction:
        """The views ``control_horizon`` steps after ``state``, under ``chunk``, the actions up to then. ``seed_frames``
        holds the real frame of each available camera and the last prediction of each missing one, at first the view
        that ``reset`` gave."""


def normalized_frame_change(generated: np.ndarray, reference: np.ndarray) -> float:
    """Mean absolute pixel change in [0, 1] from ``reference`` to ``generated``."""
    from PIL import Image

    prediction = np.asarray(generated)
    target = np.asarray(reference)
    for name, value in (("generated", prediction), ("reference", target)):
        if value.ndim != 3 or value.shape[-1] != 3 or value.dtype != np.uint8:
            raise ValueError(f"{name} frame must be HxWx3 uint8")
    if target.shape != prediction.shape:
        target = np.asarray(
            Image.fromarray(target).resize(
                (prediction.shape[1], prediction.shape[0]),
                Image.Resampling.BICUBIC,
            ),
            dtype=np.uint8,
        )
    return float(
        np.mean(np.abs(prediction.astype(np.float32) - target.astype(np.float32)))
        / 255.0
    )


def _frame(frame: np.ndarray, *, name: str) -> np.ndarray:
    value = np.asarray(frame)
    if value.ndim != 3 or value.shape[-1] != 3:
        raise ValueError(f"{name} must have shape HxWx3")
    if value.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8")
    return np.ascontiguousarray(value).copy()


def _state(state: Any) -> np.ndarray:
    value = np.asarray(state, dtype=np.float64)
    if value.ndim != 1 or value.size == 0 or not np.isfinite(value).all():
        raise ValueError("state must be a finite vector")
    return value.copy()


class CausalWorldModelGenerator:
    """Gives the backend real frames of the available cameras alone, and returns the views of the missing ones."""

    def __init__(self, backend: WorldModelBackend) -> None:
        self.backend = backend
        self.cameras: tuple[str, ...] = ()
        self._last_trusted: dict[str, np.ndarray] = {}
        self._last_generated: dict[str, np.ndarray] = {}
        self._primed = False

    def reset(self, frames: Mapping[str, np.ndarray], state: Any, *, seed: Optional[int] = None) -> None:
        if not frames:
            raise ValueError("reset requires a trusted frame of every camera")
        clean = {str(camera): _frame(frame, name=str(camera)) for camera, frame in frames.items()}
        vector = _state(state)
        if seed is None:
            self.backend.reset(clean, vector.copy())
        else:
            self.backend.reset(clean, vector.copy(), seed=int(seed))
        self.cameras = tuple(clean)
        self._last_trusted = {camera: frame.copy() for camera, frame in clean.items()}
        self._last_generated = {}
        self._primed = True

    def step(
        self,
        *,
        visible_frames: Mapping[str, np.ndarray],
        unavailable: Sequence[str],
        state: Any,
        chunk: Any,
        instruction: str,
    ) -> WorldModelPrediction:
        if not self._primed:
            raise RuntimeError("reset must be called before step")
        failed = frozenset(str(camera) for camera in unavailable)
        unknown = failed.difference(self.cameras)
        if unknown:
            raise ValueError(f"unknown cameras: {sorted(unknown)}")
        if set(visible_frames) != set(self.cameras).difference(failed):
            raise ValueError(
                "visible_frames must contain exactly the cameras that remain available; "
                "post-fault images from unavailable cameras are forbidden"
            )
        actions = np.asarray(chunk, dtype=np.float64)
        if actions.ndim != 2 or actions.shape[0] < 1:
            raise ValueError("chunk must have shape (actions, action dimension)")
        if not np.isfinite(actions).all():
            raise ValueError("chunk contains non-finite values")
        vector = _state(state)

        # A missing camera starts from its last prediction, or from its last trusted frame.
        seed_frames: dict[str, np.ndarray] = {}
        for camera in self.cameras:
            if camera in failed:
                source = self._last_generated.get(camera, self._last_trusted[camera])
            else:
                source = _frame(visible_frames[camera], name=camera)
                self._last_trusted[camera] = source.copy()
            seed_frames[camera] = source.copy()

        prediction = self.backend.predict(seed_frames, vector.copy(), actions.copy(), str(instruction))
        if set(prediction.frames) != set(self.cameras):
            raise RuntimeError("the world-model backend must predict every camera's view")
        predicted = {
            camera: _frame(prediction.frames[camera], name=f"predicted {camera}")
            for camera in self.cameras
        }
        metadata = {**dict(prediction.metadata), "metric_semantics": METRIC_SEMANTICS}
        for key in ("state_ood_fraction", "translation_horizon_m", "rotation_horizon_rad"):
            if hasattr(metadata.get(key), "__float__"):
                # Any library's number becomes a Python float; what float() refuses is left for the router's checks.
                with contextlib.suppress(TypeError, ValueError, OverflowError):
                    metadata[key] = float(metadata[key])
        missing = [camera for camera in self.cameras if camera in failed]
        self._last_generated = {camera: predicted[camera].copy() for camera in missing}
        # The other predictions serve the next query's consistency check.
        return WorldModelPrediction(
            frames={camera: predicted[camera] for camera in missing},
            metadata=metadata,
            innovation={camera: normalized_frame_change(predicted[camera], seed_frames[camera])
                        for camera in missing},
            validation_frames={camera: predicted[camera] for camera in self.cameras if camera not in failed},
        )


def serve(backend: WorldModelBackend, *, host: str = "127.0.0.1", port: int, authkey: str,
          provenance: Optional[Mapping[str, Any]] = None) -> None:
    """Serve ``backend`` until the process ends, one connection at a time. ``provenance`` identifies the model, by its
    weight digest for example. It listens on 127.0.0.1 unless ``host`` says otherwise; use it on a machine you trust."""
    generator = CausalWorldModelGenerator(backend)
    announced = {**dict(provenance or {}), "service_protocol": PROTOCOL,
                 "control_horizon": int(backend.control_horizon)}
    listener = Listener((host, int(port)), authkey=str(authkey).encode("utf-8"))
    print(json.dumps({"event": "ready", **announced}, sort_keys=True, default=str), flush=True)
    try:
        while True:
            try:
                connection = listener.accept()
            except (OSError, EOFError, AuthenticationError) as error:
                # A probe, a wrong key or a client that gave up: serve the next one.
                print(json.dumps({"event": "accept_failed", "error": f"{type(error).__name__}: {error}"}),
                      flush=True)
                continue
            try:
                _converse(connection, generator, announced)
            finally:
                connection.close()
    finally:
        listener.close()


def _converse(connection: Connection, generator: CausalWorldModelGenerator, announced: Mapping[str, Any]) -> None:
    """Answer one client until it sends ``close`` or the connection ends."""
    while True:
        try:
            request = connection.recv()
        except (EOFError, OSError) as error:
            # EOF is a clean close; a reset connection ends this client alone.
            if not isinstance(error, EOFError):
                print(json.dumps({"event": "connection_lost", "error": f"{type(error).__name__}: {error}"}),
                      flush=True)
            return
        done = False
        try:
            op = request.get("op")
            if op == "hello":
                reply = {"status": "ok", "provenance": dict(announced)}
            elif op == "reset":
                generator.reset(request["frames"], request["state"],
                                **({"seed": request["seed"]} if "seed" in request else {}))
                reply = {"status": "ok"}
            elif op == "step":
                result = generator.step(visible_frames=request["visible_frames"], unavailable=request["unavailable"],
                                        state=request["state"], chunk=request["chunk"],
                                        instruction=request["instruction"])
                reply = {"status": "ok", "frames": dict(result.frames), "innovation": dict(result.innovation),
                         "metadata": dict(result.metadata), "validation_frames": dict(result.validation_frames)}
            elif op == "close":
                reply, done = {"status": "ok"}, True
            else:
                raise ValueError(f"unknown operation: {op}")
        except Exception as error:  # noqa: BLE001 - answered to the client
            traceback.print_exc()   # for the service's log
            reply = {"status": "error", "error": f"{type(error).__name__}: {error}"}
        try:
            connection.send(reply)
        except (OSError, EOFError):
            # The client timed out: serve the next one.
            return
        if done:
            return
