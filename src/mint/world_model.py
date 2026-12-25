"""The world-model route's client, and the check and resizing of its predictions."""

from __future__ import annotations

from dataclasses import dataclass
from multiprocessing import AuthenticationError
from multiprocessing import connection as mp_connection
import socket
import struct
import time
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from mint.world_model_service import PROTOCOL


class WorldModel:
    """What the router needs from a world model."""

    def reset(self, trusted_frames: Mapping[str, np.ndarray], state: np.ndarray,
              *, seed: Optional[int] = None) -> None:
        """Start from the trusted frames; every random number comes from ``seed``."""
        raise NotImplementedError

    def step(self, *, visible_frames: Mapping[str, np.ndarray], unavailable: Sequence[str],
             state: np.ndarray, chunk: np.ndarray, instruction: str) -> "WorldPrediction":
        raise NotImplementedError


@dataclass(frozen=True)
class WorldPrediction:
    frames: Mapping[str, np.ndarray]           # camera id -> generated frame
    innovation: Mapping[str, float]
    metadata: Mapping[str, Any]
    validation_frames: Mapping[str, np.ndarray]  # the same, for the cameras that remained available


def visible_view_validation(predicted: Mapping[str, np.ndarray], actual: Mapping[str, np.ndarray]) -> Optional[float]:
    """The largest error, in [0, 1], of the available cameras' predictions; ``None`` without a prediction."""
    errors = []
    for camera, frame in actual.items():
        if camera in predicted:
            resized = resize_generated(predicted[camera], frame)
            errors.append(np.mean(np.abs(resized.astype(np.float32) - frame.astype(np.float32))) / 255.0)
    return float(max(errors)) if errors else None


def resize_generated(frame: np.ndarray, target: np.ndarray) -> np.ndarray:
    """``frame`` at the size of ``target``."""

    from PIL import Image

    source = np.asarray(frame)
    reference = np.asarray(target)
    if source.ndim != 3 or source.shape[-1] != 3 or source.dtype != np.uint8:
        raise ValueError("generated frame must be HxWx3 uint8")
    if reference.ndim != 3 or reference.shape[-1] != 3:
        raise ValueError("target frame must be HxWx3")
    height, width = reference.shape[:2]
    resized = Image.fromarray(source).resize((width, height), Image.Resampling.BICUBIC)
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


class WorldRPCTimeout(TimeoutError):
    """The service did not answer within the per-call timeout."""


class TimedRPCClient:
    """The service's client. The timeout is on the socket itself, so that the handshake, every send and every receive
    are bounded; after a timeout the next call reconnects."""

    def __init__(self, host: str, port: int, authkey: str, *, timeout_seconds: float) -> None:
        if not timeout_seconds > 0:
            raise ValueError("timeout_seconds must be positive")
        self._host, self._port = host, int(port)
        self._authkey = authkey.encode("utf-8")
        self.timeout_seconds = float(timeout_seconds)
        self._connection: Optional[mp_connection.Connection] = None
        #: What the service first announced; a reconnect must find the same.
        self.announced: Optional[Mapping[str, Any]] = None
        self._connect()

    def _connect(self) -> None:
        sock = socket.create_connection((self._host, self._port), timeout=self.timeout_seconds)
        try:
            whole = int(self.timeout_seconds)
            timeval = struct.pack("ll", whole, int((self.timeout_seconds - whole) * 1e6))
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVTIMEO, timeval)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDTIMEO, timeval)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.setblocking(True)   # the socket options replace the Python timeout
            conn = mp_connection.Connection(sock.detach())
        except BaseException:
            sock.close()
            raise
        try:
            # As multiprocessing.connection.Client does.
            mp_connection.answer_challenge(conn, self._authkey)
            mp_connection.deliver_challenge(conn, self._authkey)
            if self.announced is not None:
                # Another service than the first one fails the act.
                conn.send({"op": "hello"})
                announced = conn.recv().get("provenance")
                if announced != self.announced:
                    raise ConnectionError(f"world-model service reconnected as another service: it announces "
                                          f"{announced!r}, the first one announced {self.announced!r}")
        except BaseException as error:
            conn.close()
            if isinstance(error, AuthenticationError):
                raise AuthenticationError(f"the world-model service on {self._host}:{self._port} has another "
                                          "authkey") from error
            raise
        self._connection = conn

    def _drop(self) -> None:
        conn, self._connection = self._connection, None
        if conn is not None:
            try:
                conn.close()
            except OSError:
                pass

    #: What a timed-out socket call raises.
    TIMEOUT_ERRORS = (BlockingIOError, InterruptedError, socket.timeout, TimeoutError)

    def request(self, payload: Mapping[str, Any]) -> Mapping[str, Any]:
        if self._connection is None:
            try:
                self._connect()
            except self.TIMEOUT_ERRORS as error:
                # The service may still be busy with the call that timed out.
                raise WorldRPCTimeout(
                    f"world-model service did not complete the reconnect handshake for op "
                    f"{payload.get('op')!r} within {self.timeout_seconds:.0f}s") from error
        try:
            self._connection.send(dict(payload))
            reply = self._connection.recv()
        except self.TIMEOUT_ERRORS as error:
            self._drop()
            raise WorldRPCTimeout(
                f"world-model service did not answer op {payload.get('op')!r} within "
                f"{self.timeout_seconds:.0f}s") from error
        except (OSError, EOFError):
            self._drop()
            raise
        if not isinstance(reply, dict):
            self._drop()
            raise RuntimeError("world-model service returned a non-object response")
        if reply.get("status") != "ok":
            raise RuntimeError(f"world-model service error: {reply.get('error')}")
        return reply

    def hello(self) -> Mapping[str, Any]:
        reply = self.request({"op": "hello"})
        if self.announced is None:
            self.announced = dict(reply["provenance"])
        return reply

    def reset(self, frames: Mapping[str, np.ndarray], state: np.ndarray, *, seed: Optional[int] = None) -> None:
        payload = {"op": "reset", "frames": dict(frames), "state": np.asarray(state, dtype=np.float64)}
        if seed is not None:
            payload["seed"] = int(seed)
        self.request(payload)

    def step(self, *, visible_frames: Mapping[str, np.ndarray], unavailable: Sequence[str], state: np.ndarray,
             chunk: np.ndarray, instruction: str) -> Mapping[str, Any]:
        return self.request({
            "op": "step",
            "visible_frames": dict(visible_frames),
            "unavailable": tuple(unavailable),
            "state": np.asarray(state, dtype=np.float64),
            "chunk": np.asarray(chunk, dtype=np.float64),
            "instruction": str(instruction),
        })

    def close(self) -> None:
        try:
            if self._connection is not None:
                self.request({"op": "close"})
        finally:
            self._drop()


class WorldModelRoute(WorldModel):
    """The router's view of a running service."""

    def __init__(self, *, host: str, port: int, authkey: str, timeout_seconds: float, replan_steps: int,
                 connect_timeout_seconds: float = 0.0, log: Optional[Callable[[str], None]] = None) -> None:
        self.replan_steps = int(replan_steps)
        self.client = self._connect_with_retry(host, int(port), authkey, timeout_seconds, connect_timeout_seconds,
                                               log or (lambda message: None))
        self.provenance = dict(self.client.hello()["provenance"])
        if self.provenance.get("service_protocol") != PROTOCOL:
            raise RuntimeError(f"the world-model service speaks {self.provenance.get('service_protocol')!r}, "
                               f"expected {PROTOCOL!r}")
        # A prediction is used at the next query, so the two must be equal.
        horizon = self.provenance.get("control_horizon")
        if horizon != self.replan_steps:
            raise RuntimeError(f"{self.replan_steps} actions are executed per query, but the world model predicts "
                               f"{horizon} steps ahead: give --execution-horizon its control_horizon")

    @staticmethod
    def _connect_with_retry(host: str, port: int, authkey: str, timeout: float, connect_timeout: float,
                            log: Callable[[str], None]) -> TimedRPCClient:
        """Connect, retrying while the service loads."""
        deadline = time.monotonic() + max(0.0, connect_timeout)
        announced = 0.0
        while True:
            try:
                return TimedRPCClient(host, port, authkey, timeout_seconds=timeout)
            except (OSError, EOFError) as error:
                if time.monotonic() >= deadline:
                    raise RuntimeError(f"no world-model service on {host}:{port} after {connect_timeout:.0f}s: "
                                       f"{type(error).__name__}: {error}") from error
                if time.monotonic() - announced > 60:
                    announced = time.monotonic()
                    log(f"[MINT] waiting for the world-model service on {host}:{port} ({type(error).__name__})")
                time.sleep(3.0)

    def reset(self, trusted_frames: Mapping[str, np.ndarray], state: np.ndarray,
              *, seed: Optional[int] = None) -> None:
        self.client.reset({camera: np.ascontiguousarray(frame) for camera, frame in trusted_frames.items()},
                          state, seed=seed)

    def step(self, *, visible_frames: Mapping[str, np.ndarray], unavailable: Sequence[str],
             state: np.ndarray, chunk: np.ndarray, instruction: str) -> WorldPrediction:
        # Only the actions that the kernel executes before the next query.
        reply = self.client.step(
            visible_frames={camera: np.ascontiguousarray(frame) for camera, frame in visible_frames.items()},
            unavailable=tuple(unavailable),
            state=state,
            chunk=chunk[:self.replan_steps],
            instruction=str(instruction),
        )
        return WorldPrediction(
            frames={camera: np.asarray(frame) for camera, frame in reply["frames"].items()},
            innovation={camera: float(value) for camera, value in reply["innovation"].items()},
            metadata=dict(reply["metadata"]),
            validation_frames={camera: np.asarray(frame)
                               for camera, frame in reply.get("validation_frames", {}).items()},
        )

    def close(self) -> None:
        try:
            self.client.close()
        except Exception:  # noqa: BLE001 - best-effort goodbye
            pass
