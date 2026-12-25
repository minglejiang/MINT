"""MINT from end to end: a base policy server, a world-model service and MINT's proxy, asked by MAIL-Bench's client."""
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

from mail_bench.kernel.interfaces import CanonicalObservation, EpisodeContext
from mail_bench.kernel.semantic_states import platform_cameras, roles_for
from mail_bench.policy_api import GenericSocketPolicyAdapter
from mail_bench.policy_api.template import ServedPolicy
from mail_bench.policy_api.template import serve as serve_policy
from mint.world_model_service import WorldModelPrediction, serve

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "route_config.json"
CAMERAS = platform_cameras("robocasa365")
THIRD = roles_for("robocasa365")["third_person"]
DECLARATION = {"model_id": "base", "policy_visible_cameras": list(CAMERAS), "predicted_action_chunk": 16,
               "native_execution_horizon": 8, "action_dimension": 12, "training_regime": "none"}


def view(step):
    """A frame that shows its step."""
    return np.full((16, 16, 3), step, dtype=np.uint8)


class Base(ServedPolicy):
    def load(self):
        self.received = {}

    def reset(self, seed):
        self.received.clear()

    def act(self, observation):
        frame = observation.cameras[THIRD[0]]
        self.received[observation.step] = None if frame is None else int(frame[0, 0, 0])
        return np.zeros((16, 12), dtype=np.float32)


class Backend:
    """Predicts views that are eight steps newer; ``failing`` makes it raise."""

    control_horizon = 8
    failing = False

    def reset(self, frames, state, *, seed=None):
        self.seed = seed

    def predict(self, seed_frames, state, chunk, instruction):
        if self.failing:
            raise ValueError("bad latent")
        return WorldModelPrediction(
            frames={camera: frame + 8 for camera, frame in seed_frames.items()},
            metadata={"state_ood_fraction": 0.0, "translation_horizon_m": 0.0, "rotation_horizon_rad": 0.0})


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def servers():
    """The base and the backend, each served by a thread, with their ports."""
    base, backend, ports = Base(), Backend(), (free_port(), free_port())
    for target, args, kwargs in (
            (serve_policy, (base, DECLARATION),
             {"port": ports[0], "model_revision": "r1", "inventory_sha256": "a" * 64}),
            (serve, (backend,), {"port": ports[1], "authkey": "key"})):
        threading.Thread(target=target, args=args, kwargs=kwargs, daemon=True).start()
    return base, backend, ports


def command(ports, port, *extra, authkey="key"):
    return [sys.executable, "-m", "mint.proxy", "--base-port", str(ports[0]), "--port", str(port), "--model-revision",
            "c0", "--route-config", str(CONFIG), "--world-port", str(ports[1]), "--world-authkey", authkey, *extra]


@pytest.fixture
def mint(servers, tmp_path):
    """MINT's proxy as a process, and the kernel's client of it."""
    base, backend, ports = servers
    backend.failing, port = False, free_port()
    process = subprocess.Popen(command(ports, port, "--route-log", str(tmp_path / "log.jsonl")))
    client = GenericSocketPolicyAdapter(host="127.0.0.1", port=port, timeout_seconds=30)
    try:
        while True:                 # until the servers have loaded
            try:
                client.connect()
                break
            except (OSError, RuntimeError):
                assert process.poll() is None
                time.sleep(0.1)
        client.announce_episode(EpisodeContext(task="OpenDrawer", episode_index=0, official_horizon=500))
        client.reset(2 ** 63 + 1)
        yield client, process
    finally:
        client.close()
        process.terminate()
        process.wait()


def ask(client, steps, lost=()):
    for step in steps:
        available = {camera: camera not in lost for camera in CAMERAS}
        client.act(CanonicalObservation(
            step=step, cameras={camera: view(step) if available[camera] else None for camera in CAMERAS},
            availability=available, robot_state=np.eye(16)[6] + np.eye(16)[13], language="open the drawer"))


def test_every_loss_is_predicted_from_its_own_last_real_views(mint, servers, tmp_path):
    (client, process), (base, backend, _) = mint, servers
    ask(client, (0, 8))
    ask(client, (16, 24, 32), lost=THIRD)
    ask(client, (40, 48))
    ask(client, (56, 64, 72), lost=THIRD)
    assert base.received == {0: 0, 8: 8, 16: None, 24: 16, 32: 24, 40: 40, 48: 48, 56: None, 64: 56, 72: 64}
    assert backend.seed == 2 ** 63 + 1
    # A failed prediction leaves one query without a view; the next one goes on from the last prediction.
    backend.failing = True
    ask(client, (80,), lost=THIRD)
    backend.failing = False
    ask(client, (88, 96), lost=THIRD)
    assert [base.received[step] for step in (80, 88, 96)] == [72, None, 80]
    fingerprint = client.server_identity["runtime_fingerprint"]
    assert len(fingerprint["mint_source_sha256"]) == 64 and fingerprint["mint_world_model"]["control_horizon"] == 8
    assert fingerprint["mint_source_sha256"] != fingerprint["server_source_sha256"]      # not proxy.py alone
    process.terminate()
    process.wait()
    rows = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert rows[-1]["episode_summary"]["world_errors"] == 1
    assert [row["world"] for row in rows if "error" in row.get("world", {})] == [
        {"error": "RuntimeError: world-model service error: ValueError: bad latent"}]


def test_a_world_model_that_never_works_fails_the_act(mint, servers):
    client, backend = mint[0], servers[1]
    backend.failing = True
    ask(client, (0,))
    with pytest.raises(RuntimeError, match="the world model failed at step 8: .*ValueError: bad latent"):
        ask(client, (8,), lost=THIRD)


@pytest.mark.parametrize("extra, authkey, said", [
    (("--execution-horizon", "4"), "key", "give --execution-horizon its control_horizon"),
    ((), "another", "has another authkey"),
    (("--port", "taken"), "key", "cannot listen on"),
    (("--route-config", "misspelt"), "key", r"unknown keys \['lightweight.min_steps', 'motions'\]"),
])
def test_what_mint_cannot_start_with_is_refused_in_one_line(servers, tmp_path, extra, authkey, said):
    ports = servers[2]
    payload = {**json.loads(CONFIG.read_text()), "motions": {}, "lightweight": {"min_steps": 8}}
    (tmp_path / "misspelt.json").write_text(json.dumps(payload))
    values = {"taken": str(ports[0]), "misspelt": str(tmp_path / "misspelt.json")}
    done = subprocess.run(command(ports, free_port(), *(values.get(word, word) for word in extra), authkey=authkey),
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 1
    [line] = done.stderr.splitlines()
    assert line.startswith("mint.proxy: ") and re.search(said, line)
