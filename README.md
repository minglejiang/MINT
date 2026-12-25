# MINT

MINT keeps a robot policy acting when cameras drop out partway through a task
([paper](https://arxiv.org/abs/2609.35003)):

- **In training**, the policy learns with camera views missing.
- **At run time**, a router fills in the views reported missing, by optical flow or a world model, as long as the
  predictions are reliable.

## Install

With Python 3.10 or newer:

```bash
git clone --branch v1.1.0 https://github.com/minglejiang/MAIL-Bench.git
pip install -e ./MAIL-Bench
git clone https://github.com/minglejiang/MINT.git && cd MINT
pip install -e ".[test]" && pytest
```

## Train with missing views

```python
from mint.curriculum import ScopeCompleteSchedule, apply_availability, availability

schedule = ScopeCompleteSchedule(salt="<any fixed string>")   # the paper's rates
present = availability(task, episode_index, frame_index, episode_length, schedule)
images, flags = apply_availability(images, view_groups, present)
```

`view_groups` maps each image to `"third_person"` or `"wrist"`. A missing view comes back as a zero image with flag
`False`; mask its tokens in the policy's attention.

## Connect a world model

It runs in an environment of its own, with NumPy 1.26.1 or later, Pillow and MINT (`pip install --no-deps -e .`):

```python
from mint.world_model_service import WorldModelPrediction, serve

class Backend:
    control_horizon = 8   # how many control steps ahead it predicts

    def reset(self, frames, state, *, seed=None):
        ...

    def predict(self, seed_frames, state, chunk, instruction):
        return WorldModelPrediction(frames=..., metadata=...)

serve(Backend(), port=7611, authkey="<key>")
```

[`world_model_service.py`](src/mint/world_model_service.py) describes the inputs and outputs.

## Run on MAIL-Bench

```bash
# 1. Your policy, served as MAIL-Bench's README describes
python servers/my_policy.py --checkpoint <dir> --model-revision <revision> --port 7614
# 2. The world model
python my_world_model.py
# 3. MINT, in front of the policy
python -m mint.proxy --base-port 7614 --port 7610 --model-revision <MINT commit> \
  --route-config configs/route_config.json --execution-horizon 8 --world-port 7611 --world-authkey <key>
```

Then [evaluate](https://github.com/minglejiang/MAIL-Bench#evaluating-a-policy) it with `--policy-port 7610` and
`--model-revision "<revision>+mint@<MINT commit>"`.

- `--no-world-model` runs MINT without a world model.
- `--route-log <file>` records every decision.
- `configs/route_config.json` holds the paper's settings. For a robot without a mobile base, as in LIBERO, set
  `base_position` and `base_rotation` to `null`.

## License and citation

MIT. If you use MINT, please cite
[Learning to Act under Visual Interruptions with Vision-Language-Action Models](https://arxiv.org/abs/2609.35003)
([`CITATION.cff`](CITATION.cff)).
