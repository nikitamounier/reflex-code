# Reflex

Scaling reactivity with full-duplex action models

[Thread](https://x.com/nikitamounier/status/2131075398515503151) · [Video](https://youtu.be/Yq47Wtz2T38) · [Model](reflex/model.py) · [Scaling](scaling/) · [Experiments](experiments/)

## Quickstart

```sh
uv sync --locked --all-extras
source .venv/bin/activate

python train.py --config configs/smoke.yaml --synthetic --output runs/smoke
python -m pytest -q
```

## Inference

[Reflex-278M · step 114,000](experiments/manifest.yaml) · [Scaling checkpoints](scaling/results/isoflop.csv)

```sh
python sample.py --checkpoint checkpoints/reflex --episode episode.npz --device cuda
```

Supply a training checkpoint or a directory written by `Reflex.save_pretrained`. Weights and recordings are external.

| Episode field | Shape | Units |
| --- | --- | --- |
| `instruction` | scalar | Unicode |
| `time` | T | seconds |
| `images` | T × 2 × H × W × 3 | uint8 RGB |
| `states` | T × 2 × 15 | xyz in metres, first two rotation rows, gripper angle in radians, five joint angles or zeros |
| `valid` | T × 2 | optional booleans |

Left hand first. [LivePolicy](reflex/policy.py) returns 20 targets at 20 Hz using five Euler steps.

```python
from reflex.policy import LivePolicy
from rollout import rollout
from sample import read_history

policy = LivePolicy.from_pretrained("checkpoints/reflex", device="cuda")
prompt, history = read_history("episode.npz")
policy.reset(prompt)
for packet in history:
    policy.observe(packet)
plan = policy.predict(history[-1].time)
```

For simulation, pass your action-conditioned [WorldModel](rollout.py) to `rollout(policy, world, history, prompt, steps=10)`.

## Training

[HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) · [Data](configs/streaming.yaml) · [Pretraining](configs/pretrain.yaml)

```sh
python prepare.py --output data --streaming --full-corpus
python -m scaling.pretrain

train_reflex() {
    torchrun --standalone --nproc-per-node=gpu train.py --device cuda \
        --data data/manifest.json --data-config configs/streaming.yaml "$@"
}

train_reflex --experiment runs/start.yaml --global-batch 1024 --stop-after 7788 --output runs/start
train_reflex --experiment configs/pretrain.yaml --global-batch 128 --stop-after 114000 \
    --resume runs/start/latest.pt --resume-change-batch --resume-change-lr --output runs/pretrain
```

## Results

```sh
python -m scaling.fit
python -m scaling.plot
python -m experiments.report
python -m experiments.plot
```

[Training](scaling/results/pretraining.csv) · [Validation](scaling/results/validation.csv) · [IsoFLOPs](scaling/results/isoflop.csv) · [Transfer](scaling/results/transfer.csv) · [Measurements](experiments/results/)

```sh
python -m scaling.sweep
python -m scaling.transfer
python -m benchmarks.latency
python -m benchmarks.run
```
