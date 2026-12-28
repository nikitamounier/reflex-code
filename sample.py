"""Sample a bimanual trajectory from a timestamped NPZ recording."""

import argparse

import numpy as np

from reflex.policy import LivePolicy, Observation


def read_history(path):
    with np.load(path, allow_pickle=False) as data:
        instruction = str(data["instruction"].item())
        times, states, images = data["time"], data["states"], data["images"]
        valid = data["valid"] if "valid" in data else np.ones((len(times), 2), dtype=bool)
        if images.shape[:2] != (len(times), 2) or not len(times):
            raise ValueError("expected a nonempty pair of wrist views per observation")
        history = [
            Observation(float(t), x, v, tuple(enumerate(rgb)))
            for t, x, v, rgb in zip(times, states, valid, images, strict=True)
        ]
    return instruction, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--episode", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default="actions.npz")
    args = parser.parse_args()
    prompt, history = read_history(args.episode)
    policy = LivePolicy.from_pretrained(args.checkpoint, device=args.device, seed=args.seed)
    policy.reset(prompt)
    for packet in history:
        policy.observe(packet)
    actions = policy.predict(history[-1].time)
    np.savez(args.output, time=actions.time, actions=actions.values)


if __name__ == "__main__":
    main()
