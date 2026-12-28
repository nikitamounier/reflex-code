"""Time a forward/backward pass, KV prefill and a cached five-step solve."""

import argparse
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

from reflex import Config, Reflex
from reflex.attention import AttentionPlan, TokenMeta
from reflex.flow import corrupt, flow_loss, sample_actions
from reflex.optim import Experiment
from reflex.synthetic import synthetic_batch


def measure(fn, n, device):
    def sync():
        if device == "cuda":
            torch.cuda.synchronize()

    for _ in range(3):
        fn()
    samples = []
    for _ in range(n):
        sync()
        start = time.perf_counter()
        fn()
        sync()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--experiment", type=Path)
    parser.add_argument("--backend", choices=["sdpa", "flex"], default="sdpa")
    args = parser.parse_args()
    torch.manual_seed(0)
    torch.set_num_threads(1)
    cfg = (
        Experiment.load(args.experiment).config
        if args.experiment
        else Config.load("configs/smoke.yaml")
    )
    spec = replace(cfg.model, attention=replace(cfg.model.attention, backend=args.backend))
    model = Reflex(spec).to(args.device)
    batch = synthetic_batch(spec).to(args.device)
    sample = corrupt(batch, cfg.flow)

    def train():
        model.zero_grad(set_to_none=True)
        loss = flow_loss(model(batch.history, sample.queries), sample).mean()
        loss.backward()

    def report(name, fn):
        elapsed = measure(fn, args.iterations, args.device)
        print(f"{name:24} {elapsed:8.3f} ms")
        return elapsed

    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
        elapsed = report("forward + backward", train)
        print(f"{'synthetic examples/s':24} {1000 / elapsed:8.2f}")
        model.eval()
        with torch.inference_mode():

            def prefill():
                return model.prefill(batch.history)

            _, history = model.inputs.history(batch.history)
            _, query = model.inputs.queries(sample.queries)
            meta = TokenMeta.cat(history, query)
            plan = AttentionPlan(meta, meta, spec.history_seconds, spec.attention)

            def heads(n):
                return torch.randn(1, n, meta.valid.shape[1], spec.head_dim, device=args.device)

            q, k, v = heads(spec.query_heads), heads(spec.kv_heads), heads(spec.kv_heads)
            report("attention " + args.backend, lambda: plan(q, k, v))
            report("prefill", prefill)
            cache = prefill()
            q = sample.queries
            keep = ~sample.loss_mask & q.valid
            report("cached solve", lambda: sample_actions(model, cache, q, keep))


if __name__ == "__main__":
    main()
