# Experiments

`python -m experiments.report` reads [saved measurements](results/) on CPU. [Manifest](manifest.yaml) · [Plots](plot.py)

| Figures | Modules |
| --- | --- |
| 04 | [Serial decoding](../benchmarks/latency.py) |
| 07–09 | [Policy](../reflex/policy.py) · [Scaling](../scaling/) · [Rollout](../rollout.py) |
| 10–12 | [Ora stream](common/ora.py) · [FSQ](common/codec.py) |
| 13–14 | [PCA](actions/reflex/pca.py) · [DCT](actions/reflex/dct.py) · [Noise swaps](actions/reflex/noise.py) |
| 15–16 | [Token edits](actions/ora/tokens.py) · [Specialization](actions/ora/specialization.py) · [Vocabulary](actions/ora/vocabulary.py) · [Digits](actions/ora/digits.py) · [Temporal basis](actions/ora/temporal.py) |
| 17 | [Reconstruction](actions/ora/reconstruction.py) · [Velocity](actions/ora/velocity.py) · [Reversals](actions/ora/reversals.py) |
| 18–21 | [Heads](actions/ora/heads.py) · [Clock](actions/ora/clock.py) · [GELU](actions/ora/gelu.py) · [Prefix](actions/ora/prefix.py) |
| 22 | [Readout](memory/ora/readout.py) · [Random tokens](memory/ora/random_tokens.py) |
| 23–26 | [Displacement](memory/ora/displacement.py) · [Writes](memory/ora/writes.py) · [Corner](memory/ora/corner.py) · [Motion](memory/ora/motion.py) · [Reflection](memory/ora/reflection.py) · [Erasure](memory/ora/erasure.py) |
| 27–28 | [History](memory/reflex/history.py) · [Value swaps](memory/reflex/patching.py) |
| 29 | [Branches](memory/ora/branches.py) · [Mediation](memory/ora/mediation.py) · [Endpoints](memory/ora/endpoints.py) |

## Reflex

```sh
python -m experiments.actions.reflex.run --checkpoint checkpoints/reflex \
    --study trajectories --panel data/episodes > trajectories.csv
python -m experiments.actions.reflex.run --checkpoint checkpoints/reflex \
    --study noise --panel data/episodes > noise.csv
```

Name [episode files](../README.md#inference) by [history index](results/histories.csv), e.g. `0000.npz`.

## Ora

Use CUDA and the upstream [Ora](https://github.com/amazon-far/Ora/tree/a5a61e684e6cfc5e9ae503f6fc1ee1f8a7e2f3da) environment with [Ora-BF16](https://huggingface.co/Amazon-FAR/Ora-BF16/tree/88b958391af7f29bcbbd166727d104d45391b713). [ABC](https://github.com/Tonghe-Zhang/abc-rigor/tree/254140d84269579b9fda112be17b36b846449931) is optional for [simulation](common/datasets.py).

```sh
export ORA_PATH=checkpoints/ora-bf16
python -m experiments.actions.ora.run
python -m experiments.actions.ora.run --panel actions.npz --output substitutions.npz
python -m experiments.memory.ora.run --train train.npz --test test.npz
```

| NPZ panel | Fields |
| --- | --- |
| Actions | `ids[N,5]`, `logits[N,5,4096]` before truncation |
| Memory | `features[N,32768]` from heads 8.19 and 10.27, `state[N,32,128,128]` from layer 0, `tail[3]` observation suffix, `ids[N,5]` |

Use local action IDs 0–4095. Capture state after eviction. Keep train and test episodes disjoint.
