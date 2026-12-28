"""Frozen Ora assets used by the sensor and action experiments."""

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

ORA = Path(os.environ.get("ORA_PATH", "checkpoints/ora-bf16"))
ID = "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
CAMERAS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
BASE = 248077
SIZE = 4096
DONE = BASE + SIZE
THINK = 248068
IMEND = 248046


def load(path):
    return json.loads(Path(path).read_text())


@lru_cache
def norm_stats():
    from ora.data.norm_stats import NormStatsRegistry

    return NormStatsRegistry.from_json(str(ORA / "norm_stats.json")).get(ID)


@lru_cache
def tokenizer():
    from ora.models.tokenizers.fsq_action import FSQActionTokenizer, FSQActionTokenizerCfg

    a = load(ORA / "action_config.json")
    assert (
        a["token_layout"]["action_token_offset"] == BASE
        and a["token_layout"]["action_token_count"] == SIZE
    )
    cfg = a["action_tokenizer"]
    cfg.pop("class_path")
    for k in ("checkpoint_path", "statistics_path"):
        cfg[k] = str(ORA / cfg[k])
    tok = FSQActionTokenizer(FSQActionTokenizerCfg(**cfg))
    tok.prepare()
    tok.validate_norm_stats(norm_stats().action, "quantile_regularize")
    return tok


def normalize(actions):
    from ora.models.base_adapter import FMVLAAdapter

    return FMVLAAdapter._normalize(
        np.asarray(actions, dtype=np.float32), "quantile_regularize", norm_stats().action
    )


def denorm(actions):
    from ora.models.base_adapter import FMVLAAdapter

    return FMVLAAdapter._denormalize(
        np.asarray(actions, dtype=np.float32), "quantile_regularize", norm_stats().action
    )


@lru_cache
def obs_adapter():
    from ora.models.qwen3_5_action.adapter import Qwen3_5ActionModelAdapter, Qwen3_5ActionModelCfg

    cls = Qwen3_5ActionModelCfg
    raw = cls.resolve_checkpoint_artifacts(ORA, load(ORA / "ora_config.json"))
    raw["pretrained"] = None
    cfg = cls.model_validate(raw)
    adapter = Qwen3_5ActionModelAdapter(cfg)
    tok = adapter.processor.tokenizer
    assert len(tok) == BASE + SIZE + 2
    for sym, n in [
        ("<think>", THINK),
        ("<|im_end|>", IMEND),
        ("<|robot_task_done|>", DONE),
        ("<|action_0|>", BASE),
    ]:
        assert tok.encode(sym, add_special_tokens=False) == [n], sym
    return adapter


@lru_cache
def obs_encoder():
    from ora.inference.streaming.trt_backend import Qwen35AdapterObservationEncoder

    return Qwen35AdapterObservationEncoder(
        obs_adapter(), norm_stats(), camera_keys=CAMERAS, embodiment_id=ID, device="cpu"
    )


def observation(images, state, idx=0):
    from ora.inference.streaming.backend import StreamingObservation

    return StreamingObservation(
        observation_seq=idx,
        capture_time_ns=int(1e9 * idx / 6),
        deadline_budget_ms=2000.0,
        images=tuple(images),
        state=np.asarray(state, dtype=np.float32),
    )


def prepare(images, state, prompt=""):
    return obs_encoder().prepare(observation(images, state), prompt=prompt)


def gpu_codec():
    import copy

    return copy.deepcopy(tokenizer().codec).cuda().eval().requires_grad_(False)
