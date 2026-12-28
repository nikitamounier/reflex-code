"""Physical units at the execution boundary; left hand first, as in canonical episodes."""

from dataclasses import dataclass

import numpy as np
import torch

from .batch import Events, History, Queries
from .data.geometry import Normalizer, absolute_actions, relative_actions
from .flow import sample_actions


@dataclass(frozen=True)
class Observation:
    time: float  # completed packet availability, used by the live inference clock
    states: np.ndarray  # [2,15], recording-frame xyz, rotation rows, angle(rad), joints
    valid: np.ndarray  # [2]
    images: tuple[tuple[int, np.ndarray], ...]  # hand ID, uint8 RGB
    state_time: float | None = None  # measurement clock; None means synchronous with time
    image_times: tuple[float, ...] | None = None

    def __post_init__(self):
        if (
            not np.isfinite(self.time)
            or self.time < 0
            or self.states.shape != (2, 15)
            or self.valid.shape != (2,)
            or self.valid.dtype != np.bool_
            or not self.valid.any()
            or not np.isfinite(self.states[self.valid]).all()
        ):
            raise ValueError("observation needs finite physical states and a valid episode clock")
        hands = [hand for hand, _ in self.images]
        if len(set(hands)) != len(hands) or any(hand not in (0, 1) for hand in hands):
            raise ValueError("observation needs distinct canonical wrist camera IDs")
        if any(
            image.ndim != 3 or image.shape[-1] != 3 or image.dtype != np.uint8
            for _, image in self.images
        ):
            raise ValueError("wrist images must be uint8 RGB")
        times = (self.state_time,) if self.state_time is not None else ()
        if self.image_times is not None:
            if len(self.image_times) != len(self.images):
                raise ValueError("image measurement clocks must match the selected images")
            times += self.image_times
        if any(not np.isfinite(t) or t < 0 or t > self.time + 1e-9 for t in times):
            raise ValueError("measurements must be finite and available before publication")


@dataclass(frozen=True)
class ActionChunk:
    time: np.ndarray  # [H], absolute episode seconds
    values: np.ndarray  # [H,2,10], absolute recording-frame pose and angle(rad)

    def __post_init__(self):
        if (
            self.time.ndim != 1
            or len(self.time) < 1
            or self.values.shape != (len(self.time), 2, 10)
            or not np.isfinite(self.time).all()
            or not np.isfinite(self.values).all()
            or not (np.diff(self.time) > 0).all()
        ):
            raise ValueError("action chunks need finite, strictly ordered physical targets")


class LivePolicy:
    """Incremental causal KV with 15 Hz observations and 20 Hz action chunks.

    Only available sensor observations enter history. Measurement and publication
    clocks remain distinct. Committed targets are expressed in the newest wrist frame.
    """

    @classmethod
    def from_pretrained(cls, source, *, device="cpu", seed=0, normalizer=None):
        from .data.features import BatchEncoder
        from .model import Reflex

        model = Reflex.from_pretrained(source, device=device)
        if normalizer is None:
            if model.normalizer_stats is None:
                raise ValueError("provide the training Normalizer for this checkpoint")
            normalizer = Normalizer(**model.normalizer_stats)
        encoder = BatchEncoder.from_pretrained(
            model.cfg,
            device=device,
            t5_revision="a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
            dino_revision="f9e44c814b77203eaa57a6bdbbd535f21ede1415",
        )
        return cls(model, encoder, normalizer, seed=seed)

    def __init__(self, model, encoder, normalizer: Normalizer, *, steps=5, seed=0, action_hz=20):
        self.model, self.encoder, self.normalizer = model, encoder, normalizer
        self.device = next(model.parameters()).device
        self.steps, self.action_hz = steps, action_hz
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.cache = None
        self.latest = None
        self.text = None
        self.packet = 0

    def reset(self, instruction: str) -> None:
        self.cache = self.latest = None
        self.instruction = instruction
        self.text = self.encoder.text_features(instruction).to(self.device)[None]
        self.packet = 0

    def cache_summary(self) -> dict:
        """Small auditable clock/token summary, without copying GPU KV tensors."""
        if self.cache is None:
            return {"packets": 0, "valid_tokens": 0, "latest_time": None}
        meta = self.cache.meta
        dynamic = meta.valid & (meta.group != -2)
        return {
            "packets": self.packet,
            "valid_tokens": int(meta.valid.sum()),
            "latest_time": float(self.cache.latest[0]),
            "latest_packet": int(self.cache.latest_packet[0]),
            "retained_from": float(self.cache.retained_from[0]),
            "event_time_min": float(meta.time[dynamic].min()),
            "event_time_max": float(meta.time[dynamic].max()),
        }

    @torch.inference_mode()
    def observe(self, observation: Observation) -> None:
        if self.text is None or (self.latest is not None and observation.time <= self.latest.time):
            raise ValueError("reset first; observation times must strictly increase")
        images = [image for _, image in observation.images]
        if images:
            pixels = self.encoder.image_processor(images=images, return_tensors="pt")[
                "pixel_values"
            ].to(self.device)
            features = self.encoder.encoders.encode_images(pixels, minibatch=2)[None]
        else:
            cfg = self.model.cfg
            features = torch.empty(
                1, 0, cfg.image_dim, cfg.patch_grid, cfg.patch_grid, device=self.device
            )

        def events(valid, measured):
            valid = torch.as_tensor(valid, dtype=torch.bool, device=self.device)[None]
            time = torch.as_tensor(measured, dtype=torch.float32, device=self.device)
            time = torch.broadcast_to(time, valid.shape)
            available = torch.full(valid.shape, observation.time, device=self.device)
            return Events(
                time, available, torch.full_like(valid, self.packet, dtype=torch.long), valid
            )

        history = History(
            self.text,
            torch.ones(self.text.shape[:2], dtype=torch.bool, device=self.device),
            torch.zeros(1, dtype=torch.long, device=self.device),
            features,
            torch.tensor(
                [[h for h, _ in observation.images]], device=self.device, dtype=torch.long
            ),
            events(
                [True] * len(images),
                observation.image_times
                if observation.image_times is not None
                else observation.time,
            ),
            torch.from_numpy(self.normalizer.encode(observation.states))[None].to(self.device),
            torch.tensor([[0, 1]], device=self.device),
            events(
                observation.valid,
                observation.state_time if observation.state_time is not None else observation.time,
            ),
        )
        if self.cache is None:
            self.cache = self.model.prefill(history)
        else:
            self.cache = self.model.prune(self.cache, observation.time)
            self.cache = self.model.append(self.cache, history)
        self.latest = observation
        self.packet += 1

    @torch.inference_mode()
    def predict(self, cutoff: float, committed: ActionChunk | None = None) -> ActionChunk:
        if self.latest is None or self.cache is None or cutoff < self.latest.time - 1e-7:
            raise ValueError("a solve needs an available observation")
        horizon = self.model.cfg.horizon
        times = cutoff + np.arange(1, horizon + 1) / self.action_hz
        valid = torch.as_tensor(self.latest.valid, device=self.device).expand(1, 1, horizon, 2)
        template = Queries(
            torch.zeros(1, 1, horizon, 2, 10, device=self.device),
            torch.zeros_like(valid, dtype=torch.float32),
            torch.tensor(times, dtype=torch.float32, device=self.device)[
                None, None, :, None
            ].expand_as(valid),
            torch.tensor([[cutoff]], device=self.device),
            valid,
        )
        mask = torch.zeros_like(valid)
        if committed is not None:
            n = len(committed.time)
            if n >= horizon or not np.allclose(committed.time, times[:n], atol=1e-6, rtol=0):
                raise ValueError("commitment must match the next target times and leave a suffix")
            active = self.latest.valid
            anchor = self.latest.states[:, :10].copy()
            anchor[~active] = [0, 0, 0, 1, 0, 0, 0, 1, 0, 0]
            target = np.where(active[None, :, None], committed.values, anchor)
            fixed = self.normalizer.encode(relative_actions(anchor[None], target))
            template.actions[0, 0, :n] = torch.as_tensor(fixed, device=self.device)
            mask[:, :, :n] = valid[:, :, :n]
        values = (
            sample_actions(
                self.model,
                self.cache,
                template,
                mask,
                steps=self.steps,
                generator=self.generator,
            )[0, 0]
            .cpu()
            .numpy()
        )
        # An absent hand has no valid 6D rotation. Supply its anchor identity only
        # for conversion, then preserve its uncommanded measured state.
        relative = self.normalizer.decode(values)
        identity = np.array([0, 0, 0, 1, 0, 0, 0, 1, 0, 0], dtype=np.float32)
        active = self.latest.valid
        anchor = np.where(active[:, None], self.latest.states[:, :10], identity)
        relative = np.where(active[None, :, None], relative, identity)
        absolute = absolute_actions(anchor[None], relative)
        absolute[:, ~active] = anchor[~active]
        if not np.isfinite(absolute).all():
            raise FloatingPointError("nonfinite sampled actions")
        if committed is not None:
            absolute[:n] = committed.values
        return ActionChunk(times, absolute)
