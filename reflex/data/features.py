"""Common frozen feature extraction and PolicyBatch collation, independent of the source."""

import json
from collections import OrderedDict
from dataclasses import dataclass, fields, replace
from threading import Lock

import torch

from ..batch import Events, History, PolicyBatch, Supervision
from ..config import ModelConfig
from ..encoders import FrozenEncoders
from .identity import WindowKey
from .windows import Window


@dataclass(frozen=True)
class PreparedBatch:
    """Preprocessed CPU images and supervision, without any frozen model weights."""

    instructions: list[str]
    context: dict[str, torch.Tensor | Events]
    pixels: list[torch.Tensor]
    supervision: Supervision
    keys: tuple[WindowKey | None, ...] = ()
    occurrences: tuple[int, ...] = ()

    def pin_memory(self):
        return replace(
            self,
            context={name: value.pin_memory() for name, value in self.context.items()},
            pixels=[p.pin_memory() for p in self.pixels],
            supervision=self.supervision.pin_memory(),
        )

    def concatenate(self, other: "PreparedBatch") -> "PreparedBatch":
        """Join a block-boundary remainder without copying decoded image buffers."""

        def join(a, b):
            if isinstance(a, Events):
                return Events(
                    **{f.name: join(getattr(a, f.name), getattr(b, f.name)) for f in fields(Events)}
                )
            return torch.cat((a, b)) if a.ndim == 1 else pad([*a.unbind(), *b.unbind()])

        return PreparedBatch(
            self.instructions + other.instructions,
            {k: join(v, other.context[k]) for k, v in self.context.items()},
            self.pixels + other.pixels,
            Supervision(
                **{
                    f.name: pad(
                        [
                            *getattr(self.supervision, f.name).unbind(),
                            *getattr(other.supervision, f.name).unbind(),
                        ]
                    )
                    for f in fields(Supervision)
                }
            ),
            self.keys + other.keys,
            self.occurrences + other.occurrences,
        )


def pad(tensors: list[torch.Tensor]) -> torch.Tensor:
    longest = max(len(t) for t in tensors)
    out = tensors[0].new_zeros((len(tensors), longest, *tensors[0].shape[1:]))
    for row, tensor in enumerate(tensors):
        out[row, : len(tensor)] = tensor
    return out


@dataclass(frozen=True)
class ImageCollator:
    """Spawn-safe CPU collation: decoding and the exact image processor run in workers."""

    image_processor: object
    minibatch: int

    def __call__(self, windows: list[Window]) -> PreparedBatch:
        if not windows:
            raise ValueError("cannot collate an empty policy batch")
        pixels = []
        for window in windows:
            if len(window.images) != len(window.image_hand):
                raise ValueError("metadata-only samples cannot be sent to the image collator")
            chunks = (
                window.images.batches(self.minibatch)
                if hasattr(window.images, "batches")
                else (
                    window.images[start : start + self.minibatch]
                    for start in range(0, len(window.images), self.minibatch)
                )
            )
            processed, offset = None, 0
            for images in chunks:
                chunk = self.image_processor(images=images, return_tensors="pt")["pixel_values"]
                if processed is None:
                    processed = chunk.new_empty((len(window.images), *chunk.shape[1:]))
                processed[offset : offset + len(chunk)].copy_(chunk)
                offset += len(chunk)
            if offset != len(window.images):
                raise ValueError("image processor changed the number of selected frames")
            pixels.append(processed if processed is not None else torch.empty(0, 3, 224, 224))

        def events(name):
            return Events(
                **{
                    f.name: pad([getattr(getattr(w, name), f.name) for w in windows])
                    for f in fields(Events)
                }
            )

        # Batch metadata before IPC: sending per-window tensors multiplies shared
        # storage handles with both worker count and microbatch size.
        return PreparedBatch(
            [w.instruction for w in windows],
            {
                "embodiment": torch.tensor([w.embodiment for w in windows]),
                "image_hand": pad([w.image_hand for w in windows]),
                "image_events": events("image_events"),
                "states": pad([w.states for w in windows]),
                "state_hand": pad([w.state_hand for w in windows]),
                "state_events": events("state_events"),
            },
            pixels,
            Supervision(
                *[
                    pad([getattr(w, name) for w in windows])
                    for name in ("targets", "target_time", "cutoff", "valid")
                ]
            ),
            tuple(w.key for w in windows),
        )


class BatchEncoder:
    def __init__(
        self,
        encoders: FrozenEncoders,
        tokenizer,
        image_processor,
        model: ModelConfig,
        *,
        device: str = "cpu",
        minibatch: int = 16,
        text_cache_size: int = 1024,
    ):
        if model.text_dim != 768 or model.image_dim != 768 or model.patch_grid != 16:
            raise ValueError("T5-base/DINOv2-base frontends require 768D features and a 16x16 grid")
        if minibatch < 1 or text_cache_size < 0:
            raise ValueError("invalid encoder minibatch/cache bound")
        self.encoders = encoders.to(device)
        self.tokenizer, self.image_processor, self.model = tokenizer, image_processor, model
        self.device, self.minibatch, self.text_cache_size = device, minibatch, text_cache_size
        self.text_cache = OrderedDict()
        self.text_lock = Lock()
        self.work_lock = Lock()
        self._work = {"image_frames": 0, "text_tokens": 0, "text_token_pairs": 0, "text_calls": 0}

    @property
    def work(self) -> dict[str, int]:
        """Submitted frozen forwards, including prefetch, replay and validation calls."""
        with self.work_lock:
            return dict(self._work)

    @classmethod
    def from_pretrained(
        cls,
        model: ModelConfig,
        *,
        t5_revision: str,
        dino_revision: str,
        device: str = "cpu",
        minibatch: int = 16,
    ):
        from transformers import AutoImageProcessor, AutoTokenizer

        encoders = FrozenEncoders.from_pretrained(
            t5_revision=t5_revision, dino_revision=dino_revision
        )
        tokenizer = AutoTokenizer.from_pretrained("google-t5/t5-base", revision=t5_revision)
        processor = AutoImageProcessor.from_pretrained(
            "facebook/dinov2-base", revision=dino_revision, backend="pil"
        )
        return cls(encoders, tokenizer, processor, model, device=device, minibatch=minibatch)

    @torch.no_grad()
    def text_features(self, instruction: str) -> torch.Tensor:
        # Validation can share the frozen frontend with the producer. Keep the small
        # text cache on CPU so its entries are independent of the CUDA stream used.
        with self.text_lock:
            return self._text_features(instruction)

    def _text_features(self, instruction: str) -> torch.Tensor:
        if instruction in self.text_cache:
            self.text_cache.move_to_end(instruction)
            return self.text_cache[instruction]
        tokens = self.tokenizer(instruction, return_tensors="pt", truncation=False)
        if tokens["input_ids"].shape[1] > self.model.max_text_tokens:
            raise ValueError("instruction exceeds the T5 token budget; no silent truncation")
        result = (
            self.encoders.encode_text(
                tokens["input_ids"].to(self.device), tokens["attention_mask"].to(self.device)
            )[0]
            .float()
            .cpu()
        )
        with self.work_lock:
            length = tokens["input_ids"].shape[1]
            self._work["text_tokens"] += length
            self._work["text_token_pairs"] += length**2
            self._work["text_calls"] += 1
        if self.text_cache_size:
            self.text_cache[instruction] = result
            if len(self.text_cache) > self.text_cache_size:
                self.text_cache.popitem(last=False)
        return result

    @torch.no_grad()
    def __call__(self, windows: list[Window]) -> PolicyBatch:
        return self.encode(ImageCollator(self.image_processor, self.minibatch)(windows))

    def feature_bytes(self, prepared: PreparedBatch) -> int:
        """Conservative persistent output allocation, before frozen encoding.

        Queue admission excludes transient encoder workspace and the consumer's
        active batch. Text uses fp32 and its configured maximum; images use the
        exact padded BF16 allocation used below.
        """
        rows = len(prepared.instructions)
        image_bytes = rows * max(map(len, prepared.pixels)) * 768 * 16 * 16 * 2
        text_bytes = rows * self.model.max_text_tokens * (self.model.text_dim * 4 + 1)
        metadata = [*prepared.context.values(), prepared.supervision]
        tensors = [
            t
            for value in metadata
            for t in (
                [value]
                if isinstance(value, torch.Tensor)
                else [getattr(value, f.name) for f in fields(value)]
            )
        ]
        return image_bytes + text_bytes + sum(t.numel() * t.element_size() for t in tensors)

    @torch.no_grad()
    def encode(self, prepared: PreparedBatch) -> PolicyBatch:
        """Retain frozen outputs on the encoder device, ready for the trainable projections."""
        text = [self.text_features(instruction) for instruction in prepared.instructions]
        image_features = torch.zeros(
            len(prepared.instructions),
            max(map(len, prepared.pixels)),
            768,
            16,
            16,
            device=self.device,
            dtype=torch.bfloat16,
        )
        for row, pixels in enumerate(prepared.pixels):
            for start in range(0, len(pixels), self.minibatch):
                chunk = pixels[start : start + self.minibatch].to(self.device, non_blocking=True)
                with torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")
                ):
                    features = self.encoders.encode_images(chunk, minibatch=self.minibatch)
                image_features[row, start : start + len(chunk)].copy_(features)
                with self.work_lock:
                    self._work["image_frames"] += len(chunk)

        # Prediction points and observation/text streams are padded and masked.
        history = History(
            text=pad(text),
            text_valid=pad([torch.ones(len(t), dtype=torch.bool) for t in text]),
            images=image_features,
            **prepared.context,
        )
        return PolicyBatch(
            history,
            *[getattr(prepared.supervision, f.name) for f in fields(Supervision)],
        )

    @property
    def provenance(self) -> dict:
        return {
            "encoders": self.encoders.provenance(),
            "image_preprocessing": json.loads(json.dumps(self.image_processor.to_dict())),
            "tokenizer": self.tokenizer.name_or_path,
            "max_text_tokens": self.model.max_text_tokens,
            "vision_storage": "bfloat16",
            "encoder_device_type": str(self.device).split(":")[0],
        }
