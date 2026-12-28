"""Optional pretrained frontends; no downloads occur on package import or model creation."""

import re

import torch
from torch import Tensor, nn

from .runtime import module_execution


class FrozenEncoders(nn.Module):
    """T5 encoder + DINO-B/14. Inputs are tokenized text and preprocessed 224px images.

    Keeping this module separate lets the trainer consume cached frozen features
    without carrying pretrained weights in every policy checkpoint.
    """

    def __init__(self, text: nn.Module, vision: nn.Module):
        super().__init__()
        self.text = text.requires_grad_(False)
        self.vision = vision.requires_grad_(False)
        self.eval()

    @classmethod
    def from_pretrained(
        cls, *, t5_revision: str, dino_revision: str, local_files_only: bool = False
    ) -> "FrozenEncoders":
        if any(not re.fullmatch(r"[0-9a-f]{40}", rev) for rev in (t5_revision, dino_revision)):
            raise ValueError("encoder revisions must be immutable 40-character commit SHAs")
        from transformers import Dinov2Model, T5EncoderModel

        return cls(
            T5EncoderModel.from_pretrained(
                "google-t5/t5-base", revision=t5_revision, local_files_only=local_files_only
            ),
            Dinov2Model.from_pretrained(
                "facebook/dinov2-base", revision=dino_revision, local_files_only=local_files_only
            ),
        )

    def train(self, mode: bool = True):
        # Also stays in eval when a containing module receives .train().
        super().train(False)
        return self

    @torch.no_grad()
    def encode_text(self, input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        with module_execution:
            return self.text(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

    @torch.no_grad()
    def encode_images(self, pixel_values: Tensor, *, minibatch: int = 16) -> Tensor:
        if pixel_values.ndim != 4 or pixel_values.shape[1:] != (3, 224, 224) or minibatch < 1:
            raise ValueError("expected [images, 3, 224, 224] and a positive encoder minibatch")
        if pixel_values.shape[0] == 0:
            return pixel_values.new_empty(0, self.vision.config.hidden_size, 16, 16)
        features = []
        for images in pixel_values.split(minibatch):
            with module_execution:
                tokens = self.vision(pixel_values=images).last_hidden_state
            if tokens.shape[1] != 257:
                raise ValueError("expected DINO-B/14 CLS + 16x16 spatial tokens, without registers")
            features.append(tokens[:, 1:].transpose(1, 2).reshape(images.shape[0], -1, 16, 16))
        return torch.cat(features)

    def provenance(self) -> dict:
        return {
            name: {
                "model": model.config.name_or_path,
                "revision": getattr(model.config, "_commit_hash", None),
            }
            for name, model in (("text", self.text), ("vision", self.vision))
        }
