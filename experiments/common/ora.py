"""Instrumented, greedy BF16 replay of the released direct_action_v1 protocol.

The turn format and positions come from Ora's own streaming adapter. We use
the Transformers Qwen3.5 kernels so we can intervene on the recurrent state,
measure the logits before constraints, and verify chunking equivalence. Each
call consumes its input cache unless fork() was used. Never connects to a robot.
"""

import copy
import time
from dataclasses import dataclass, replace

import numpy as np
import torch
from torch.nn.functional import linear

from .codec import BASE, DONE, IMEND, ORA, SIZE, THINK, obs_adapter

IMG = 248056


def is_att(block):
    return hasattr(block, "keys")


def linear_ids(cache):
    return [i for i, b in enumerate(cache.layers) if not is_att(b)]


def replicate(x, k=1):
    return x.clone() if k == 1 else x.repeat_interleave(k, dim=0)


def branch(cache, k=1, readonly=False):
    """Full-attention cache appends by concatenation. GDN state updates in place."""
    if cache is None:
        return None
    nc = copy.copy(cache)
    nc.layers = [copy.copy(layer_id) for layer_id in cache.layers]
    for layer_id in nc.layers:
        if is_att(layer_id):
            if k > 1:
                layer_id.keys, layer_id.values = (
                    replicate(layer_id.keys, k),
                    replicate(layer_id.values, k),
                )
        else:
            layer_id.conv_states = {i: replicate(v, k) for i, v in layer_id.conv_states.items()}
            layer_id.recurrent_states = {
                i: replicate(v, k) for i, v in layer_id.recurrent_states.items()
            }
    return nc


@dataclass
class Stream:
    kv: object = None
    span: int = 0

    @property
    def length(self):
        return self.kv.get_seq_length() if self.kv is not None else 0

    def fork(self, k=1):
        return Stream(branch(self.kv, k), self.span)

    def evict(self, length, span):
        for b in self.kv.layers:
            if is_att(b):
                b.keys = b.keys[..., :length, :].contiguous()
                b.values = b.values[..., :length, :].contiguous()
        assert self.length == length and span <= self.span
        self.span = span
        return self


@dataclass
class Block:
    ids: torch.Tensor
    emb: torch.Tensor
    pos: torch.Tensor
    span: int

    def slice(self, i=0, j=None):
        # This slicing routine is for text-only boundaries, never inside an image.
        p = self.pos[:, :, i:j]
        off = int(p.min())
        return Block(self.ids[:, i:j], self.emb[:, i:j], p - off, int(p.max()) + 1 - off)

    def expand(self, k):
        return Block(
            self.ids.expand(k, -1),
            self.emb.expand(k, -1, -1),
            self.pos.expand(-1, k, -1),
            self.span,
        )

    def replace_ids(self, model, indices, new_ids):
        b = self.expand(len(new_ids))
        ids = b.ids.clone()
        ids[:, indices] = new_ids
        emb = b.emb.clone()
        emb[:, indices] = model.embed(new_ids)
        return replace(b, ids=ids, emb=emb)

    def segments(self, tok):
        ids = self.ids[0].tolist()
        start = tok.encode("State:", add_special_tokens=False)
        i = next(i + len(start) for i in range(len(ids)) if ids[i : i + len(start)] == start)
        ix = np.flatnonzero(np.array(ids) == IMG).reshape(3, -1)
        assert (np.diff(ix, axis=1) == 1).all()
        d = np.arange(i, i + 80).reshape(20, 4)[:, 1:]
        digits = np.array([tok.encode(str(j), add_special_tokens=False)[0] for j in range(10)])
        assert np.isin(np.array(ids)[d], digits).all()
        return dict(
            images=ix,
            digits=d,
            digit_ids=digits,
            state_start=i,
            state_end=i + 80,
            prompt_start=i + 81,
            prompt_end=ids.index(IMEND),
            route=len(ids) - 1,
        )


def join(*blocks):
    pos = []
    span = 0
    for b in blocks:
        pos.append(b.pos + span)
        span += b.span
    return Block(
        torch.cat([b.ids for b in blocks], 1),
        torch.cat([b.emb for b in blocks], 1),
        torch.cat(pos, -1),
        span,
    )


def route_logits(z):
    return torch.cat(
        (z[..., BASE:DONE], z[..., THINK : THINK + 1], z[..., DONE : DONE + 1]), -1
    ).float()


def route_label(z):
    i = int(z.argmax(-1).item())
    return "action" if i < SIZE else "think" if i == SIZE else "done"


def js(a, b):
    """Jensen-Shannon divergence in bits for two arrays of logits."""
    la, lb = a.float().log_softmax(-1), b.float().log_softmax(-1)
    lm = torch.logaddexp(la, lb) - np.log(2.0)
    return ((la.exp() * (la - lm)).sum(-1) + (lb.exp() * (lb - lm)).sum(-1)) * (0.5 / np.log(2.0))


def nll(z, t):
    return -z.float().log_softmax(-1).gather(-1, t.long().unsqueeze(-1)).squeeze(-1)


class Policy:
    def __init__(self):
        import transformers
        from transformers import Qwen3_5ForConditionalGeneration

        t = time.time()
        self.tok = obs_adapter().processor.tokenizer
        assert obs_adapter().text_vocabulary_size == BASE
        (self.nl,) = self.tok.encode("\n", add_special_tokens=False)
        net, report = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(ORA),
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            local_files_only=True,
            output_loading_info=True,
        )
        print("loading report", str(report)[:240])
        assert not any(
            report.get(k)
            for k in ["missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"]
        )
        self.net = net.eval().requires_grad_(False).to("cuda")
        self.text = net.model.language_model
        self.embed = self.text.embed_tokens
        self.head = net.lm_head
        self.action_head = self.head.weight[BASE:DONE]
        self.gdn_ids = [
            i for i, layer_id in enumerate(self.text.layers) if hasattr(layer_id, "linear_attn")
        ]
        assert len(self.gdn_ids) == 24
        print(
            "model loaded",
            transformers.__version__,
            round(time.time() - t, 2),
            sum(p.numel() for p in net.parameters()),
        )

    def vision(self, a):
        x = self.net.model.get_image_features(
            a.pixel_values.cuda(), a.image_grid_thw.cuda(), return_dict=True
        )
        v = torch.stack(x.pooler_output)
        assert v.shape == (3, 266, 4096)
        return v

    def obs(self, a, vis=None):
        if vis is None:
            vis = self.vision(a)
        ids = a.input_ids.long().cuda().unsqueeze(0)
        x = self.embed(ids)
        x[ids == IMG] = vis.reshape(-1, x.shape[-1]).to(x)
        return Block(ids, x, a.position_ids.cuda(), a.mrope_span)

    def tokens(self, ids):
        if not torch.is_tensor(ids):
            ids = torch.tensor(ids, dtype=torch.long, device="cuda")
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim == 0:
            ids = ids.view(1, 1)
        k, n = ids.shape
        return Block(
            ids, self.embed(ids), torch.arange(n, device="cuda").view(1, 1, n).expand(3, k, n), n
        )

    def forward(self, stream, block, keep=-1):
        p = block.pos + stream.span
        out = self.text(
            inputs_embeds=block.emb, position_ids=p, past_key_values=stream.kv, use_cache=True
        )
        stream = Stream(out.past_key_values, stream.span + block.span)
        x = out.last_hidden_state
        if keep is not None:
            x = x[:, keep]
        return stream, x

    def logits(self, x):
        return self.head(x).float()

    def scores(self, x):
        return linear(x, self.action_head).float()

    def greedy_text(self, s, max_tokens=512):
        ids = [THINK]
        for _ in range(max_tokens - 1):
            s, x = self.forward(s, self.tokens(ids[-1:]))
            z = self.logits(x)[0]
            nxt = int(z[:BASE].argmax().item())
            if z[DONE] > z[nxt]:
                nxt = DONE
            ids.append(nxt)
            if nxt in (IMEND, DONE):
                break
        if ids[-1] == IMEND:
            s, _ = self.forward(s, self.tokens([IMEND, self.nl]))
            ids.append(self.nl)
        elif ids[-1] != DONE:
            raise RuntimeError("No learned text stop within budget")
        return s, ids

    def action(self, s, b, *, force=None, evict=True):
        length, span = s.length, s.span
        s, x = self.forward(s, b)
        vec = []
        ids = []
        scores = []
        top = []
        mass = []
        for i in range(5):
            vec.append(x)
            z = self.logits(x)
            r = route_logits(z)
            scores.append(r)
            top.append(z.argmax(-1))
            mass.append(z[:, BASE:DONE].logsumexp(-1) - z.logsumexp(-1))
            y = r[:, :SIZE].argmax(-1) if force is None else force[:, i]
            ids.append(y)
            if i < 4:
                s, x = self.forward(s, self.tokens(y[:, None] + BASE))
        end = torch.stack([y + BASE, torch.full_like(y, IMEND), torch.full_like(y, self.nl)], -1)
        s, _ = self.forward(s, self.tokens(end))
        if evict:
            s.evict(length, span)
        return s, dict(
            h=torch.stack(vec, 1),
            ids=torch.stack(ids, 1),
            scores=torch.stack(scores, 1),
            top=torch.stack(top, 1),
            logmass=torch.stack(mass, 1),
        )

    def teacher(self, stream, obs, ids, evict=False):
        tail = self.tokens(
            torch.cat([ids + BASE, ids.new_tensor([IMEND, self.nl])[None].expand(len(ids), -1)], 1)
        )
        full = join(obs, tail)
        length = stream.length
        s, x = self.forward(stream, full, slice(-8, -3))
        if evict:
            s.evict(length, stream.span)
        return s, x
