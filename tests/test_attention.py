import pytest
import torch

from reflex.attention import (
    AttentionPlan,
    TokenMeta,
    block_mask,
    dense_mask,
    eligibility,
    sparse_blocks,
)
from reflex.config import AttentionConfig


def metadata():
    # Two static, three history (last two in one packet), two query groups, one padding.
    return TokenMeta(
        time=torch.tensor([[0.0, 0.0, 0.1, 0.2, 0.2, 0.4, 0.5, 0.3, 0.0]]),
        available=torch.tensor([[0.0, 0.0, 0.1, 0.2, 0.2, 0.15, 0.15, 0.2, 0.0]]),
        packet=torch.tensor([[-1, -1, 1, 2, 2, -1, -1, -1, -1]]),
        group=torch.tensor([[-2, -2, -1, -1, -1, 0, 0, 1, 2]]),
        valid=torch.tensor([[True] * 8 + [False]]),
    )


def test_exact_visibility_matrix():
    meta = metadata()
    mask = dense_mask(meta, meta, window=4)[0]
    visible = [set(row.nonzero().flatten().tolist()) for row in mask]
    assert visible == [
        {0, 1},
        {0, 1},
        {0, 1, 2},
        {0, 1, 2, 3, 4},
        {0, 1, 2, 3, 4},
        {0, 1, 2, 5, 6},
        {0, 1, 2, 5, 6},
        {0, 1, 2, 3, 4, 7},
        {0},
    ]
    # Intended execution time .5 does not let a query see the observation available at .2.
    assert not mask[6, 3]


def test_window_and_packet_tie_break():
    meta = metadata()
    meta.available[0, 2] = 0.2  # packet 1 arrives at the same time as packet 2
    mask = dense_mask(meta, meta, 4)[0]
    assert not mask[2, 3] and mask[3, 2]
    meta.available[0, 2] = -5
    mask = dense_mask(meta, meta, 4)[0]
    assert not mask[7, 2] and mask[7, 0]  # static is exempt from the history window


@pytest.mark.parametrize("window", [0.6, 4.0, 30.0])
def test_float_window_includes_boundary_and_excludes_earlier_timestamp(window):
    cutoff = torch.tensor(window + 2)
    boundary = cutoff - window
    earlier = torch.nextafter(boundary, torch.tensor(-float("inf")))
    available = torch.stack([torch.tensor(0.0), earlier, boundary, cutoff])[None]
    meta = TokenMeta(
        available,
        available,
        torch.tensor([[-1, 1, 2, -1]]),
        torch.tensor([[-2, -1, -1, 0]]),
        torch.ones(1, 4, dtype=torch.bool),
    )
    assert set(dense_mask(meta, meta, window)[0, 3].nonzero().flatten().tolist()) == {0, 2, 3}


def test_sdpa_matches_independent_dense_softmax_and_gqa():
    meta = metadata()
    q, k, v = torch.randn(1, 4, 9, 8), torch.randn(1, 2, 9, 8), torch.randn(1, 2, 9, 8)
    scores = (q @ k.repeat_interleave(2, 1).transpose(-1, -2)) / 8**0.5
    scores = scores.masked_fill(~dense_mask(meta, meta, 4)[:, None], float("-inf"))
    expected = scores.softmax(-1) @ v.repeat_interleave(2, 1)
    torch.testing.assert_close(AttentionPlan(meta, meta, 4, "sdpa")(q, k, v), expected)


@pytest.mark.parametrize("shape", [(17, 35), (130, 195), (193, 193)])
@pytest.mark.parametrize("layout", ["mixed", "ordered"])
def test_compressed_blocks_are_exact_for_ragged_ties_and_rectangular_masks(shape, layout):
    def meta(n):
        group = torch.randint(-2, 5, (2, n))
        if layout == "ordered":
            group = group.sort(1).values
        available = torch.randint(0, 12, (2, n)).float() / 5
        packet = torch.randint(0, 20, (2, n))
        valid = torch.rand(2, n) > 0.1
        valid[:, 0], group[:, 0] = True, -2
        return TokenMeta(available, available, packet, group, valid)

    query, key = meta(shape[0]), meta(shape[1])
    partial, full = sparse_blocks(query, key, 0.6, (16, 32))

    def expand(mask):
        return mask.repeat_interleave(16, 1).repeat_interleave(32, 2)[:, : shape[0], : shape[1]]

    expected = dense_mask(query, key, 0.6)
    assert not (expand(full) & ~expected).any()  # every advertised full tile is safe
    assert not (expected & ~expand(partial | full)).any()  # never omit an eligible pair
    reconstructed = expand(full) | (expand(partial) & expected)
    torch.testing.assert_close(reconstructed, expected, atol=0, rtol=0)
    mask = block_mask(query, key, 0.6, (16, 32))
    torch.testing.assert_close(mask.to_dense()[:, 0].bool(), partial | full)


def test_compressed_blocks_recognize_full_tiles_and_clock_boundaries():
    group = torch.tensor([-2] * 16 + [-1] * 32 + [0] * 16)[None]
    available = torch.tensor([0.0] * 16 + [10.0] * 16 + [10.5] * 16 + [11.0] * 16)[None]
    packet = torch.tensor([-1] * 16 + [100] * 16 + [101] * 16 + [-1] * 16)[None]
    meta = TokenMeta(available, available, packet, group, torch.ones_like(group, dtype=torch.bool))
    _, full = sparse_blocks(meta, meta, 1, (16, 16))
    assert full[0, 0, 0] and full[0, 3, 1] and full[0, 3, 2] and full[0, 3, 3]
    assert not full[0, 1, 2] and not full[0, 0, 1]


def test_compiled_mask_reuses_symbolic_episode_lengths_and_bounds_padding():
    for index in range(12):
        rows, length = 1 + index % 3, 97 + index * 37
        position = torch.arange(length)[None].expand(rows, -1)
        available = position.float() / 20
        group = torch.full_like(position, -1)
        group[:, 0] = -2
        meta = TokenMeta(available, available, position, group, position < length - index % 7)
        compiled = torch.compile(
            eligibility(meta, meta, 4.0), backend="eager", fullgraph=True, dynamic=True
        )
        b = torch.arange(rows)[:, None, None]
        q = torch.arange(length + 7)[None, :, None]
        k = torch.arange(length + 7)[None, None, :]
        actual = compiled(b, 0, q, k)
        torch.testing.assert_close(actual[:, :length, :length], dense_mask(meta, meta, 4))
        assert not actual[:, length:].any() and not actual[:, :, length:].any()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_flex_matches_reference_forward_and_backward():
    source = metadata()
    meta = TokenMeta(**{name: value.cuda() for name, value in vars(source).items()})
    dense, flex = AttentionPlan(meta, meta, 4.0, "sdpa"), AttentionPlan(meta, meta, 4.0, "flex")
    q, k, v = [torch.randn(1, h, 9, 32, device="cuda", requires_grad=True) for h in (4, 2, 2)]
    reference, actual = dense(q, k, v), flex(q, k, v)
    torch.testing.assert_close(actual, reference, atol=2e-4, rtol=2e-4)
    expected_grads = torch.autograd.grad(reference.square().sum(), (q, k, v))
    actual_grads = torch.autograd.grad(actual.square().sum(), (q, k, v))
    for a, e in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(a, e, atol=5e-4, rtol=5e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
@pytest.mark.filterwarnings("error:flex_attention called without torch.compile")
def test_flex_varied_episode_shapes_and_validation_keep_compiled_sparse_attention():
    # More than the default eight compiler entries, followed by no-grad
    # validation. Dense fallback would mask the original compilation failure.
    options = AttentionConfig(
        backend="flex",
        block_size=(128, 128),
        extra_kernel_options={
            "bwd_BLOCK_M1": 64,
            "bwd_BLOCK_N1": 64,
            "bwd_BLOCK_M2": 64,
            "bwd_BLOCK_N2": 64,
            "bwd_num_warps": 4,
        },
    )
    for gradients in (True, False):
        for index in range(12):
            rows, length = 1 + index % 3, 257 + index * 37
            window = (0.6, 4.0, 4.125, 30.0)[index % 4]
            position = torch.arange(length, device="cuda")[None].expand(rows, -1)
            available = position.float() / 20
            group = torch.full_like(position, -1)
            group[:, 0] = -2
            valid = position < length - index % 7
            meta = TokenMeta(available, available, position, group, valid)
            q, k, v = [
                torch.randn(
                    rows,
                    heads,
                    length,
                    64,
                    device="cuda",
                    dtype=torch.bfloat16,
                    requires_grad=gradients,
                )
                for heads in (16, 4, 4)
            ]
            reference_inputs = [t.detach().float().requires_grad_(gradients) for t in (q, k, v)]
            with torch.set_grad_enabled(gradients):
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    actual = AttentionPlan(meta, meta, window, options)(q, k, v)
                expected = AttentionPlan(meta, meta, window, "sdpa")(*reference_inputs)
                torch.testing.assert_close(actual.float(), expected, atol=2e-2, rtol=2e-2)
                if gradients:
                    # A shared upstream gradient isolates the operator: squaring
                    # separately rounded BF16 outputs changes the loss itself.
                    upstream = torch.randn_like(actual)
                    reference = torch.autograd.grad(expected, reference_inputs, upstream.float())
                    observed = torch.autograd.grad(actual, (q, k, v), upstream)
                    for a, e in zip(observed, reference, strict=True):
                        assert torch.isfinite(a).all()
                        error = (a.float() - e).norm() / e.norm().clamp_min(1e-12)
                        assert error < 1e-2, (rows, length, float(error))
