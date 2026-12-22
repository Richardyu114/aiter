# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""gfx942 a8w4 (FP8 A x MXFP4 W) MoE on the kernels of pyhip, through the entry points
a framework uses: ``shuffle_moe_a8w4_gfx942`` at load, ``fused_moe`` per call.

``AITER_USE_PYHIP_A8W4_MOE=1`` makes the relayout produce the layout of those kernels
(``aiter/ops/pyhip/moe_a8w4.py``), and fused_moe runs every call on such weights with
them, at the config pyhip's tuned table has for the token count.

The kernels round both GEMM inputs to FP8 (E4M3FNUZ) with FP32 scales, x per token and
the bf16 intermediate per token, route and 128 columns. The torch reference does the
same, so what is left is the order of the sums and of the bf16 adds into the output.

A caller that all-gathers the rows first quantizes x itself, with the quantizer
``moe_input_quantizer`` returns, and hands fused_moe the FP8 rows and their scales.
"""

import argparse
import functools
import itertools

import pandas as pd
import torch

import aiter
from aiter import ActivationType, QuantType, dtypes
from aiter.aot.flydsl.common import override_env
from aiter.fused_moe import (
    fused_moe,
    fused_moe_prepare_stage2,
    fused_topk,
    moe_input_quantizer,
    torch_moe_stage1,
    torch_moe_stage2,
)
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import GateMode
from aiter.ops.flydsl.moe_kernels import a8w4_gfx942_supported
from aiter.ops.pyhip import moe_a8w4 as pyhip_moe_a8w4
from aiter.ops.shuffle import (
    shuffle_moe_a8w4_gfx942,
    shuffle_scale_a16w4,
    shuffle_weight_a16w4,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]  # the pyhip kernels are written for the gfx942 fp8 MFMA
EXPERT, TOPK = 896, 16  # Kimi-K3 routed experts
BETA, LINEAR_BETA = 4.0, 25.0  # Kimi-K3 SiTUv2
ENV = "AITER_USE_PYHIP_A8W4_MOE"
TP = 8  # ranks that each quantize their rows before the all-gather (Kimi-K3 TP8)


def fp8_round(x, group):
    """x [M, K] rounded to FP8 E4M3FNUZ and back, with one FP32 scale (amax / 240) per
    row and ``group`` columns: what the pyhip kernels feed a GEMM.

    In their arithmetic, x * (1 / scale): bf16 values often sit exactly between two
    FP8 codes, and there the rounding of 1 / scale decides which one they get.
    """
    M, K = x.shape
    xg = x.float().view(M, K // group, group)
    amax = xg.abs().amax(-1, keepdim=True)
    # through fp64: torch divides by a Python scalar by multiplying with its reciprocal
    scale = torch.where(amax == 0, 1.0, (amax.double() / 240).float())
    codes = xg * scale.double().reciprocal().float()
    codes = codes.clamp(-240, 240).to(torch.float8_e4m3fnuz)
    return (codes.float() * scale).view(M, K)


def run_torch(
    x,
    w1_qt,
    w2_qt,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    activation=ActivationType.Situv2,
    beta=BETA,
    linear_beta=LINEAR_BETA,
):
    """SEPARATED MoE reference with the FP8 activations of the pyhip kernels. Not timed."""
    token, topk = topk_ids.shape
    inter_dim = w2_qt.shape[2] * 2
    o1 = torch_moe_stage1(
        fp8_round(x, x.shape[1]),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=dtypes.bf16,
        activation=activation,
        quant_type=QuantType.per_1x32,
        a1_scale=None,
        w1_scale=w1_scale,
        doweight=False,
        situ_beta=beta,
        situ_linear_beta=linear_beta,
    )
    return torch_moe_stage2(
        fp8_round(o1.view(token * topk, inter_dim), 128).view(token, topk, inter_dim),
        w1_qt.view(dtypes.fp4x2),
        w2_qt.view(dtypes.fp4x2),
        topk_weights,
        topk_ids,
        dtype=x.dtype,
        quant_type=QuantType.per_1x32,
        w2_scale=w2_scale,
        a2_scale=None,
        doweight=True,
    )


def cos_diff(x, y):
    x, y = x.double(), y.double()
    return float(1 - 2 * (x * y).sum() / (x * x + y * y).sum())


def check(ref, out, msg, printLog=True):
    """checkAllclose at the tolerance of the other gfx942 a8w4 MoE tests."""
    return checkAllclose(
        ref.to(dtypes.fp32),
        out.to(dtypes.fp32),
        rtol=1e-2,
        atol=2e-2 * ref.abs().max().item(),
        msg=msg,
        printLog=printLog,
    )


@functools.lru_cache(maxsize=2)
def make_experts(model_dim, inter_dim, E=EXPERT):
    """Random MXFP4 experts, kept for the token sweep of a shape: (w1, w2, w1_scale,
    w2_scale) as the torch reference reads them, and as the a16w4 GGUU preshuffle a
    caller hands to ``shuffle_moe_a8w4_gfx942``."""
    torch.manual_seed(0)
    w1 = torch.randn((E, inter_dim * 2, model_dim), dtype=dtypes.bf16)
    w2 = torch.randn((E, model_dim, inter_dim), dtype=dtypes.bf16)
    tq = aiter.get_torch_quant(QuantType.per_1x32)
    w1_qt, w1_scale = tq(w1, quant_dtype=dtypes.fp4x2)
    w2_qt, w2_scale = tq(w2, quant_dtype=dtypes.fp4x2)
    del w1, w2
    w1_qt = w1_qt.view(E, inter_dim * 2, model_dim // 2)
    w2_qt = w2_qt.view(E, model_dim, inter_dim // 2)
    raw = (
        w1_qt,
        w2_qt,
        w1_scale.view(E, inter_dim * 2, model_dim // 32),
        w2_scale.view(E, model_dim, inter_dim // 32),
    )
    preshuffled = (
        shuffle_weight_a16w4(w1_qt, 16, False),
        shuffle_weight_a16w4(w2_qt, 16, False),
        shuffle_scale_a16w4(w1_scale, E, False),
        shuffle_scale_a16w4(w2_scale, E, False),
    )
    return raw, preshuffled


def make_routing(token, model_dim, seed=0, dtype=dtypes.bf16):
    torch.manual_seed(seed)
    x = torch.randn((token, model_dim), dtype=dtype)
    score = torch.randn((token, EXPERT), dtype=dtype)
    return x, *fused_topk(x, score, TOPK, True)


def relayout(preshuffled, pyhip, is_ep=False):
    """``shuffle_moe_a8w4_gfx942`` with the backend switch set: it is read here, at load."""
    with override_env(ENV, "1" if pyhip else "0"):
        return shuffle_moe_a8w4_gfx942(*preshuffled, is_ep=is_ep)


def quantize_on_ranks(x, experts):
    """x as a row-sharded caller hands it over: each of TP ranks quantizes its rows
    with the quantizer of the experts, and an all-gather joins the FP8 rows and their
    scales. Checked against quantizing every row at once, which must give the same
    bits because a row quantizes alone."""
    quantize = moe_input_quantizer(*experts)
    assert quantize is not None, "experts in the pyhip layout offer no quantizer"
    parts = [quantize(part) for part in x.tensor_split(TP)]
    rows = torch.cat([q.view(torch.uint8) for q, _ in parts])
    scale = torch.cat([s for _, s in parts])
    whole_rows, whole_scale = quantize(x)
    assert torch.equal(rows, whole_rows.view(torch.uint8)), "rows differ by slice"
    assert torch.equal(scale, whole_scale), "scales differ by slice"
    return rows.view(whole_rows.dtype), scale


def run_moe(x, experts, topk_weights, topk_ids, entry=fused_moe, **kwargs):
    """``fused_moe`` as a serving framework calls it: on fp4x2 views of its parameters,
    which drop the tags of the relayout, so it carries them over."""
    w1, w2, w1_scale, w2_scale = experts
    w1_view, w2_view = w1.view(dtypes.fp4x2), w2.view(dtypes.fp4x2)
    w1_view.is_shuffled = w2_view.is_shuffled = True
    w1_view.a8w4_gfx942_layout = w1.a8w4_gfx942_layout
    kwargs = {
        "activation": ActivationType.Situv2,
        "beta": BETA,
        "linear_beta": LINEAR_BETA,
        **kwargs,
    }
    # fused_moe reads the flag on each call; AITER's own a8w4 kernels need it
    with override_env("AITER_SITUV2_A8W4", "1"):
        return entry(
            x,
            w1_view,
            w2_view,
            topk_weights,
            topk_ids,
            w1_scale=w1_scale,
            w2_scale=w2_scale,
            quant_type=QuantType.per_1x32,
            gate_mode=GateMode.SEPARATED.value,
            **kwargs,
        )


@benchmark()
def test_moe_a8w4_gfx942_pyhip(token, model_dim, inter_dim, dtype=dtypes.bf16):
    raw, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=True)
    assert pyhip_moe_a8w4.is_moe_shuffled(
        *experts
    ), f"{ENV}=1 left the experts in AITER's layout"
    x, topk_weights, topk_ids = make_routing(token, model_dim, dtype=dtype)
    ref = run_torch(x, *raw, topk_weights, topk_ids)

    # as with a serving framework's output buffer; NaN shows what was not written
    buffer = torch.full((token, model_dim), float("nan"), dtype=dtype)
    out, us = run_perftest(
        run_moe, x, experts, topk_weights, topk_ids, output=buffer, dtype=dtype
    )
    assert out is buffer, "the result did not go to the output buffer"
    err = check(ref, out, "pyhip: fused_moe vs torch")
    # GEMM 2 adds the bf16 partials of a token's routes in no fixed order, which can
    # put single elements of a large batch past atol
    assert err <= 1e-6, err
    cos = cos_diff(ref, out)

    # the same call on rows quantized before an all-gather; not timed: a second
    # run_perftest would change how many copies of the experts the next one makes
    rows, scale = quantize_on_ranks(x, experts)
    buffer.fill_(float("nan"))
    out_q = run_moe(
        rows,
        experts,
        topk_weights,
        topk_ids,
        a1_scale=scale,
        output=buffer,
        dtype=dtype,
    )
    assert out_q is buffer, "the result did not go to the output buffer"
    err_q = check(ref, out_q, "pyhip: fused_moe on quantized rows vs torch")
    assert err_q <= 1e-6, err_q

    flops = (
        2 * token * TOPK * 3 * inter_dim * model_dim
    )  # gate+up (2I x D) + down (D x I)
    n_exp = min(EXPERT, token * TOPK)  # experts touched
    w_bytes = n_exp * 3 * inter_dim * model_dim // 2 * (1 + 1 / 16)  # fp4 + e8m0 / 32
    nbytes = w_bytes + 2 * token * model_dim * x.element_size()
    ret = {
        "gfx": get_gfx_runtime(),
        "us": us,
        "TFLOPS": flops / us / 1e6,
        "TB/s": nbytes / us / 1e6,
        "err": err,
        "cos": cos,
        "err (fp8 rows)": err_q,
    }

    # Self-check: the bound above must catch a localized error, so zero one output row.
    probe = out.clone()
    probe[0] = 0
    assert check(ref, probe, "", printLog=False) > 1e-6, "a zeroed output row passed"

    # fused_moe allocates without output=, and takes x as a row-strided view
    wide = torch.empty((token, model_dim * 2), dtype=dtype)
    wide[:, :model_dim] = x
    out = run_moe(wide[:, :model_dim], experts, topk_weights, topk_ids)
    err = check(ref, out, "pyhip: fused_moe (own output, strided x) vs torch")
    assert err <= 1e-6, err
    return ret


def test_layout_selection(model_dim, inter_dim):
    """The switch picks the layout at load, and experts the pyhip kernels do not run
    keep AITER's, so a server with the switch set still starts."""
    _, preshuffled = make_experts(model_dim, inter_dim)
    w1_s, w2_s, _, w2_sc = preshuffled
    w1, w2, w1_scale, w2_scale = relayout(preshuffled, pyhip=False)
    assert w1.a8w4_gfx942_layout and w1_scale.a8w4_gfx942_layout
    assert w2 is w2_s and w2_scale is w2_sc
    assert not pyhip_moe_a8w4.is_moe_shuffled(w1, w2, w1_scale, w2_scale)
    # AITER's own kernels take bf16 rows only
    assert moe_input_quantizer(w1, w2, w1_scale, w2_scale) is None

    w1, w2, w1_scale, w2_scale = relayout(preshuffled, pyhip=True)
    assert not w1.a8w4_gfx942_layout and not w1_scale.a8w4_gfx942_layout
    assert w1.shape == w1_s.shape and w1.dtype == w1_s.dtype
    assert w2.shape == w2_s.shape and w2.dtype == w2_s.dtype
    assert pyhip_moe_a8w4.is_moe_shuffled(w1, w2, w1_scale, w2_scale)

    # inter_dim 128 is below what the pyhip kernels run
    _, small = make_experts(1024, 128, E=4)
    w1, w2, w1_scale, w2_scale = relayout(small, pyhip=True)
    assert w1.a8w4_gfx942_layout
    assert not pyhip_moe_a8w4.is_moe_shuffled(w1, w2, w1_scale, w2_scale)

    # an expert-parallel rank: its calls carry an expert_mask, which they refuse
    w1, w2, w1_scale, w2_scale = relayout(preshuffled, pyhip=True, is_ep=True)
    assert w1.a8w4_gfx942_layout and w1_scale.a8w4_gfx942_layout
    assert not pyhip_moe_a8w4.is_moe_shuffled(w1, w2, w1_scale, w2_scale)
    aiter.logger.info("pyhip a8w4 MoE: the switch selects the weight layout at load")


def test_relayout_refuses_gugu():
    """Like AITER's own relayout, the pyhip one reads the separated (GGUU) preshuffle.
    A gate/up interleaved (GUGU) W1 has the same shape and dtype, so it must be refused
    by its gate_up_interleave tag."""
    E, inter_dim, model_dim = 2, 256, 512
    w1 = torch.zeros((E, inter_dim * 2, model_dim // 2), dtype=torch.uint8)
    w2 = torch.zeros((E, model_dim, inter_dim // 2), dtype=torch.uint8)
    w1_scale = torch.zeros((E * inter_dim * 2, model_dim // 32), dtype=torch.uint8)
    w2_scale = torch.zeros((E * model_dim, inter_dim // 32), dtype=torch.uint8)
    for gugu, accepted in ((False, True), (True, False)):
        preshuffled = (
            shuffle_weight_a16w4(w1, 16, gugu),
            shuffle_weight_a16w4(w2, 16, False),
            shuffle_scale_a16w4(w1_scale, E, gugu),
            shuffle_scale_a16w4(w2_scale, E, False),
        )
        try:
            experts = relayout(preshuffled, pyhip=True)
        except ValueError as e:
            assert not accepted and "GUGU" in str(e), e
        else:
            assert accepted, "the pyhip relayout accepted a GUGU W1"
            assert pyhip_moe_a8w4.is_moe_shuffled(*experts)
    aiter.logger.info("pyhip a8w4 MoE: the relayout refuses a GUGU W1")


def test_cuda_graph(model_dim, inter_dim, token=8):
    """Decode runs under CUDA graphs: the launch must be capturable, and a replay must
    follow new inputs in the captured tensors."""
    raw, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=True)
    x, topk_weights, topk_ids = make_routing(token, model_dim, seed=1)
    out = torch.empty((token, model_dim), dtype=dtypes.bf16)
    run_moe(x, experts, topk_weights, topk_ids, output=out)  # compiles
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_moe(x, experts, topk_weights, topk_ids, output=out)
    for seed in (2, 3):
        new = make_routing(token, model_dim, seed=seed)
        for dst, src in zip((x, topk_weights, topk_ids), new):
            dst.copy_(src)
        out.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        ref = run_torch(x, *raw, topk_weights, topk_ids)
        err = check(ref, out, f"pyhip: CUDA graph replay, seed {seed}, vs torch")
        assert err == 0, (seed, err)


def test_activation_args(model_dim, inter_dim, token=8):
    """The activation of the call reaches the kernels. Kimi-K3's beta / linear_beta are
    fused_moe's defaults, so the sweep would not show them dropped."""
    raw, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=True)
    x, topk_weights, topk_ids = make_routing(token, model_dim, seed=4)
    for kwargs in (
        {"beta": 2.0, "linear_beta": 8.0},
        {"activation": ActivationType.Silu},  # no swiglu_limit: unclamped
    ):
        ref = run_torch(x, *raw, topk_weights, topk_ids, **kwargs)
        out = run_moe(x, experts, topk_weights, topk_ids, **kwargs)
        err = check(ref, out, f"pyhip: {kwargs} vs torch")
        assert err == 0, (kwargs, err)


def test_quantize_row_views():
    """K3 splits [router | latent] before quantizing each rank's padded rows."""
    torch.manual_seed(7)
    latent = torch.randn((TP * 3, 3584), dtype=dtypes.bf16)
    latent[-2:].zero_()
    fused = latent.new_full((latent.shape[0], EXPERT + latent.shape[1]), 256.0)
    routed = fused[:, EXPERT:]
    routed.copy_(latent)
    assert routed.stride(0) == 4480

    # A contiguous slice can still start two bytes past an aligned address.
    shifted = latent.new_empty(latent.numel() + 1)[1:].view_as(latent)
    shifted.copy_(latent)
    assert shifted.is_contiguous() and shifted.data_ptr() % 8 == 2

    quantize = pyhip_moe_a8w4.quantize_rows
    expected, scales = quantize(latent)
    assert torch.equal(scales[-2:], torch.ones_like(scales[-2:]))
    assert not expected[-2:].view(torch.uint8).any().item()
    for name, view in (("strided", routed), ("misaligned", shifted)):
        parts = [quantize(part) for part in view.tensor_split(TP)]
        rows = torch.cat([q.view(torch.uint8) for q, _ in parts])
        assert torch.equal(rows, expected.view(torch.uint8)), name
        assert torch.equal(torch.cat([s for _, s in parts]), scales), name
    aiter.logger.info("pyhip a8w4 MoE: strided and misaligned rows match dense rows")


def test_prequantized_output_alias(model_dim, inter_dim, token=8):
    """A scale can share storage with output, but sort must not zero any of it."""
    raw, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=True)
    x, weights, ids = make_routing(token, model_dim, seed=8)
    rows, scale = quantize_on_ranks(x, experts)
    ref = run_torch(x, *raw, weights, ids)
    start = 2 * token
    arena = x.new_empty(start + x.numel() // 2, dtype=dtypes.fp32)
    out = arena[start:].view(dtypes.bf16).view_as(x)

    def run(view):
        out.fill_(float("nan"))
        view.copy_(scale)
        return run_moe(
            rows, experts, weights, ids, a1_scale=view, output=out, dtype=dtypes.bf16
        )

    # Only the last FP32 scale overlaps, including in the strided case.
    for view in (arena[token + 1 : start + 1], arena[2 : start + 2 : 2]):
        try:
            run(view)
        except NotImplementedError as e:
            assert "output overlaps a1_scale" in str(e), e
        else:
            raise AssertionError("accepted output overlapping a1_scale")
    for view in (arena[token:start], arena[:start:2]):
        assert run(view) is out
        assert torch.equal(view, scale), "sort overwrote a disjoint row scale"
        err = check(ref, out, "pyhip: disjoint output and scale vs torch")
        assert err == 0, err
    aiter.logger.info("pyhip a8w4 MoE: rejected overlap and accepted disjoint views")


def test_unserved_call_raises(model_dim, inter_dim, token=8):
    """Only the pyhip kernels read their layout, so a call they do not serve must
    raise instead of reaching another kernel."""
    _, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=True)
    x, topk_weights, topk_ids = make_routing(token, model_dim, seed=5)
    rows, scale = quantize_on_ranks(x, experts)
    for inputs, kwargs in (
        (x, {"doweight_stage1": True}),
        (x, {"quant_dtype_a": dtypes.bf16}),
        (x, {"deterministic": True, "quant_dtype_a": dtypes.fp8}),
        (x, {"expert_mask": torch.ones(EXPERT, dtype=torch.int32)}),
        (x, {"activation": ActivationType.Silu, "swiglu_limit": 7.0}),
        # needs stage 2 apart from stage 1
        (x, {"entry": fused_moe_prepare_stage2}),
        # quantized rows come with one scale each, bf16 rows with none
        (rows, {"dtype": dtypes.bf16}),
        (x, {"a1_scale": scale}),
        (rows, {"dtype": dtypes.bf16, "a1_scale": scale.view(-1, 1)}),
    ):
        try:
            run_moe(inputs, experts, topk_weights, topk_ids, **kwargs)
        except NotImplementedError as e:
            assert "pyhip a8w4 MoE kernels" in str(e), e
        else:
            raise AssertionError(f"{kwargs} ran on weights in the pyhip layout")
    aiter.logger.info("pyhip a8w4 MoE: calls the kernels do not serve raise")


def test_aiter_layout_keeps_aiter_kernels(model_dim, inter_dim, token=8):
    """The switch acts at load only: experts in AITER's layout run AITER's own a8w4
    kernels whatever it says at the call."""
    _, preshuffled = make_experts(model_dim, inter_dim)
    experts = relayout(preshuffled, pyhip=False)
    x, topk_weights, topk_ids = make_routing(token, model_dim, seed=6)
    outs = []
    for value in ("0", "1"):
        with override_env(ENV, value):
            outs.append(run_moe(x, experts, topk_weights, topk_ids))
    # the same kernels: stage 2 adds the bf16 partials of a token in no fixed order
    err = check(outs[0], outs[1], f"AITER's layout with {ENV}=1 vs 0")
    assert err == 0, err


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "pyhip a8w4 MoE unsupported on %s; skipping", get_gfx_runtime()
        )
        return
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="gfx942 a8w4 MoE on the pyhip kernels (Kimi-K3 shapes) through fused_moe",
    )
    parser.add_argument(
        "-t",
        "--token",
        type=int,
        nargs="*",
        # 1 and 8: decode; 16384: a prefill chunk; pyhip's table changes kernel in between
        default=[1, 8, 300, 1024, 16384],
        help="number of tokens",
    )
    parser.add_argument(
        "-dim",
        "--dim",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(3584, 512), (3584, 384)],
        help="model_dim,inter_dim (Kimi-K3 latent MoE; inter 512 = TP6, 384 = TP8)",
    )
    args = parser.parse_args()

    test_relayout_refuses_gugu()
    model_dim, inter_dim = args.dim[0]
    test_layout_selection(model_dim, inter_dim)
    test_cuda_graph(model_dim, inter_dim)
    test_activation_args(model_dim, inter_dim)
    test_unserved_call_raises(model_dim, inter_dim)
    test_quantize_row_views()
    test_prequantized_output_alias(model_dim, inter_dim)
    if a8w4_gfx942_supported():
        test_aiter_layout_keeps_aiter_kernels(model_dim, inter_dim)
    else:
        aiter.logger.warning(
            "AITER's own a8w4 gfx942 MoE is enabled on MI325X only; not checking that "
            "its layout stays on it on %s",
            torch.cuda.get_device_name(),
        )

    df = pd.DataFrame(
        [
            test_moe_a8w4_gfx942_pyhip(token, model_dim, inter_dim)
            for (model_dim, inter_dim), token in itertools.product(args.dim, args.token)
        ]
    )
    aiter.logger.info(
        "pyhip a8w4 gfx942 MoE summary (markdown):\n%s", df.to_markdown(index=False)
    )


if __name__ == "__main__":
    main()
