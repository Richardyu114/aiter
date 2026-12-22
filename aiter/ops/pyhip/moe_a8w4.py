# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""gfx942 a8w4 MoE (fp8 activations x MXFP4 weights) on the kernels of pyhip.

Opt-in with ``AITER_USE_PYHIP_A8W4_MOE=1``: ``shuffle_moe_a8w4_gfx942``
(aiter.ops.shuffle) then lays the expert weights out for these kernels, and
``fused_moe`` hands every call on such weights to ``fused_moe_a8w4``. The kernels
quantize both GEMM inputs to fp8 themselves and take the config for a token count
from pyhip's tuned table. A caller that moves the rows first (an all-gather) can
quantize them itself with ``quantize_rows`` and hand over the pair. They run for a
rank that holds every expert: under expert parallelism the experts keep AITER's own
layout and kernels.

No other kernel reads that weight layout, so a call the kernels do not serve raises
instead of falling back.
"""

import functools
import math
import os

import torch

from aiter import ActivationType, QuantType, dtypes, logger
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.moe_common import (
    DEFAULT_SITUV2_BETA,
    DEFAULT_SITUV2_LINEAR_BETA,
    GateMode,
)
from aiter.presorted_moe import bytes_overlap

_TRUTHY_ENV = ("1", "true", "True", "yes", "YES")


@functools.lru_cache(maxsize=1)
def _a8w4():
    """pyhip's a8w4 package, imported on first use."""
    import pyhip.contrib.flydsl.a8w4.weights  # also binds a8w4.weights

    return pyhip.contrib.flydsl.a8w4


def selected(w1: torch.Tensor, w2: torch.Tensor, is_ep: bool = False) -> bool:
    """Whether ``AITER_USE_PYHIP_A8W4_MOE`` asks for these kernels and they can run
    the experts ``w1`` / ``w2`` on this GPU; ``is_ep`` says they are the experts of one
    expert-parallel rank. A request they cannot meet is logged."""
    if os.environ.get("AITER_USE_PYHIP_A8W4_MOE", "0") not in _TRUTHY_ENV:
        return False
    reason = _unsupported_reason(w1, w2, is_ep=is_ep)
    if reason:
        _warn_ignored(reason)
    return not reason


@functools.cache
def _warn_ignored(reason):
    # once per reason: a model asks again for every MoE layer
    logger.warning(
        "[fused_moe] AITER_USE_PYHIP_A8W4_MOE=1 is ignored, the experts keep "
        f"AITER's own a8w4 kernels: {reason}"
    )


def _unsupported_reason(w1: torch.Tensor, w2: torch.Tensor, is_ep: bool) -> str:
    """'' when the kernels can run these experts on this GPU, else why not.

    ``w1`` [E, 2 * inter_dim, model_dim / 2] and ``w2`` [E, model_dim, inter_dim / 2]
    are the fp4x2 expert weights.
    """
    if get_gfx_runtime() != "gfx942":
        return f"{get_gfx_runtime()} is not gfx942"
    if is_ep:
        # fused_moe_a8w4 runs the kernels as a rank that holds every expert, and
        # refuses the expert_mask of an expert-parallel call
        return "expert parallelism is not served"
    if w1.dim() != 3 or w2.dim() != 3 or w1.shape[1] != w2.shape[2] * 4:
        return f"W1 {tuple(w1.shape)} / W2 {tuple(w2.shape)} are not g1u1 fp4x2 experts"
    try:
        a8w4 = _a8w4()
    except ImportError as error:
        return f"pyhip is not importable ({error})"
    experts, _, half_k = w2.shape
    # topk is not known at load; no limit of the kernels for a TP rank depends on it
    shape = (w2.shape[1], half_k * 2, experts, experts, 1)
    if not a8w4.supported(a8w4.default_config(shape, 1), shape):
        return f"no kernel for model_dim={shape[0]}, inter_dim={shape[1]}"
    return ""


def shuffle_moe(w1, w2, w1_scale, w2_scale):
    """Lay MXFP4 experts and their E8M0 scales out for these kernels.

    Inputs as for ``shuffle_moe_a8w4_gfx942``, in the layout of AITER's MXFP4
    preshuffle: W1 with rows [gate; up] and W2 out of
    ``shuffle_weight_a16w4(w, 16, False)``, their scales out of
    ``shuffle_scale_a16w4(s, E, False)``. Returns ``(w1, w2, w1_scale, w2_scale)``.
    The weights keep shape and dtype. Each scale becomes flat bytes with the
    exponents of its output channels appended, and that size is how
    ``is_moe_shuffled`` tells the layout, so no tag has to survive a wrap or a view.

    Raises ``ValueError`` for a W1 that carries ``gate_up_interleave=True`` (GUGU):
    the kernels read GGUU and would not notice.
    """
    if getattr(w1, "gate_up_interleave", False):
        raise ValueError(
            "the pyhip a8w4 MoE kernels require GGUU (separated gate/up) layout "
            "(shuffle_weight_a16w4(w, 16, False)), but W1 has "
            "gate_up_interleave=True (GUGU). Pass the GGUU-preshuffled weight."
        )
    prepared = _a8w4().weights.prepare_weights(w1, w2, w1_scale, w2_scale)
    return (
        prepared["w1"].view(w1.dtype),
        prepared["w2"].view(w2.dtype),
        prepared["w1_scale"],
        prepared["w2_scale"],
    )


def is_moe_shuffled(w1, w2, w1_scale, w2_scale) -> bool:
    """Whether the four tensors are in the layout of ``shuffle_moe``."""
    # Flat byte scales are particular to that layout; other calls never import pyhip.
    if not (
        torch.is_tensor(w1_scale)
        and w1_scale.dim() == 1
        and w1_scale.dtype == torch.uint8
    ):
        return False
    return _a8w4().weights.is_prepared(w1, w2, w1_scale, w2_scale)


def _activation(activation, beta, linear_beta, swiglu_limit):
    """``(act, situ)`` of pyhip's ``a8w4_moe``; None for an activation it does not have."""
    if activation == ActivationType.Situv2:
        # like AITER's own SiTUv2 kernels, no clamp: swiglu_limit is ignored
        beta = DEFAULT_SITUV2_BETA if beta is None else beta
        linear_beta = DEFAULT_SITUV2_LINEAR_BETA if linear_beta is None else linear_beta
        return "situv2", {
            "situ_beta": float(beta),
            "situ_linear_beta": float(linear_beta),
        }
    # None, 0 and inf are the spellings of an unclamped SiLU
    if activation == ActivationType.Silu and (
        not swiglu_limit or math.isinf(swiglu_limit)
    ):
        return "silu", None
    return None


def _pyhip_shape_key(w1: torch.Tensor, topk: int) -> tuple:
    """The key pyhip's tuned table and kernel limits go by, (model_dim, inter_dim,
    local experts, experts in all, topk), for the experts ``w1``
    [E, 2 * inter_dim, model_dim / 2] on a rank that holds every one of them
    (tensor parallelism): local experts = experts in all = E."""
    experts, rows, half_k = w1.shape
    return (half_k * 2, rows // 2, experts, experts, topk)


@functools.lru_cache(maxsize=2048)
def _config(shape, tokens, act, capturing, prequantized):
    """pyhip's tuned config for the call, logged the first time; None without one.
    ``prequantized`` keeps to the kernels that take rows the caller quantized."""
    a8w4 = _a8w4()
    config = a8w4.lookup_config(
        shape, tokens, act=act, capturing=capturing, prequantized=prequantized
    )
    # an untuned shape gets the default config, which is not checked against it
    if not a8w4.supported(
        config,
        shape,
        act=act,
        capturing=capturing,
        tokens=tokens,
        prequantized=prequantized,
    ):
        return None
    _log_config(a8w4.config_name(config), shape, act)
    return config


@functools.cache
def _log_config(name, shape, act):
    model_dim, inter_dim, experts, _, topk = shape
    logger.info(
        f"[fused_moe] using pyhip a8w4_moe {name!r} for ('gfx942', {model_dim}, "
        f"{inter_dim}, {experts}, {topk}, {act!r})"
    )


def _output_overlaps_scale(output: torch.Tensor, scale: torch.Tensor) -> bool:
    """Check a dense output against the actual bytes of a 1-D scale view."""
    if output.device != scale.device or not output.numel() or not scale.numel():
        return False
    if scale.is_contiguous():
        return bytes_overlap(output, scale)

    # Check the last element starting before the output ends, skipping stride
    # gaps. A broadcast view repeats a single element.
    end = output.data_ptr() + output.nbytes
    start = scale.data_ptr()
    if start >= end:
        return False
    step = scale.stride(0) * scale.element_size()
    if step:
        start += min(scale.numel() - 1, (end - 1 - start) // step) * step
    return start + scale.element_size() > output.data_ptr()


def fused_moe_a8w4(
    hidden_states: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    topk_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    w1_scale: torch.Tensor,
    w2_scale: torch.Tensor,
    activation: ActivationType,
    quant_type: QuantType,
    gate_mode: GateMode,
    dtype: torch.dtype,
    quant_dtype_a: torch.dtype | None,
    quant_dtype_a2: torch.dtype | None,
    beta: float | None,
    linear_beta: float | None,
    swiglu_limit: float | None,
    expert_mask: torch.Tensor | None,
    num_local_tokens: torch.Tensor | None,
    stage2_scatter,
    doweight_stage1: bool,
    a1_scale: torch.Tensor | None,
    a2_scale: torch.Tensor | None,
    bias1: torch.Tensor | None,
    bias2: torch.Tensor | None,
    deterministic: bool,
    w1_global_scale: torch.Tensor | None,
    w2_global_scale: torch.Tensor | None,
    post_gemm2_rms_weight: torch.Tensor | None,
    stage_hooks: tuple,
    output: torch.Tensor | None,
) -> torch.Tensor:
    """``fused_moe`` on weights in the layout of ``shuffle_moe``: bf16 [M, model_dim].

    Both GEMM inputs run as fp8, whatever activation dtype AITER would resolve for
    the call. ``hidden_states`` may be the fp8 rows of ``quantize_rows`` with their
    scales as ``a1_scale`` (fp32 [M]); the kernels then skip their own quantization
    of the first input. ``output``, a [M, model_dim] bf16 buffer, receives the result
    in place of a fresh tensor and must not overlap ``a1_scale``.
    ``stage_hooks`` holds what an internal caller passes to work inside AITER's two
    stages. Raises ``NotImplementedError`` for a call the kernels do not serve,
    because no other kernel reads these weights.
    """
    act = _activation(activation, beta, linear_beta, swiglu_limit)
    fp8 = (None, dtypes.fp8)
    prequantized = a1_scale is not None
    checks = (
        (get_gfx_runtime() != "gfx942", "the kernels need a gfx942 GPU"),
        (quant_type != QuantType.per_1x32, "quant_type is not per_1x32"),
        (act is None, "the activation is not SiTUv2 or unclamped SiLU"),
        (gate_mode != GateMode.SEPARATED, "gate_mode is not separated"),
        (
            hidden_states.dtype != (dtypes.fp8 if prequantized else dtypes.bf16),
            "the input is not bf16, or fp8 rows with their a1_scale",
        ),
        (
            prequantized
            and (
                a1_scale.dtype != dtypes.fp32
                or a1_scale.shape != hidden_states.shape[:1]
            ),
            "a1_scale is not one fp32 scale per row",
        ),
        (dtype != dtypes.bf16, "the output dtype is not bf16"),
        (
            quant_dtype_a not in fp8 or quant_dtype_a2 not in fp8,
            "quant_dtype_a / quant_dtype_a2 is not fp8",
        ),
        (a2_scale is not None, "a2_scale is given"),
        (
            expert_mask is not None
            or num_local_tokens is not None
            or stage2_scatter is not None,
            "expert parallelism is not served",
        ),
        (doweight_stage1, "doweight_stage1 is set"),
        (bias1 is not None or bias2 is not None, "biases are given"),
        # GEMM2 accumulates the top-k partials with atomics, in no fixed order
        (deterministic, "deterministic is set"),
        (
            w1_global_scale is not None or w2_global_scale is not None,
            "NVFP4 global scales are given",
        ),
        (post_gemm2_rms_weight is not None, "post_gemm2_rms_weight is given"),
        # the kernels run both stages in one launch
        (
            any(hook is not None for hook in stage_hooks),
            "the caller needs the two stages apart (shared experts, a stage-2 override)",
        ),
    )
    reason = next((why for failed, why in checks if failed), None)
    # Sorting zeroes the output before GEMM1 reads the row scales.
    if (
        reason is None
        and output is not None
        and a1_scale is not None
        and _output_overlaps_scale(output, a1_scale)
    ):
        reason = "output overlaps a1_scale"
    config = None
    if reason is None:
        tokens, topk = topk_ids.shape
        config = _config(
            _pyhip_shape_key(w1, topk),
            tokens,
            act[0],
            torch.cuda.is_current_stream_capturing(),
            prequantized,
        )
        if config is None:
            reason = f"no kernel config for W1 {tuple(w1.shape)} at {tokens} tokens"
    if reason is not None:
        raise NotImplementedError(
            "fused_moe got weights in the layout of the pyhip a8w4 MoE kernels "
            "(shuffle_moe_a8w4_gfx942 under AITER_USE_PYHIP_A8W4_MOE=1), which only "
            f"they read, and they do not serve this call: {reason}"
        )
    a8w4 = _a8w4()
    # fused_moe also takes row-strided input and other index / weight dtypes
    return a8w4.a8w4_moe(
        hidden_states.contiguous(),
        a8w4.weights.weight_dict(w1, w2, w1_scale, w2_scale),
        topk_weight.to(dtypes.fp32).contiguous(),
        topk_ids.to(dtypes.i32).contiguous(),
        act=act[0],
        situ=act[1],
        config=config,
        x_scale=a1_scale.contiguous() if prequantized else None,
        out=output,
    )


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """bf16 ``x`` [M, model_dim] -> (fp8 [M, model_dim], fp32 scale [M]), as the
    kernels quantize their first input (one scale per row, amax / 240).

    Nonempty rows must be on the current GPU.
    ``fused_moe_a8w4`` takes the pair as ``hidden_states`` and ``a1_scale``. A row
    quantizes the same whichever rows are beside it, so quantizing a slice of the
    rows gives that slice of the pair.
    """
    if x.dim() != 2 or x.dtype != dtypes.bf16:
        raise ValueError(
            f"expected bf16 rows [M, model_dim], got {x.dtype} {tuple(x.shape)}"
        )
    if x.shape[0] == 0:
        return x.new_empty(x.shape, dtype=dtypes.fp8), x.new_empty(0, dtype=dtypes.fp32)
    if not x.is_cuda or x.device.index != torch.cuda.current_device():
        raise ValueError("expected bf16 rows on the current GPU")
    from pyhip.contrib.flydsl.a8w4.kernels.row_quant import quantize_rows as rows

    # The kernel loads four bf16 values at a time from an 8-byte aligned base.
    if not x.is_contiguous() or x.data_ptr() % 8:
        x = x.clone(memory_format=torch.contiguous_format)
    return rows(x)


def row_quantizer(w1, w2, w1_scale, w2_scale):
    """``quantize_rows`` when ``fused_moe_a8w4`` takes the input of these experts as
    the pair it returns, at any token count; else None."""
    if not is_moe_shuffled(w1, w2, w1_scale, w2_scale):
        return None
    a8w4 = _a8w4()
    # topk is not known here; no limit of the kernels for a TP rank depends on it
    shape = _pyhip_shape_key(w1, 1)
    # what a token count without a tuned config for quantized rows falls back to
    config = a8w4.default_config(shape, 1, prequantized=True)
    if not a8w4.supported(config, shape, prequantized=True):
        return None
    return quantize_rows
