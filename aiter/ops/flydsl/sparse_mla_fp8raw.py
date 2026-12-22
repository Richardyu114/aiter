# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA forward over a raw FP8 MLA cache (gfx942).

Serves the DSA prefill of Kimi-K3 on gfx942: bf16 q given as its latent and
rope parts, a cache of 576 B rows (512 e4m3fnuz latent | 64 e4m3fnuz rope, no
scales), a dense [T, topk] table of slot ids, at most 16 heads, FP8 dots.
`flydsl_sparse_mla_fp8raw_supported` says whether a call is in that slice.
The entry points (support check, forward, warmup) follow those of
ROCm/aiter#9550 for the fp8_ds_mla cache.
Tested on MI325X (304 CUs) only.
"""

import functools

import torch
from flydsl.utils import env

from aiter.jit.utils.chip_info import get_gfx_runtime

from .kernels.sparse_mla_fp8raw_gfx942 import (
    KV_LORA_RANK,
    MAX_HEADS,
    QK_ROPE_HEAD_DIM,
    RECORD_BYTES,
    build_sparse_mla_fp8raw_module,
)
from .kernels.tensor_shim import _run_compiled, current_stream_arg

# Softmax runs in exp2.
LOG2E = 1.4426950408889634

__all__ = [
    "flydsl_sparse_mla_fp8raw_fwd",
    "flydsl_sparse_mla_fp8raw_supported",
    "flydsl_sparse_mla_fp8raw_warmup",
]

# KV rows are addressed in 64 bits, so the cache has no size cap. The index
# descriptor is sized in bytes (numel * 4) and kept well inside i32.
_MAX_INDICES = 1 << 29
# q and out are addressed by i32 element offsets: row stride * row + head stride * head.
_MAX_BF16_EXTENT = 1 << 30

_SUPPORTED_GFX = ("gfx942",)


@functools.cache
def _get_launcher(device_index, num_heads):
    # Keyed by device as well: a compiled handle does not launch on another one.
    del device_index
    return build_sparse_mla_fp8raw_module(num_heads)


@functools.cache
def _zero_row(device_index):
    """The row that masked entries load."""
    device = torch.device("cuda", device_index)
    row = torch.zeros(RECORD_BYTES, dtype=torch.uint8, device=device)
    # A launch on another stream must not read the row before it is filled.
    torch.cuda.synchronize(device)
    return row


def _kv_rows(kv):
    """The cache as a 2-D [N, 576] uint8 view, or None if it is not flat rows.

    Takes [N, 576] and [N, 1, 576], uint8 or e4m3fnuz. An e4m3fn tensor is
    declined: the kernel reads the bytes as e4m3fnuz.
    """
    if kv.dtype not in (torch.uint8, torch.float8_e4m3fnuz) or kv.ndim not in (2, 3):
        return None
    if kv.shape[-1] != RECORD_BYTES or kv.stride(-1) != 1:
        return None
    if kv.ndim == 3 and kv.shape[1] != 1:
        return None
    if kv.shape[0] > 1 and kv.stride(0) != RECORD_BYTES:
        return None
    u8 = kv if kv.dtype == torch.uint8 else kv.view(torch.uint8)
    return u8.reshape(-1, RECORD_BYTES)


def _bf16_rows(t, width):
    """Is `t` a bf16 [T, H, >= width] tensor the kernel can address?"""
    return (
        torch.is_tensor(t)
        and t.is_cuda
        and t.ndim == 3
        and t.dtype == torch.bfloat16
        and t.shape[2] >= width
        and t.stride(2) == 1
        and t.stride(0) % 2 == 0
        and t.stride(1) % 2 == 0
        and t.data_ptr() % 4 == 0
        and (t.shape[0] - 1) * t.stride(0) + (t.shape[1] - 1) * t.stride(1) + width
        <= _MAX_BF16_EXTENT
    )


def _rows_disjoint(out):
    """Do the [T, H] rows of out's first 512 columns share no element?

    Sufficient, not necessary: over the token and head axes in stride order,
    each stride must clear what the axes before it span. Dense, padded and
    head-major layouts pass; an expanded axis does not.
    """
    reach = KV_LORA_RANK
    for stride, size in sorted(zip(out.stride()[:2], out.shape[:2])):
        if size > 1:
            if stride < reach:
                return False
            reach += (size - 1) * stride
    return True


def _byte_range(t, shape=None):
    """[first, past the last) address of t's elements, t cut to `shape`."""
    shape = t.shape if shape is None else shape
    if 0 in shape:
        return 0, 0
    span = sum((n - 1) * s for n, s in zip(shape, t.stride())) + 1
    first = t.data_ptr()
    return first, first + span * t.element_size()


def _overlap(a, b):
    """Do two non-empty address ranges meet?"""
    return a[0] < a[1] and b[0] < b[1] and a[0] < b[1] and b[0] < a[1]


def flydsl_sparse_mla_fp8raw_supported(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indices: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
) -> bool:
    """Can `flydsl_sparse_mla_fp8raw_fwd` serve this call?

    Reads host metadata only (no device reads, no sync), so it is safe under
    CUDA-graph capture.

    True iff: gfx942; q_nope is bf16 [T, H, 512] and q_rope bf16 [T, H, 64] with
    1 <= H <= 16, stride(2) == 1, even token/head strides, a 4 B aligned base
    and at most 2^30 elements from the first to the last one read; kv_buffer
    has a 16 B aligned base and holds uint8 or e4m3fnuz rows at a 576 B pitch
    ([N, 576] or [N, 1, 576]) of any size (rows are addressed in 64 bits; slot
    ids are int32); kv_indices is int32 [T, topk] or [T, 1, topk] on q's device
    with fewer than 2^29 entries, in any layout; out, if given, is bf16
    [T, H, >= 512] within the same limits as q, its [T, H] rows share no
    element and its address range meets none of q_nope, q_rope, kv_buffer and
    kv_indices (whole ranges are compared, so an out interleaved with an input
    in one buffer is declined); without out, T * H * 512 <= 2^30.

    The values of kv_indices are not read here: see
    `flydsl_sparse_mla_fp8raw_fwd`.
    """
    if get_gfx_runtime() not in _SUPPORTED_GFX:
        return False
    if not (_bf16_rows(q_nope, KV_LORA_RANK) and _bf16_rows(q_rope, QK_ROPE_HEAD_DIM)):
        return False
    num_tokens, num_heads, _ = q_nope.shape
    if q_nope.shape[2] != KV_LORA_RANK or q_rope.shape[2] != QK_ROPE_HEAD_DIM:
        return False
    if q_rope.shape[:2] != q_nope.shape[:2] or q_rope.device != q_nope.device:
        return False
    if not 1 <= num_heads <= MAX_HEADS:
        return False
    if not torch.is_tensor(kv_buffer) or kv_buffer.device != q_nope.device:
        return False
    kv = _kv_rows(kv_buffer)
    if kv is None or kv.data_ptr() % 16:
        return False
    idx = kv_indices
    if not torch.is_tensor(idx) or idx.device != q_nope.device:
        return False
    if idx.dtype != torch.int32 or idx.ndim not in (2, 3):
        return False
    if idx.ndim == 3 and idx.shape[1] != 1:
        return False
    if idx.shape[0] != num_tokens or idx.numel() >= _MAX_INDICES:
        return False
    if out is None:
        # The out the forward allocates is dense [T, H, 512].
        return num_tokens * num_heads * KV_LORA_RANK <= _MAX_BF16_EXTENT
    if not _bf16_rows(out, KV_LORA_RANK) or out.device != q_nope.device:
        return False
    if out.shape[0] != num_tokens or out.shape[1] != num_heads:
        return False
    # Workgroups write their rows while others still read: no shared memory.
    written = _byte_range(out, (num_tokens, num_heads, KV_LORA_RANK))
    return _rows_disjoint(out) and not any(
        _overlap(written, _byte_range(t)) for t in (q_nope, q_rope, kv, idx)
    )


def flydsl_sparse_mla_fp8raw_fwd(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_buffer: torch.Tensor,
    kv_indices: torch.Tensor,
    softmax_scale: float,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sparse MLA over a raw FP8 MLA cache.

    Args:
        q_nope: [T, H, 512] bf16, H <= 16.
        q_rope: [T, H, 64] bf16.
        kv_buffer: rows of 512 e4m3fnuz latent | 64 e4m3fnuz rope, see
            `flydsl_sparse_mla_fp8raw_supported`.
        kv_indices: [T, topk] or [T, 1, topk] int32 GLOBAL slot ids. An entry
            < 0 anywhere in a row is masked. Every other entry must be a row
            of kv_buffer: it is not checked, and a larger one reads past the
            cache. A table that is not contiguous is copied.
        softmax_scale: the layer's softmax scale.
        out: optional [T, H, >= 512] bf16 destination (strided views are
            fine); only the first 512 columns are written.

    The dots and the attention weights are FP8 and q is cast to FP8 as it is,
    as in SGLang's Triton kernel for an FP8 cache. The two still do not match
    bit for bit: the weights are rounded against another running maximum and
    the sums run in another order. A row with no unmasked key gives out = 0.

    One workgroup per query row: a row of 2048 keys takes 45 to 60 us on MI325X
    whatever the batch, so below about 64 rows a kernel that splits each row
    over several workgroups is faster.

    The first call on a device for a new H JIT-compiles the kernel and
    synchronizes the device once: call `flydsl_sparse_mla_fp8raw_warmup` on
    that device before CUDA-graph capture. The launch itself does no host sync.

    Returns:
        out.

    """
    if not flydsl_sparse_mla_fp8raw_supported(
        q_nope, q_rope, kv_buffer, kv_indices, out=out
    ):
        raise ValueError(
            "flydsl_sparse_mla_fp8raw_fwd: unsupported call, check "
            "flydsl_sparse_mla_fp8raw_supported"
        )
    num_tokens, num_heads, _ = q_nope.shape
    device = q_nope.device
    if out is None:
        out = torch.empty(
            (num_tokens, num_heads, KV_LORA_RANK), dtype=torch.bfloat16, device=device
        )
    topk = kv_indices.shape[-1]
    if num_tokens == 0:
        return out
    if topk == 0:
        out[..., :KV_LORA_RANK].zero_()
        return out
    # The kernel reads the table as dense rows. reshape() would keep a view
    # whose rows still line up at a constant stride.
    idx = kv_indices.contiguous().view(-1)
    _run_compiled(
        _get_launcher(device.index, num_heads),
        q_nope,
        q_rope,
        _kv_rows(kv_buffer),
        idx,
        _zero_row(device.index),
        out,
        num_tokens,
        q_nope.stride(0),
        q_nope.stride(1),
        q_rope.stride(0),
        q_rope.stride(1),
        out.stride(0),
        out.stride(1),
        float(softmax_scale * LOG2E),
        topk,
        idx.numel() * 4,
        # Bound to q's device: the ambient current stream may be another one's.
        current_stream_arg(device),
    )
    return out


def flydsl_sparse_mla_fp8raw_warmup(
    device: torch.device | str | int | None = None,
    heads: tuple[int, ...] = (12,),
) -> bool:
    """Compile the kernel for every listed head count on `device` and run it
    once on a problem with a known result, so no JIT compile lands inside a
    request or a CUDA-graph capture.

    Returns whether the kernel ran: False in compile-only mode, which builds it
    and launches nothing. Raises RuntimeError if it ran and out is not the
    known result (a launch failure is printed, not raised).
    """
    dev = (
        torch.device("cuda", torch.cuda.current_device())
        if device is None
        else torch.device(device)
    )
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    # One key with 1.0 (0x40 in e4m3fnuz) in every column beside a masked
    # entry: out is 1.0 for any q.
    kv = torch.full((1, RECORD_BYTES), 0x40, dtype=torch.uint8, device=dev)
    indices = torch.tensor([[0, -1]], dtype=torch.int32, device=dev)
    for num_heads in heads:
        q = torch.zeros(
            1,
            num_heads,
            KV_LORA_RANK + QK_ROPE_HEAD_DIM,
            dtype=torch.bfloat16,
            device=dev,
        )
        out = torch.full(
            (1, num_heads, KV_LORA_RANK), float("nan"), dtype=q.dtype, device=dev
        )
        flydsl_sparse_mla_fp8raw_fwd(
            q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:], kv, indices, 1.0, out=out
        )
        if env.compile.compile_only:
            continue
        if not bool((out == 1).all()):
            raise RuntimeError(
                "flydsl_sparse_mla_fp8raw_warmup: the kernel for "
                f"{num_heads} heads did not return the known result on {dev}"
            )
    return not env.compile.compile_only
