# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA on a raw FP8 MLA cache vs a float64 torch reference.

The call is the one Kimi-K3 prefill makes on gfx942: bf16 q given as its latent
``[T, H, 512]`` and rope ``[T, H, 64]`` parts, a ``[slots, 1, 576]`` cache of raw
e4m3fnuz rows (512 latent | 64 rope, no scales) and a dense ``[T, topk]`` int32
table of slot ids. Torch is the reference only (not timed).

Shape mapping (Kimi-K3.1-Pro prefill): ``heads`` = local heads (12 at TP8),
``tokens`` = query rows of the chunk (16384 at TP8), ``topk`` = keys per row.

``case`` is the index table:
- full: every entry is a slot.
- prefix: min(pos + 1, topk) slots per row, then -1 (the start of a context).
- holes: random row lengths, plus rows with no slot, rows shorter than one step
  and -1 inside the valid prefix.

``q_gain`` scales q: at 1 the softmax is near uniform, at 30 it is sharp, so a
missed rescale or a wrong mask shows in the output.

The kernel casts q to FP8 as it is, saturating at 240, as SGLang's Triton sparse
MLA kernel does on this cache, and the attention weights to FP8. The reference
takes the same cast q and exact weights, so the tolerances cover the FP8 weights
only.

``test_sparse_mla_fp8raw_past_4gib`` reads rows below 2 GiB, between 2 and 4 GiB
and past 4 GiB of a 5 GiB pool.

Those tolerances pass a row of 1000 keys with one of them misread, so the
``check_*`` functions pin what has an exact answer: a row with one key returns
that key's latent bit for bit (every table position once), two keys one octave
apart get the weights 2/3 and 1/3, a table that is not contiguous gives the bits
of its contiguous copy, and only the first 512 columns of a wider out change.
"""

import argparse
import itertools
import math
import os

import pandas as pd
import torch

import aiter
from aiter import dtypes
from aiter.jit.utils.chip_info import get_gfx_runtime
from aiter.ops.flydsl.sparse_mla_fp8raw import (
    flydsl_sparse_mla_fp8raw_fwd,
    flydsl_sparse_mla_fp8raw_supported,
    flydsl_sparse_mla_fp8raw_warmup,
)
from aiter.test_common import benchmark, checkAllclose, run_perftest

torch.set_default_device("cuda")

SUPPORTED_GFX = ["gfx942"]
KV_LORA_RANK = 512
ROPE_DIM = 64
RECORD_BYTES = KV_LORA_RANK + ROPE_DIM
SCALE = RECORD_BYTES**-0.5
FP8_MAX = 240.0  # e4m3fnuz
# Query rows the reference handles at once: [rows, topk, 576] f64 keys.
REF_CHUNK = 64
POOL_BYTES = 5 * 2**30


def make_cache(num_slots, gen):
    """[num_slots, 576] uint8 rows in the arch's native e4m3."""
    latent = torch.randn(num_slots, KV_LORA_RANK, generator=gen) * 0.3
    rope = torch.randn(num_slots, ROPE_DIM, generator=gen) * 0.5
    return torch.cat([latent, rope], dim=1).to(dtypes.fp8).view(torch.uint8)


def make_indices(case, tokens, topk, num_slots, gen):
    """[tokens, topk] int32 slot ids for one of the ``case`` tables."""
    slots = torch.randint(
        0, num_slots, (tokens, topk), generator=gen, dtype=torch.int32
    )
    if case == "full":
        return slots
    if case == "prefix":
        positions = torch.randint(0, 3 * topk, (tokens,), generator=gen)
        edges = torch.tensor([0, 1, topk - 1, topk])[:tokens]
        positions[: len(edges)] = edges
        lens = torch.clamp(positions + 1, max=topk)
    else:
        edges = torch.tensor([0, 1, 127, 128, 129, topk - 1, topk, 0])[:tokens]
        lens = torch.randint(0, topk + 1, (tokens,), generator=gen)
        lens[: len(edges)] = edges.clamp(max=topk)
    indices = torch.where(torch.arange(topk) < lens[:, None], slots, -1)
    if case == "holes":
        holes = torch.rand(tokens, topk, generator=gen) < 0.1
        holes[: len(edges)] = False
        indices[holes] = -1
    return indices


def make_q(tokens, heads, q_gain, gen):
    q = torch.randn(tokens, heads, RECORD_BYTES, generator=gen)
    return (q * 0.5 * q_gain).to(dtypes.bf16)


def quantize_q(q):
    """q as the kernel takes it: each value cast to FP8 as it is, saturating at
    the e4m3fnuz maximum."""
    return q.float().clamp(-FP8_MAX, FP8_MAX).to(dtypes.fp8).double()


def run_torch(q, cache, indices, scale):
    """f64 out over each row's entries >= 0, on the quantized q; a row with none
    gives 0."""
    kv = cache.view(dtypes.fp8).double()
    tokens, heads, _ = q.shape
    q8 = quantize_q(q)
    out = torch.zeros(tokens, heads, KV_LORA_RANK, dtype=torch.float64)
    for r0 in range(0, tokens, REF_CHUNK):
        slot = indices[r0 : r0 + REF_CHUNK].long()
        k = kv[slot.clamp(min=0)]
        s = torch.einsum("chd,cwd->chw", q8[r0 : r0 + REF_CHUNK], k) * scale
        s = s.masked_fill((slot < 0)[:, None, :], float("-inf"))
        p = torch.softmax(s, dim=-1).nan_to_num(nan=0.0)
        v = k[..., :KV_LORA_RANK]
        out[r0 : r0 + REF_CHUNK] = torch.einsum("chw,cwd->chd", p, v)
    return out


def check_candidate(name, out, ref_out, indices):
    """Assert one candidate's out against the reference; returns the mismatch
    fraction."""
    live = (indices >= 0).any(dim=1)
    # Rows differ in scale by orders of magnitude (1 key against 2048), so compare
    # in units of each row's RMS. FP8 weights (3 mantissa bits) leave a
    # near-uniform row about 2.4% RMS off the reference; measured worst element
    # 0.57 of this tolerance, MI325X.
    rms = ref_out.pow(2).mean(dim=(1, 2), keepdim=True).sqrt()
    rms = torch.where(rms > 0, rms, torch.ones_like(rms))
    err = checkAllclose(
        (ref_out / rms).float(),
        (out.double() / rms).float(),
        rtol=6e-2,
        atol=0.25,
        msg=f"{name}: out ",
    )
    assert err == 0, f"{name}: {err:.2%} of out outside rtol/atol"
    if live.any():
        delta = (out.double() - ref_out)[live].norm() / ref_out[live].norm()
        assert delta < 4e-2, f"{name}: relative error {delta:.2e}"
    assert not out[~live].any(), f"{name}: a row with no valid key is not 0"
    return err


def roofline(ret, name, us, heads, tokens, indices):
    n_keys = int((indices >= 0).sum())
    # QK over 576 dims and PV over 512, per kept key and head.
    flops = 2 * heads * n_keys * (RECORD_BYTES + KV_LORA_RANK)
    nbytes = (
        tokens * heads * RECORD_BYTES * 2
        + tokens * heads * KV_LORA_RANK * 2
        + n_keys * RECORD_BYTES
        + indices.numel() * 4
    )
    ret[f"{name} us"] = us
    ret[f"{name} TFLOPS"] = flops / us / 1e6
    ret[f"{name} TB/s"] = nbytes / us / 1e6


def candidates(q, kv, indices):
    """The model's call on each kernel, each into its own NaN-filled out."""
    q_nope, q_rope = q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:]

    def call(fwd):
        out = torch.full(
            (q.shape[0], q.shape[1], KV_LORA_RANK), float("nan"), dtype=dtypes.bf16
        )
        return lambda: fwd(q_nope, q_rope, kv, indices, SCALE, out=out)

    return {"flydsl": call(flydsl_sparse_mla_fp8raw_fwd)}


@benchmark()
def test_sparse_mla_fp8raw(heads, tokens, topk, case, q_gain):
    gen = torch.Generator(device="cuda").manual_seed(heads * 1000 + tokens)
    num_slots = 3 * topk
    cache = make_cache(num_slots, gen)
    # One row per page, as the model hands the cache over.
    kv = cache.unsqueeze(1)
    indices = make_indices(case, tokens, topk, num_slots, gen)
    q = make_q(tokens, heads, q_gain, gen)
    assert flydsl_sparse_mla_fp8raw_supported(
        q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:], kv, indices
    )
    ref_out = run_torch(q, cache, indices, SCALE)

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates(q, kv, indices).items():
        out, us = run_perftest(fn)
        ret[f"{name} err"] = check_candidate(name, out, ref_out, indices)
        roofline(ret, name, us, heads, tokens, indices)
    return ret


@benchmark()
def test_sparse_mla_fp8raw_past_4gib(heads, tokens, topk):
    gen = torch.Generator(device="cuda").manual_seed(3)
    num_slots = POOL_BYTES // RECORD_BYTES
    small = make_cache(3 * topk, gen)
    n = small.shape[0]
    # The rows that get read: below 2 GiB, between 2 and 4 GiB, past 4 GiB.
    lines = [0, 2**31 // RECORD_BYTES + 1, 2**32 // RECORD_BYTES + 1, num_slots]
    counts = [n // 3, n // 3, n - 2 * (n // 3)]
    slots = torch.cat(
        [
            lo + torch.randperm(hi - lo, generator=gen)[:c]
            for lo, hi, c in zip(lines[:-1], lines[1:], counts)
        ]
    )
    big = torch.empty(num_slots, RECORD_BYTES, dtype=torch.uint8)
    big[slots] = small
    local = make_indices("prefix", tokens, topk, n, gen)
    indices = torch.where(local >= 0, slots[local.clamp(min=0).long()], -1).to(
        torch.int32
    )
    offsets = indices.long() * RECORD_BYTES
    assert int(offsets.max()) >= 2**32
    assert bool(((offsets >= 2**31) & (offsets < 2**32)).any())
    q = make_q(tokens, heads, 1.0, gen)
    ref_out = run_torch(q, small, local, SCALE)
    # The same kernel over the compact cache with local ids does the same work
    # in the same order, so the big pool must give the same bits.
    out_small = flydsl_sparse_mla_fp8raw_fwd(
        q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:], small.unsqueeze(1), local, SCALE
    )

    ret = {"gfx": get_gfx_runtime()}
    for name, fn in candidates(q, big.unsqueeze(1), indices).items():
        out, us = run_perftest(fn)
        assert torch.equal(out, out_small), f"{name}: the big pool changes the bits"
        ret[f"{name} err"] = check_candidate(name, out, ref_out, indices)
        roofline(ret, name, us, heads, tokens, indices)
    return ret


def check_supported_gate():
    """Calls outside the kernel's slice are declined, not run."""
    gen = torch.Generator(device="cuda").manual_seed(1)
    kv = make_cache(64, gen).unsqueeze(1)
    indices = make_indices("full", 4, 64, 64, gen)
    q = make_q(4, 16, 1.0, gen)
    call = {
        "q_nope": q[..., :KV_LORA_RANK],
        "q_rope": q[..., KV_LORA_RANK:],
        "kv_buffer": kv,
        "kv_indices": indices,
    }
    assert flydsl_sparse_mla_fp8raw_supported(**call)
    q17 = make_q(4, 17, 1.0, gen)
    padded_pitch = torch.zeros(4, 16, RECORD_BYTES + 16, dtype=torch.uint8)
    declined = {
        "17 heads": {
            "q_nope": q17[..., :KV_LORA_RANK],
            "q_rope": q17[..., KV_LORA_RANK:],
        },
        "fp32 q": {"q_nope": q[..., :KV_LORA_RANK].float()},
        "a 128-wide rope": {"q_rope": torch.zeros(4, 16, 128, dtype=dtypes.bf16)},
        "656 B records": {"kv_buffer": torch.zeros(64, 1, 656, dtype=torch.uint8)},
        "e4m3fn rows": {"kv_buffer": kv.view(torch.float8_e4m3fn)},
        "padded row pitch": {"kv_buffer": padded_pitch[0, :, :RECORD_BYTES]},
        "int64 indices": {"kv_indices": indices.long()},
        "indices on the host": {"kv_indices": indices.cpu()},
        "indices of another batch": {"kv_indices": indices[:3]},
        "out narrower than 512": {"out": torch.empty(4, 16, 256, dtype=dtypes.bf16)},
        "an out whose rows share memory": {
            "out": torch.empty(1, 16, KV_LORA_RANK, dtype=dtypes.bf16).expand(4, -1, -1)
        },
        "an out over q": {"out": q[..., :KV_LORA_RANK]},
        # one q row repeated: the inputs fit, the out the forward allocates does not
        "a default out past 2^30 elements": {
            "q_nope": q[:1, :, :KV_LORA_RANK].expand(350000, -1, -1),
            "q_rope": q[:1, :, KV_LORA_RANK:].expand(350000, -1, -1),
            "kv_indices": indices[:1, :1].expand(350000, 1),
        },
    }
    for what, override in declined.items():
        assert not flydsl_sparse_mla_fp8raw_supported(**(call | override)), what
    accepted = {
        "a wider out": {"out": torch.empty(4, 16, 600, dtype=dtypes.bf16)},
        "a head-major out": {
            "out": torch.empty(16, 4, KV_LORA_RANK, dtype=dtypes.bf16).transpose(0, 1)
        },
        "a table with no entry": {"kv_indices": indices[:, :0]},
        "a batch with no row": {
            "q_nope": q[:0, :, :KV_LORA_RANK],
            "q_rope": q[:0, :, KV_LORA_RANK:],
            "kv_indices": indices[:0],
        },
    }
    for what, override in accepted.items():
        assert flydsl_sparse_mla_fp8raw_supported(**(call | override)), what
    aiter.logger.info("sparse_mla_fp8raw: %d unsupported calls declined", len(declined))


def check_warmup():
    """The warmup tells a kernel that ran from one that was only compiled."""
    assert flydsl_sparse_mla_fp8raw_warmup(heads=(12,)), "the kernel did not run"
    os.environ["COMPILE_ONLY"] = "1"
    try:
        ran = flydsl_sparse_mla_fp8raw_warmup(heads=(3,))
    finally:
        del os.environ["COMPILE_ONLY"]
    assert not ran, "a compile-only warmup reported a run"


def check_table_layouts(heads, strided_first):
    """A table that is not contiguous gives the bits of its contiguous copy,
    whichever of the two the compiled handle of ``heads`` sees first."""
    gen = torch.Generator(device="cuda").manual_seed(heads)
    tokens, topk = 37, 64
    cache = make_cache(3 * topk, gen)
    q = make_q(tokens, heads, 1.0, gen)
    q_nope, q_rope = q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:]
    wide = torch.randint(
        0, cache.shape[0], (tokens, 2 * topk), generator=gen, dtype=torch.int32
    )
    tables = {
        "every second column": wide[:, ::2],
        "[T, 1, topk]": wide[:, :topk].unsqueeze(1),
        "column-major storage": wide[:, :topk].t().contiguous().t(),
        "one column": wide[:, 3:4],
        "one entry for every row": wide[5:6, 7:8].expand(tokens, 1),
    }
    for name, table in tables.items():
        calls = [table, table.contiguous()]
        outs = [
            flydsl_sparse_mla_fp8raw_fwd(q_nope, q_rope, cache.unsqueeze(1), t, SCALE)
            for t in (calls if strided_first else calls[::-1])
        ]
        assert torch.equal(outs[0], outs[1]), f"{name}: the layout changes the bits"


def check_one_key_rows(heads, topk):
    """Row p's only key is entry p of its table row: every position of the table
    is read once, and each row returns its key's latent bit for bit."""
    gen = torch.Generator(device="cuda").manual_seed(topk)
    cache = make_cache(3 * topk, gen)
    slots = torch.randint(0, cache.shape[0], (topk,), generator=gen, dtype=torch.int32)
    indices = torch.full((topk, topk), -1, dtype=torch.int32)
    indices[torch.arange(topk), torch.arange(topk)] = slots
    q = make_q(topk, heads, 1.0, gen)
    out = torch.full((topk, heads, KV_LORA_RANK), float("nan"), dtype=dtypes.bf16)
    flydsl_sparse_mla_fp8raw_fwd(
        q[..., :KV_LORA_RANK],
        q[..., KV_LORA_RANK:],
        cache.unsqueeze(1),
        indices,
        SCALE,
        out=out,
    )
    latent = cache[slots.long(), :KV_LORA_RANK].view(dtypes.fp8).to(dtypes.bf16)
    wrong = (out != latent[:, None, :]).any(dim=(1, 2))
    assert not wrong.any(), f"topk {topk}: {int(wrong.sum())} one-key rows are off"


def check_two_key_rows(heads):
    """Two keys in one group, in two groups, two waves and two steps, with scores
    one octave apart: the weights are 2/3 and 1/3, and the sign of q says which key
    gets which. Both are exact in FP8, so only the bf16 out rounds. q is head-major
    and out the forward's own, as in the model's call."""
    gen = torch.Generator(device="cuda").manual_seed(2)
    topk = 2049
    places = [(0, 1), (15, 16), (31, 32), (127, 128), (2047, 2048)]
    cache = make_cache(2, gen)
    # The score reads latent dim 0 alone: 1.0 in slot 0, 2.0 in slot 1.
    cache[:, KV_LORA_RANK:] = 0
    cache[:, 0] = torch.tensor([1.0, 2.0]).to(dtypes.fp8).view(torch.uint8)
    indices = torch.full((len(places), topk), -1, dtype=torch.int32)
    for row, (first, second) in enumerate(places):
        indices[row, first] = 0
        indices[row, second] = 1
    sign = torch.where(torch.arange(heads) % 2 == 0, 1.0, -1.0)
    # [H, T, D] storage viewed as [T, H, D]
    q = torch.zeros(heads, len(places), RECORD_BYTES, dtype=dtypes.bf16).transpose(0, 1)
    q[:, :, 0] = sign.to(dtypes.bf16)
    # softmax_scale = ln 2: the scores are +-1 and +-2 in powers of two
    out = flydsl_sparse_mla_fp8raw_fwd(
        q[..., :KV_LORA_RANK],
        q[..., KV_LORA_RANK:],
        cache.unsqueeze(1),
        indices,
        math.log(2),
    )
    latent = cache[:, :KV_LORA_RANK].view(dtypes.fp8).double()
    w0 = torch.where(sign > 0, 1 / 3, 2 / 3).double()[:, None]
    ref = (w0 * latent[0] + (1 - w0) * latent[1]).expand(len(places), -1, -1)
    err = checkAllclose(
        ref.float(), out.float(), rtol=1e-2, atol=1e-3, msg="two-key rows: out "
    )
    assert err == 0, f"two-key rows: {err:.2%} of out outside rtol/atol"


def check_q_saturation(heads):
    """q values past the FP8 range count as +-240, as in SGLang's Triton kernel: two
    keys whose scores are then one octave apart get the weights 2/3 and 1/3. A cast
    that wrapped or gave NaN would not."""
    gen = torch.Generator(device="cuda").manual_seed(3)
    cache = make_cache(2, gen)
    # The score reads latent dim 0 alone: 2^-6 in slot 0, 2^-5 in slot 1.
    cache[:, KV_LORA_RANK:] = 0
    cache[:, 0] = torch.tensor([2.0**-6, 2.0**-5]).to(dtypes.fp8).view(torch.uint8)
    indices = torch.full((1, 2048), -1, dtype=torch.int32)
    indices[0, 0] = 0
    indices[0, 1] = 1
    sign = torch.where(torch.arange(heads) % 2 == 0, 1.0, -1.0)
    q = torch.zeros(1, heads, RECORD_BYTES, dtype=dtypes.bf16)
    # 480 and 1e6 both saturate to 240
    q[0, :, 0] = (sign * torch.where(torch.arange(heads) % 4 < 2, 480.0, 1.0e6)).to(
        dtypes.bf16
    )
    # 240 * 2^-6 * softmax_scale = ln 2: the scores are +-1 and +-2 in powers of two
    out = flydsl_sparse_mla_fp8raw_fwd(
        q[..., :KV_LORA_RANK],
        q[..., KV_LORA_RANK:],
        cache.unsqueeze(1),
        indices,
        math.log(2) / (FP8_MAX * 2.0**-6),
    )
    latent = cache[:, :KV_LORA_RANK].view(dtypes.fp8).double()
    w0 = torch.where(sign > 0, 1 / 3, 2 / 3).double()[:, None]
    ref = (w0 * latent[0] + (1 - w0) * latent[1]).expand(1, -1, -1)
    err = checkAllclose(
        ref.float(), out.float(), rtol=1e-2, atol=1e-3, msg="saturated q: out "
    )
    assert err == 0, f"saturated q: {err:.2%} of out outside rtol/atol"


def check_out_columns(heads):
    """Only the first 512 columns of a wider out change, also when the table has
    no entry or no key, and the batch no row."""
    gen = torch.Generator(device="cuda").manual_seed(4)
    tokens, topk, width = 9, 64, 600
    cache = make_cache(3 * topk, gen)
    q = make_q(tokens, heads, 1.0, gen)
    q_nope, q_rope = q[..., :KV_LORA_RANK], q[..., KV_LORA_RANK:]
    full = make_indices("full", tokens, topk, cache.shape[0], gen)
    kv = cache.unsqueeze(1)
    zeros = torch.zeros(tokens, heads, KV_LORA_RANK, dtype=dtypes.bf16)
    dense = flydsl_sparse_mla_fp8raw_fwd(q_nope, q_rope, kv, full, SCALE)
    tables = {
        "a full table": (full, dense),
        "a table with no entry": (full[:, :0], zeros),
        "a table with no key": (torch.full_like(full, -1), zeros),
    }
    for name, (table, want) in tables.items():
        out = torch.full((tokens, heads, width), 7.0, dtype=dtypes.bf16)
        got = flydsl_sparse_mla_fp8raw_fwd(q_nope, q_rope, kv, table, SCALE, out=out)
        assert got is out, name
        assert torch.equal(out[..., :KV_LORA_RANK], want), name
        assert bool((out[..., KV_LORA_RANK:] == 7).all()), f"{name}: wrote past 512"
    out = torch.full((0, heads, width), 7.0, dtype=dtypes.bf16)
    got = flydsl_sparse_mla_fp8raw_fwd(
        q_nope[:0], q_rope[:0], kv, full[:0], SCALE, out=out
    )
    assert got is out, "a batch with no row"


def main():
    if get_gfx_runtime() not in SUPPORTED_GFX:
        aiter.logger.warning(
            "flydsl sparse_mla_fp8raw unsupported on %s; skipping", get_gfx_runtime()
        )
        return

    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="config input of test",
    )
    parser.add_argument(
        "-s",
        "--shape",
        type=dtypes.str2tuple,
        nargs="*",
        default=[(12, 300), (16, 37), (8, 160), (1, 70), (4, 1), (12, 16384)],
        help="(heads, tokens) pairs; 12,16384 is the Kimi-K3.1-Pro TP8 chunk.\n"
        "    e.g.: -s 12,16384 16,37",
    )
    parser.add_argument(
        "-k",
        "--topk",
        type=int,
        nargs="*",
        default=[2048, 1000, 2560],
        help="Keys per row.\n    e.g.: -k 2048",
    )
    parser.add_argument(
        "-c",
        "--case",
        type=str,
        nargs="*",
        default=["full", "prefix", "holes"],
        choices=["full", "prefix", "holes"],
        help="Index table (see the module docstring).\n    e.g.: -c holes",
    )
    parser.add_argument(
        "--q-gain",
        type=float,
        nargs="*",
        default=[1.0, 30.0],
        help="q scale: 1 gives a near-uniform softmax, 30 a sharp one.\n"
        "    e.g.: --q-gain 30",
    )
    args = parser.parse_args()

    check_supported_gate()
    check_warmup()
    # 5 heads launch nowhere else here: their handle is compiled on a strided table.
    check_table_layouts(5, strided_first=True)
    check_table_layouts(12, strided_first=False)
    check_one_key_rows(12, 2048)
    check_one_key_rows(16, 2049)
    check_two_key_rows(12)
    check_q_saturation(12)
    check_out_columns(12)
    aiter.logger.info("sparse_mla_fp8raw: exact checks passed")

    df = [
        test_sparse_mla_fp8raw(heads, tokens, topk, case, q_gain)
        for (heads, tokens), topk, case, q_gain in itertools.product(
            args.shape, args.topk, args.case, args.q_gain
        )
    ]
    aiter.logger.info(
        "sparse_mla_fp8raw summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )

    free, _ = torch.cuda.mem_get_info()
    if free < POOL_BYTES + 2**30:
        aiter.logger.warning(
            "sparse_mla_fp8raw past 4 GiB: needs %.1f GiB free, %.1f free; skipping",
            (POOL_BYTES + 2**30) / 2**30,
            free / 2**30,
        )
        return
    df = [test_sparse_mla_fp8raw_past_4gib(16, 64, topk) for topk in args.topk]
    aiter.logger.info(
        "sparse_mla_fp8raw past 4 GiB summary (markdown):\n%s",
        pd.DataFrame(df).to_markdown(index=False),
    )


if __name__ == "__main__":
    main()
