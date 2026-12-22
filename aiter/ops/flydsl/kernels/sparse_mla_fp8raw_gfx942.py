# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

"""FlyDSL sparse MLA prefill over raw FP8 MLA rows, gfx942.

Background. The FP8 of gfx942 is e4m3fnuz (largest value 240), not the e4m3fn of
gfx950. On gfx942 SGLang by default keeps the FP8 MLA cache of its DSA models
fully quantized: the bf16 latent and the bf16 rope are both cast to e4m3fnuz
with scale = 1, so a row is 576 B and stores no scale. The fp8_ds_mla row that
ROCm/aiter#9550 reads is 656 B: fp8 latent, four fp32 scales, bf16 rope.

Replaces, for the DSA prefill, the Triton kernels of SGLang's
sglang/kernels/ops/attention/dsa/triton_sparse_mla.py. Its triton_sparse_mla_fwd
picks one by the number of query rows: _sparse_mla_fwd_split_dim_kernel for more
rows than CUs (long prefill); for fewer, _sparse_mla_fused_kernel, or
_sparse_mla_split_k_kernel followed by _sparse_mla_reduce_kernel. The numerics
here are those of these kernels, not of #9550.

Derived from the gfx942 kernel of #9550 (sparse MLA prefill on the fp8_ds_mla
cache). From it: the FlyDSL helpers (LDS access, the fp8 MFMA and pack, the
bounded index tensor, the guarded region). New here: the 576 B rows without
scales, keys loaded straight into registers, PV in fp8 on V transposed by a
one-hot MFMA, and four waves that share nothing until the end of a row.

Q quantization: scale = 1, aligned with those Triton kernels. Each bf16 value of
q is cast to e4m3fnuz as it is, saturating at 240. Aligning with #9550 instead
means quantizing q per row and per head: one power-of-two scale that brings the
head's largest |q| into [64, 128), q held as an fp8 high part plus an fp8
residual, and the scores divided by the scale.

Tested on MI325X (304 CUs) only.

Row (576 B): 512 e4m3fnuz latent | 64 e4m3fnuz rope, no scales.

One 4-wave workgroup per query row. The four waves are independent workers: a
128-token step of the row's index list gives wave w the tokens [32w, 32w + 32),
as two 16-token groups A and B. Nothing crosses waves until the end of the row.
Lane l = 16 * kb + n of a wave:

  * Loads: lane (n, kb) gathers token n of a group straight into VGPRs: latent
    bytes 64r + 16kb (r < 8, 8 x dwordx4) and rope bytes 512 + 16kb, addressed in
    64 bits. One step ahead. A row costs 2048 x 576 B of gathers, and they set
    the kernel's time: the compute of a step hides behind them.
  * QK: S^T = K Q^T with A = K (m = token, from those VGPRs) and B = Q^T
    (n = head), fp8 16x16x32. Q is cast once per row. S^T of a group lands as
    lane (q = kb, n = head) holding tokens 4q + i.
  * V transpose: the PV operand needs lane (dim, kb) to hold 8 tokens of one
    dim, while a load has 16 dims of one token per lane. An fp8 MFMA of the K
    operand with a one-hot B selects 16 of its 32 dims and returns them as
    lane (q, n = dim) holding tokens 4q + i in f32; cvt_pk_fp8_f32 packs them
    back to fp8, exactly. Two such MFMAs per K operand.
  * PV: O^T = V^T P^T, fp8 16x16x32, K = 32 token slots: slot (kb, b < 4) is token
    4kb + b of group A and slot (kb, b >= 4) token 4kb + b - 4 of group B, which
    is where both the packed V^T and the packed P^T of a lane already are.
    P = exp2(s - m) * 240 in fp8.
  * Softmax state (m, l, O) is per wave; the end of the row brings the four
    waves together through LDS: O = sum_w O_w * 2^(m_w - m), same for l.

Masking: an entry < 0 of the row's index list, or one past topk, is masked: it
loads a row of zeros (Z) and gets P = 0. Each wave scans its own entries of the
row once for its last entry >= 0 and skips the steps after it. A row with no
entry >= 0 gives 0. An entry >= 0 is taken as a row of KV without a check: the
caller keeps it below the number of rows.
"""

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir.dialects import llvm
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from aiter.ops.flydsl.kernels.tensor_shim import GTensor, buf_base_i64, ptr_buf_tensor
from aiter.ops.flydsl.kernels.tensor_shim import _to_raw as _raw

KV_LORA_RANK = 512
QK_ROPE_HEAD_DIM = 64
RECORD_BYTES = KV_LORA_RANK + QK_ROPE_HEAD_DIM  # 576
MAX_HEADS = 16

_L = KV_LORA_RANK
_WAVES = 4
_BLOCK_THREADS = _WAVES * 64
_STEP = 128  # tokens of a row per step, 32 per wave
_NACC = 32  # PV accumulators per wave: 16 dims each
_FP8_MAX = 240.0  # e4m3fnuz
_P_SCALE = _FP8_MAX

# LDS: the end-of-row combine only.
_MX_OFF = 0  # [16 heads][4 waves] f32 running max, then [16][4] f32 row sum
_MX_BYTES = 2 * MAX_HEADS * _WAVES * 4
_CB_OFF = _MX_OFF + _MX_BYTES  # [4 waves][8 acc][64 lanes] 4 x f32
_CB_BYTES = _WAVES * 8 * 64 * 16
_LDS_BYTES = _CB_OFF + _CB_BYTES


def _lds_ptr(elem, addr, align):
    return fx.inttoptr(
        fx.PointerType.get(elem, fx.AddressSpace.Shared, align), fx.Int32(addr)
    )


def _lds_load(elem, n, addr, align):
    return Vec(fx.ptr_load(_lds_ptr(elem, addr, align), result_type=T.vec(n, elem)))


def _lds_store(vec, elem, addr, align):
    fx.ptr_store(Vec(vec).ir_value(), _lds_ptr(elem, addr, align))


def _global_i32x4(addr):
    # A plain 64-bit address: a buffer descriptor offset is 32 bits, and the KV
    # pool is larger.
    ptr = fx.inttoptr(
        fx.PointerType.get(T.i32, fx.AddressSpace.Global, 16), fx.Int64(addr)
    )
    return Vec(fx.generic_load(ptr, dtype=fx.Vector[fx.Int32, 4]).ir_value())


def _pair(v, k):
    return Vec(v).shuffle(Vec(v), [2 * k, 2 * k + 1])


def _i64(v2):
    return fx.Int64(Vec(v2).bitcast(fx.Int64)[0])


def _i64_of(lo, hi):
    return _i64(Vec.from_elements([fx.Int32(lo), fx.Int32(hi)], fx.Int32))


def _mfma_fp8(a, b, c):
    """16x16x32 e4m3fnuz MFMA; a, b are 8 fp8 each (i64)."""
    # Raw rocdl op: the operands are register values in layouts that the MMA
    # atom API (tiled fragments) does not describe: K as A, a one-hot B.
    return Vec(
        rocdl.mfma_f32_16x16x32_fp8_fp8(
            T.vec(4, T.f32),
            [
                _raw(fx.Int64(a).ir_value()),
                _raw(fx.Int64(b).ir_value()),
                _raw(Vec(c).ir_value()),
                0,
                0,
                0,
            ],
        )
    )


def _pack_fp8x4(vals):
    """4 f32 -> one i32 of e4m3fnuz (byte i = vals[i])."""
    # Raw rocdl op: FlyDSL 0.5.5 has no typed f32 -> fp8 pack. Each call writes
    # one half of the word and keeps the other, so the first one keeps poison.
    w = rocdl.cvt_pk_fp8_f32(
        T.i32,
        _raw(fx.Float32(vals[0]).ir_value()),
        _raw(fx.Float32(vals[1]).ir_value()),
        llvm.mlir_poison(T.i32),
        False,
    )
    w = rocdl.cvt_pk_fp8_f32(
        T.i32,
        _raw(fx.Float32(vals[2]).ir_value()),
        _raw(fx.Float32(vals[3]).ir_value()),
        w,
        True,
    )
    return fx.Int32(w)


def _fmax(a, b):
    return fx.maxnumf(a, b, fastmath="nnan")


def _fmin(a, b):
    return fx.minnumf(a, b, fastmath="nnan")


def _readfirstlane(v):
    # Raw rocdl op: FlyDSL 0.5.5 has no typed readfirstlane. It marks a
    # wave-uniform value so that it lives in an SGPR.
    return fx.Int32(rocdl.readfirstlane(T.i32, _raw(fx.Int32(v))))


def _xmax(x):
    """Max over the 4 lane groups of a head (lanes l ^ 16, l ^ 32)."""
    x = _fmax(x, fx.Float32(x).shuffle_xor(16, 64))
    return _fmax(x, fx.Float32(x).shuffle_xor(32, 64))


def _xsum(x):
    """Sum over the 4 lane groups of a head, the same bits in each of them."""
    x = x + fx.Float32(x).shuffle_xor(16, 64)
    return x + fx.Float32(x).shuffle_xor(32, 64)


class _BoundedI32(GTensor):
    """GTensor whose buffer descriptor carries the real byte size, so an
    out-of-range read returns 0 instead of touching memory past the end."""

    def __init__(self, memref, nbytes):
        super().__init__(memref, dtype=T.i32, shape=(-1,))
        self.nbytes = nbytes

    def _view(self, elem, unit_elems):
        return ptr_buf_tensor(
            self.base_i64,
            elem,
            unit_elems=unit_elems,
            unit_stride=1,
            num_records_bytes=fx.Int64(self.nbytes),
        )


def _guarded(pred, fn):
    """Run fn() under a runtime predicate (an scf.if around its body)."""

    @flyc.jit
    def _do(_pred=pred, _fn=fn):
        if _pred:
            _fn()

    _do()


def _q_load(q_t, q_row, g, quads):
    """This lane's q values, still bf16: lane (h, g) loads, for MFMA (r, s), q
    dims 64r + 16g + 8s + [0, 8). Returns [r][s] = 4 x i32."""
    return [
        [Vec(q_t.load(q_row + 32 * r + 8 * g + 4 * k, vec_size=4)) for k in range(2)]
        for r in range(quads)
    ]


def _q_f32(raw):
    """_q_load's values as f32 ([r] = 16 values, s-major), clamped to the fp8
    range. Triton's kernels set MODE.FP16_OVFL, under which the pack saturates;
    this kernel runs without it, and the pack of a larger value gives NaN."""
    lo, hi = fx.Float32(-_FP8_MAX), fx.Float32(_FP8_MAX)
    xs = []
    for row in raw:
        vals = []
        for v in row:
            vals += [
                _fmin(_fmax(fx.Float32(x), lo), hi)
                for x in Vec(v.bitcast(fx.BFloat16)).to(fx.Float32)
            ]
        xs.append(vals)
    return xs


def _fp8_pairs(x):
    """16 f32 (s-major) -> [i64 of 8 fp8 for s = 0, 1]."""
    hw = [_pack_fp8x4(x[4 * i : 4 * i + 4]) for i in range(4)]
    return [_i64_of(hw[2 * s], hw[2 * s + 1]) for s in range(2)]


def build_sparse_mla_fp8raw_module(num_heads):
    """Launcher of the kernel for `num_heads` query heads (1..16)."""
    H = num_heads
    if not 1 <= H <= MAX_HEADS:
        raise ValueError(f"num_heads must be in [1, {MAX_HEADS}], got {H}")
    name = f"sparse_mla_fp8raw_gfx942_h{H}_flydsl"

    @fx.struct
    class Smem:
        raw: fx.Array[fx.Uint8, _LDS_BYTES, 16]

    @flyc.kernel(name=name, known_block_size=[_BLOCK_THREADS, 1, 1])
    def sparse_mla_raw_kernel(
        Q: fx.Tensor,
        QR: fx.Tensor,
        KV: fx.Tensor,
        IDX: fx.Tensor,
        Z: fx.Tensor,
        OUT: fx.Tensor,
        stride_q: fx.Int32,
        stride_qh: fx.Int32,
        stride_qr: fx.Int32,
        stride_qrh: fx.Int32,
        stride_o: fx.Int32,
        stride_oh: fx.Int32,
        c_log2: fx.Float32,
        n_q: fx.Int32,
        topk: fx.Int32,
        idx_bytes: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        w = _readfirstlane(tid // 64)
        lane = tid % 64
        n = lane % 16  # loads: token of the group; S / O: head
        kb = lane // 16
        # Blocks go round-robin over the 8 XCDs: give each XCD a contiguous row
        # range, so neighbouring rows, whose top-k sets overlap, share its L2.
        blk = _readfirstlane(fx.Int32(fx.block_idx.x))
        q8 = n_q // 8
        qi = (blk < q8 * 8).select((blk % 8) * q8 + blk // 8, blk)

        q_t = GTensor(Q, dtype=T.i32, shape=(-1,))
        qr_t = GTensor(QR, dtype=T.i32, shape=(-1,))
        kv_base = buf_base_i64(KV)  # i64: the cache may span more than 4 GiB
        z_base = buf_base_i64(Z)  # RECORD_BYTES of zeros
        idx_t = _BoundedI32(IDX, idx_bytes)
        o_t = GTensor(OUT, dtype=T.i32, shape=(-1,))
        lds = fx.SharedAllocator().allocate(Smem).peek()
        base = _readfirstlane(fx.ptrtoint(lds.raw.ptr))

        r_beg = qi * topk
        h_ok = n < H
        # Lanes of heads >= H redo head 0 and store nothing.
        h_safe = h_ok.select(n, fx.Int32(0))
        q_row = (qi * stride_q + h_safe * stride_qh) // 2  # i32 units (bf16 pairs)
        qr_row = (qi * stride_qr + h_safe * stride_qrh) // 2
        z4 = Vec.filled(4, 0.0, fx.Float32)
        neg_inf = fx.Float32(-1.0e30)

        def ld_idx(step, grp):
            """Index entry of this lane's token of (step, group); 0 past the
            buffer end."""
            return fx.Int32(idx_t[r_beg + step * _STEP + w * 32 + grp * 16 + n])

        def tok_ok(step, grp, ix):
            """Whether this lane's token of (step, group), slot ix, is a key."""
            p = step * _STEP + w * 32 + grp * 16 + n
            return (p < topk) & (fx.Int32(ix) >= 0)

        def row_of(ok, ix):
            """Address of this lane's 16 bytes of latent chunk 0 in the row of
            slot ix, or in the row of zeros for a masked token."""
            row = kv_base + fx.Int64(ix) * RECORD_BYTES
            return ok.select(row, z_base) + fx.Int64(16 * kb)

        def ld(row, r):
            """Quad r of a row: latent bytes 64r + 16kb (r < 8) or the rope
            bytes 512 + 16kb (r = 8)."""
            return _global_i32x4(row + fx.Int64(64 * r))

        def pin():
            # Keep the gather where it is written: a step ahead of its use. The
            # scheduler otherwise sinks it to the use, and the wave then waits
            # for memory with nothing else to do (MI325X, 16384 rows: 24% slower
            # without the barriers).
            # Raw rocdl op: FlyDSL 0.5.5 has no typed scheduling barrier.
            rocdl.sched_barrier(0)

        def scan(c, lastp):
            """Pass c over this wave's entries of steps [16c, 16c + 16): lane l
            reads 8 of the 32 entries of step 16c + l // 4. Returns one past the
            last entry >= 0 seen, else lastp."""
            p0 = (c * 16 + lane // 4) * _STEP + w * 32 + (lane % 4) * 8
            for half in range_constexpr(2):
                v = Vec(idx_t.load(r_beg + p0 + 4 * half, vec_size=4))
                for j in range_constexpr(4):
                    pj = p0 + (4 * half + j)
                    lastp = ((pj < topk) & (fx.Int32(v[j]) >= 0)).select(pj + 1, lastp)
            return lastp

        # ---- everything the row starts on, issued before any of it is used:
        # the first two steps' slots, q, the first scan pass, then step 0's rows
        zero = fx.Int32(0)
        ixa0 = ld_idx(zero, 0)
        ixb0 = ld_idx(zero, 1)
        ixa1 = ld_idx(zero + 1, 0)
        ixb1 = ld_idx(zero + 1, 1)
        q_raw = _q_load(q_t, q_row, kb, 8)
        qr_raw = _q_load(qr_t, qr_row, kb, 1)
        lastp = scan(zero, zero)
        oka0 = tok_ok(zero, 0, ixa0)
        okb0 = tok_ok(zero, 1, ixb0)
        rowa0 = row_of(oka0, ixa0)
        rowb0 = row_of(okb0, ixb0)
        kva0 = [ld(rowa0, r) for r in range(9)]
        kvb0 = [ld(rowb0, r) for r in range(9)]
        pin()

        # ---- steps this wave runs: up to its last entry >= 0
        n_scan = (topk + (16 * _STEP - 1)) // (16 * _STEP)
        zero_r = _raw(zero.ir_value())
        scan_init = [_raw(lastp.ir_value()), zero_r]
        for sc_c, sc_st in range(1, n_scan, 1, init=scan_init):
            sc_fin = yield [
                scan(fx.Int32(sc_c), fx.Int32(sc_st[0])),
                fx.Int32(sc_st[1]),
            ]
        lastp = fx.Int32(sc_fin[0])
        for sh in (1, 2, 4, 8, 16, 32):
            o_ = fx.Int32(lastp).shuffle_xor(sh, 64)
            lastp = (o_ > lastp).select(o_, lastp)
        nst = _readfirstlane((lastp + (_STEP - 1)) // _STEP)

        # ---- Q prologue: fp8 with scale = 1, aligned with SGLang's Triton kernels;
        # #9550 has one scale per row and head here (see the module docstring)
        qh = [_fp8_pairs(x) for x in _q_f32(q_raw)]
        qrh = _fp8_pairs(_q_f32(qr_raw)[0])

        # ---- one-hot B operands of the V transpose: column n takes K slot
        # (kb = n // 4, byte n % 4 + 4e), an fp8 1.0 (0x40)
        one = (kb == n // 4).select(fx.Int32(0x40) << ((n % 4) * 8), fx.Int32(0))
        oh = [_i64_of(one, fx.Int32(0)), _i64_of(fx.Int32(0), one)]

        def as_i32(ok):
            return ok.select(fx.Int32(1), fx.Int32(0))

        def lane_ok(ok, j):
            """ok of token 4kb + j of the group, for the softmax lane (kb, head):
            the gather lanes hold one token each (lane % 16)."""
            # Raw rocdl op: each lane reads lane 4kb + j, which the typed shuffles
            # of FlyDSL 0.5.5 (xor, up, down, one lane for all) do not express.
            v = rocdl.ds_bpermute(
                T.i32,
                _raw(fx.Int32((4 * kb + j) * 4).ir_value()),
                _raw(fx.Int32(ok).ir_value()),
            )
            return fx.Int32(v) != 0

        def qk(kv):
            """S^T of one group: lane (q = kb, n = head) holds tokens 4q + i."""
            accb = [z4, z4, z4, z4]
            for rr in range_constexpr(2):
                for s in range_constexpr(2):
                    for b in range_constexpr(4):
                        r = 2 * b + rr
                        accb[b] = _mfma_fp8(_i64(_pair(kv[r], s)), qh[r][s], accb[b])
            accr = z4
            for s in range_constexpr(2):
                accr = _mfma_fp8(_i64(_pair(kv[8], s)), qrh[s], accr)
            return accb, accr

        def qk_sum(accb, accr):
            return [
                (fx.Float32(accb[0][i]) + fx.Float32(accb[1][i]))
                + (fx.Float32(accb[2][i]) + fx.Float32(accb[3][i]))
                + fx.Float32(accr[i])
                for i in range(4)
            ]

        def ext_mfma(kv, k):
            """V^T slice k = 4r + 2s + e of one group in f32: lane (q, n) holds
            tokens 4q + i of dim 64r + 16(n // 4) + 8s + 4e + n % 4."""
            r, s, e_ = k // 4, (k // 2) % 2, k % 2
            return _mfma_fp8(_i64(_pair(kv[r], s)), oh[e_], z4)

        def pack(c):
            return _pack_fp8x4([fx.Float32(c[i]) for i in range(4)])

        def step(i, m_old, l_old, o, kva, kvb, ixa, ixb, oka, okb):
            """Step i on its rows kva / kvb, whose tokens are keys where oka /
            okb say so. ixa / ixb are the slots of step i + 1: each quad of its
            rows is gathered into the registers of the quad that step i has
            just finished with."""
            # ---- group A: QK, then its V^T
            oka2 = tok_ok(i + 1, 0, ixa)
            rowa = row_of(oka2, ixa)
            acca, accra = qk(kva)
            kva2 = [None] * 9
            kva2[8] = ld(rowa, 8)
            pin()
            exta = []
            for r in range_constexpr(8):
                cs = [ext_mfma(kva, 4 * r + j) for j in range(4)]
                exta += [pack(c) for c in cs]
                kva2[r] = ld(rowa, r)
                pin()
            ixa2 = ld_idx(i + 2, 0)
            sa = qk_sum(acca, accra)

            # ---- group B: QK
            okb2 = tok_ok(i + 1, 1, ixb)
            rowb = row_of(okb2, ixb)
            accb_, accrb = qk(kvb)
            kvb2 = [None] * 9
            kvb2[8] = ld(rowb, 8)
            pin()
            sb = qk_sum(accb_, accrb)

            # ---- online softmax over this lane's 8 tokens
            xv = []
            tmax = neg_inf
            for ok, sv in ((oka, sa), (okb, sb)):
                for j in range_constexpr(4):
                    x = lane_ok(ok, j).select(sv[j] * c_log2, neg_inf)
                    xv.append(x)
                    tmax = _fmax(tmax, x)
            tmax = _xmax(tmax)
            m_new = _fmax(m_old, tmax)
            alpha = (m_old - m_new).exp2(fastmath="afn")
            # all masked so far: exp2(-1e30 + 1e20) = 0
            m_cl = _fmax(m_new, fx.Float32(-1.0e20))
            pv_ = [(x - m_cl).exp2(fastmath="afn") for x in xv]
            l_new = l_old * alpha + (
                ((pv_[0] + pv_[1]) + (pv_[2] + pv_[3]))
                + ((pv_[4] + pv_[5]) + (pv_[6] + pv_[7]))
            )
            p64 = _i64_of(
                _pack_fp8x4([p * _P_SCALE for p in pv_[:4]]),
                _pack_fp8x4([p * _P_SCALE for p in pv_[4:]]),
            )
            o = [
                Vec.from_elements(
                    [fx.Float32(Vec(o[k])[j]) * alpha for j in range(4)], fx.Float32
                )
                for k in range(_NACC)
            ]

            # ---- group B: its V^T, and PV of both groups
            for r in range_constexpr(8):
                cs = [ext_mfma(kvb, 4 * r + j) for j in range(4)]
                for j in range_constexpr(4):
                    k = 4 * r + j
                    o[k] = _mfma_fp8(_i64_of(exta[k], pack(cs[j])), p64, o[k])
                kvb2[r] = ld(rowb, r)
                pin()
            ixb2 = ld_idx(i + 2, 1)
            return m_new, l_new, o, kva2, kvb2, ixa2, ixb2, as_i32(oka2), as_i32(okb2)

        init = [_raw(neg_inf.ir_value()), _raw(fx.Float32(0.0).ir_value())]
        init += [_raw(z4.ir_value()) for _ in range(_NACC)]
        init += [_raw(Vec(x).ir_value()) for x in kva0]
        init += [_raw(Vec(x).ir_value()) for x in kvb0]
        init += [_raw(fx.Int32(x).ir_value()) for x in (ixa1, ixb1)]
        init += [_raw(as_i32(x).ir_value()) for x in (oka0, okb0)]
        for it, st in range(0, nst, 1, init=init):
            o = [Vec(st[2 + k]) for k in range(_NACC)]
            kva = [Vec(st[2 + _NACC + r]) for r in range(9)]
            kvb = [Vec(st[2 + _NACC + 9 + r]) for r in range(9)]
            ixa = fx.Int32(st[2 + _NACC + 18])
            ixb = fx.Int32(st[2 + _NACC + 19])
            oka = fx.Int32(st[2 + _NACC + 20])
            okb = fx.Int32(st[2 + _NACC + 21])
            m, l_run, o, kva, kvb, ixa, ixb, oka, okb = step(
                fx.Int32(it),
                fx.Float32(st[0]),
                fx.Float32(st[1]),
                o,
                kva,
                kvb,
                ixa,
                ixb,
                oka,
                okb,
            )
            fin = yield [m, l_run] + o + kva + kvb + [ixa, ixb, oka, okb]

        # ---- end of row: bring the four waves together
        # Raw rocdl op (and the lgkmcnt waits below), FlyDSL 0.5.5 has no typed
        # wait: the gathers issued for a step that does not run, and the LDS
        # stores, must land before the barriers.
        rocdl.s_waitcnt(vmcnt=0)
        m_w = fx.Float32(fin[0])
        l_w = _xsum(fx.Float32(fin[1]))
        mx_wr = base + _MX_OFF + (n * 4 + w) * 4

        def _st_ml():
            _lds_store(Vec.from_elements([m_w], fx.Float32), T.f32, mx_wr, 4)
            _lds_store(
                Vec.from_elements([l_w], fx.Float32), T.f32, mx_wr + MAX_HEADS * 16, 4
            )

        # The four kb lanes of a head hold the same m and l: one of them stores.
        _guarded(kb == 0, _st_ml)
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        mv = _lds_load(T.f32, 4, base + _MX_OFF + n * 16, 16)
        lv = _lds_load(T.f32, 4, base + _MX_OFF + MAX_HEADS * 16 + n * 16, 16)
        m_fin = _fmax(
            _fmax(fx.Float32(mv[0]), fx.Float32(mv[1])),
            _fmax(fx.Float32(mv[2]), fx.Float32(mv[3])),
        )
        m_ref = _fmax(m_fin, fx.Float32(-1.0e20))
        l_tot = fx.Float32(0.0)
        for j in range_constexpr(4):
            l_tot = l_tot + fx.Float32(lv[j]) * (fx.Float32(mv[j]) - m_ref).exp2(
                fastmath="afn"
            )
        has_l = l_tot > fx.Float32(0.0)
        inv_l = has_l.select(
            fx.Float32(1.0) / (l_tot * fx.Float32(_P_SCALE)), fx.Float32(0.0)
        )
        f_w = (m_w - m_ref).exp2(fastmath="afn") * inv_l

        o_fin = [Vec(fin[2 + k]) for k in range(_NACC)]
        cb_wr = base + _CB_OFF + (w * 8 * 64 + lane) * 16
        for c in range_constexpr(4):
            for k8 in range_constexpr(8):
                ov = o_fin[8 * c + k8]
                sc = Vec.from_elements(
                    [fx.Float32(ov[j]) * f_w for j in range(4)], fx.Float32
                )
                _lds_store(sc, T.f32, cb_wr + k8 * 64 * 16, 16)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            # wave w finishes accumulators 2w, 2w + 1 of this round: one (r, s),
            # e = 0, 1, i.e. dims 64r + 16kb + 8s + [0, 8) of head n
            sums = []
            for e_ in range_constexpr(2):
                acc = [fx.Float32(0.0)] * 4
                for ww in range_constexpr(4):
                    rd = base + _CB_OFF + ((ww * 8 + 0) * 64 + lane) * 16
                    v = _lds_load(T.f32, 4, rd + (w * 2 + e_) * 64 * 16, 16)
                    acc = [acc[j] + fx.Float32(v[j]) for j in range(4)]
                sums += acc
            k0 = 8 * c  # + 2w: r = (k0 + 2w) // 4, s = ((k0 + 2w) // 2) % 2
            rs = fx.Int32(k0 // 2) + w  # 2r + s
            dim0 = (rs // 2) * 64 + (rs % 2) * 8 + 16 * kb
            bf = Vec.from_elements(sums, fx.Float32).to(fx.BFloat16)
            val = bf.bitcast(fx.Int32)
            o_off = (qi * stride_o + h_safe * stride_oh + dim0) // 2

            def _st(_v=val, _off=o_off):
                o_t.store(_off, _v, vec_size=4)

            _guarded(h_ok, _st)
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()

    @flyc.jit
    def launch_sparse_mla_raw(
        Q,
        QR,
        KV,
        IDX,
        Z,
        OUT,
        n_q,
        stride_q,
        stride_qh,
        stride_qr,
        stride_qrh,
        stride_o,
        stride_oh,
        c_log2,
        topk,
        idx_bytes,
        stream: fx.Stream = fx.Stream(None),  # noqa: B008
    ):
        sparse_mla_raw_kernel(
            Q,
            QR,
            KV,
            IDX,
            Z,
            OUT,
            stride_q,
            stride_qh,
            stride_qr,
            stride_qrh,
            stride_o,
            stride_oh,
            c_log2,
            n_q,
            topk,
            idx_bytes,
        ).launch(
            grid=(fx.Int64(n_q), 1, 1), block=(_BLOCK_THREADS, 1, 1), stream=stream
        )

    launch_sparse_mla_raw.compile_hints = {"waves_per_eu": 1, "fast_fp_math": False}
    return launch_sparse_mla_raw
