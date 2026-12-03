# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""large_M's landing combine (LargeMRuntime ``combine`` "store" and "sdma"), an experiment next to the default
BF16 atomics: Down stores every route's BF16 row instead of adding it into the source rank's out, the row lands in
the source rank's landing buffer, and the source rank sums each token's rows once all of them have landed.
docs/mega_moe_gfx942_sdma_combine/mega_moe_gfx942_sdma_combine.zh.md has the design and what was (not) measured.

Landing buffer `land` [Tcap * topk, H] bf16 (symmetric): a rank's routes sorted by global expert, route r at
cs[expert] + route_idx[r] (cs: the rank's routes to lower experts; route_idx: ep_prep's number of the route among
the rank's routes to its expert). A rank's rows of one expert sit in the destination's sorted rows in route_idx
order (comm._mega_row), and the destination's sorted blocks go in expert order, so the rows that any run of
consecutive sorted blocks returns to one source are one contiguous range of that source's landing buffer.

  "store"  Down stores each row straight into the source's landing buffer (P2P, written through).
  "sdma"   Down stores the rows of source s into this rank's send buffer, at the same order as in s's landing
           buffer. The mega kernel's queues ship them unit by unit (`ship_blocks` consecutive sorted blocks of a
           queue): the workgroup whose Down task completes a unit posts one MORI SDMA put per source, so the copy
           engines carry the rows while the CUs go on with the next blocks. Sources whose rows do not fit the send
           buffer (`send_rows`; segments are handed out in rank order) take the "store" way for that call, the
           rows of this rank's own tokens are stored into its own landing buffer, and so are, into their
           sources', the rows of every unit that reaches into a queue's last `tail_blocks` blocks (no GateUp
           runs under the Down of a queue's last blocks: SDMA would carry their rows after all compute).

The puts are remote-signalled: each bumps the destination's MORI signal slot of (sender, queue). Signal slots count
from the communicator's creation, so every rank keeps the puts it ever posted per (peer, queue) (`sent`), publishes
them when its mega kernel is done, waits until its own slots have reached its peers' numbers, and then tells every
rank so and waits for all of them (sdma_finish): when a rank's call returns, its own puts have landed too.

Table (int64 [64], the mega kernel's pOutTable in these modes):
  [0, NPES)            per call: address of landing position 0 of each source's rows as Down stores them (this rank's
                       landing buffer, the source's landing buffer as mapped here, or the source's segment of the
                       send buffer minus the first landing position the source's rows take here)
  [T_VIA, + NPES)      per call: 1 where the source's rows go through the send buffer and SDMA
  [T_PEER, + NPES)     every rank's landing buffer as mapped here (the direct entries: a Down task that does not
                       ship reads its row bases here)
  T_DC .. T_LOCK       MORI device communicator, cs, route_idx, state, sent, send buffer, locks (addresses; 0:
                       unused)
State (int32, local): [b] Down tasks done of the shipping unit whose first sorted block is b.
Locks (int32, SdmaQueues'): [q * LOCK_STRIDE] lock of SDMA queue q (one poster at a time, whichever layer posts).
Totals (int32, symmetric): [s * MAX_QUEUES + q] the puts rank s ever posted here on queue q, then
[TOTALS_RECEIVED + s] the epoch of the last call whose rows rank s has all received.
"""

import functools
import os
from typing import ClassVar

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.typing import T
from flydsl.expr.typing import Vector as Vec

from ...tensor_shim import _run_compiled, current_stream_arg, ptr_arg
from ..atomic import _atomic_add_at, _atomic_load_at, _inv_l1, _ptr_i32
from ..host import launcher
from ..hw import CM_SYS, _sleep
from ..hw import _u as _uniform
from ..mem import _pointer
from .comm import (
    _addr,
    _fence_system,
    _lds_add,
    _lds_base,
    _lds_load,
    _lds_ptr,
    _lds_store,
    _load,
    _load_i64,
    _signal_and_wait,
    _store,
    _sync_threads,
    layout,
)
from .gateup import OOB_OFFSET, SORT_BLOCK_M, TOKEN_MASK
from .util import _load_i32, _rsrc_of, buffer_rsrc_at, buffer_store, pack_bf16x2_rne

COMBINES = ("atomic", "store", "sdma")
TABLE_ENTRIES = 64
T_VIA, T_PEER = 8, 16
T_DC, T_CS, T_IDX, T_STATE, T_SENT, T_SEND, T_LOCK = 24, 25, 26, 27, 28, 29, 30
# MORI builds at most 8 SDMA queues per peer; the mega kernel has 8 task queues.
MAX_QUEUES = 8
LOCK_STRIDE = 16
# Per rank s in the symmetric totals buffer: MAX_QUEUES put counts, then (from here on) one "received" epoch.
TOTALS_RECEIVED = 8 * MAX_QUEUES
PLAN_THREADS = 1024
# The mega kernel's workgroup, and the LDS words (after its ticket slots) a shipping workgroup uses: whether it
# closes the unit, then each source's first landing position and row count in the unit.
MEGA_THREADS = 512
LDS_CLOSING, LDS_FIRST = 3, 4


def settings():
    """The experiment's knobs, from the environment:
    AITER_MEGA_GFX942_SDMA_SHIP_BLOCKS  sorted blocks per shipping unit (a power of two from 2 on; default 2: about
                                        0.6 MiB per put on DeepSeek-V4.1-Flash's layer with even routing over 8 ranks)
    AITER_MEGA_GFX942_SDMA_TAIL_BLOCKS  a queue's last blocks whose rows Down stores straight into the sources'
                                        landing buffers, with every unit that reaches into them (default: the
                                        blocks whose Down runs after the queue's last GateUp; 0: every unit ships)
    AITER_MEGA_GFX942_SDMA_SEND_SLACK   send buffer rows, in units of Tcap * topk (default 2; world_size - 1 holds
                                        the worst case, so no source ever falls back to "store")
    AITER_MEGA_GFX942_SDMA_QUEUES       MORI SDMA queues per peer (1, 2, 4 or 8; default 2, MORI's own default: the
                                        mega kernel's 8 task queues share them, queue q posting on SDMA queue
                                        q % queues)
    """
    tail = os.environ.get("AITER_MEGA_GFX942_SDMA_TAIL_BLOCKS")
    return {
        "ship_blocks": int(os.environ.get("AITER_MEGA_GFX942_SDMA_SHIP_BLOCKS", "2")),
        "tail_blocks": None if tail is None else int(tail),
        "send_slack": float(os.environ.get("AITER_MEGA_GFX942_SDMA_SEND_SLACK", "2")),
        "queues": int(os.environ.get("AITER_MEGA_GFX942_SDMA_QUEUES", "2")),
    }


def land_bits(tcap, topk):
    """Bits of a landing position (a rank's routes)."""
    return max((tcap * topk - 1).bit_length(), 1)


def check(
    *,
    world_size,
    model_dim,
    topk,
    max_tok_per_rank,
    combine,
    ship_blocks,
    tail_blocks,
    queues,
):
    """Refuse what the landing combine cannot address (before any allocation)."""
    if combine not in COMBINES:
        raise ValueError(f"combine={combine!r}: one of {COMBINES}")
    if combine == "atomic":
        return
    tcap = 1 << max(int(max_tok_per_rank - 1).bit_length(), 1)
    bits = land_bits(tcap, topk)
    if world_size << bits > TOKEN_MASK:
        raise ValueError(
            f"max_tok_per_rank={max_tok_per_rank}: a landing position of {bits} bits and the rank do not fit a "
            "sorted ID's 24 bits"
        )
    if tcap * topk * model_dim * 2 >= 1 << 32:
        raise ValueError(
            f"max_tok_per_rank={max_tok_per_rank}: the landing buffer reaches 4 GiB (Down's u32 row offsets)"
        )
    if combine == "sdma":
        if ship_blocks < 2 or ship_blocks & (ship_blocks - 1):
            raise ValueError(f"ship_blocks={ship_blocks}: a power of two from 2 on")
        if tail_blocks < 0:
            raise ValueError(f"tail_blocks={tail_blocks}: expected >= 0")
        if queues not in (1, 2, 4, 8):
            raise ValueError(f"queues={queues}: 1, 2, 4 or 8")


# ---- device side ----------------------------------------------------------------------------------------------------


def _store_i64(addr, value):
    fx.generic_store(_pointer(addr, fx.Int64, 8), fx.Int64(value))


def _lds_min(lds, index, value):
    """LDS fetch-min (signed)."""
    return fx.atomic_min(_lds_ptr(lds, index), fx.Int32(value), syncscope="workgroup")


def _sdma_externs(bitcode):
    """MORI's device functions the kernels link (the two aiter's SdmaComm users link): a remote-signalled put on
    raw addresses, and the address of this rank's signal slot of (sender, queue)."""
    from flydsl.compiler.extern_link import link_extern
    from flydsl.expr.extern import ffi

    put = link_extern(
        ffi(
            "cco_sdma_put_ptr_rsig__thread",
            ["uint64", "int32", "uint64", "uint64", "uint64", "int32"],
            "int32",
        ),
        bitcode_path=bitcode,
    )
    slot = link_extern(
        ffi("cco_sdma_signal_slot", ["uint64", "int32", "int32"], "uint64"),
        bitcode_path=bitcode,
    )
    return put, slot


def route_position_rsrcs(table_rsrc, e_global, num_routes):
    """The (cs, route_idx) buffer resources of this rank's routes, from the table (wave uniform)."""

    def entry(index):
        lo = fx.Uint32(_uniform(_load_i32(table_rsrc, index * 8)))
        hi = fx.Uint32(_uniform(_load_i32(table_rsrc, index * 8 + 4)))
        return (fx.Uint64(hi) << 32) | fx.Uint64(lo)

    return (
        buffer_rsrc_at(entry(T_CS), e_global * 4),
        buffer_rsrc_at(entry(T_IDX), num_routes * 4),
    )


def route_position(rsrcs, expert, route, ok):
    """Landing position of this rank's `route` to global `expert` (0 unless ok): cs[expert] + route_idx[route]."""
    oob = fx.Int32(OOB_OFFSET)
    return _load_i32(rsrcs[0], ok.select(expert * 4, oob)) + _load_i32(
        rsrcs[1], ok.select(route * 4, oob)
    )


@functools.cache
def ship_emitter(
    *, npes, queues, hidden_dim, topk, land_shift, ship_blocks, down_tiles, bitcode
):
    """Shipping of a queue's finished Down rows, for use inside the mega kernel (512-thread workgroups).

    emit(active, lds, lane0_add, pTable, pDownIds, num_blocks, me, queue, first_block, n_blocks, tid) runs after a
    Down task of the shipping unit [first_block, first_block + n_blocks) (sorted blocks) of task queue `queue`: if
    `active` (workgroup uniform: the unit ships), it counts the task, and the workgroup that counts the unit's last
    one posts the unit's rows to their sources. lds: the i32 address of the workgroup's LDS words (LDS_CLOSING ..
    are free between two tasks); lane0_add(addr, value): the mega kernel's atomic add by lane 0.
    """
    put, _ = _sdma_externs(bitcode)
    row_bytes = hidden_dim * 2
    bound = npes << land_shift
    position_mask = (1 << land_shift) - 1
    passes = ship_blocks * SORT_BLOCK_M // MEGA_THREADS
    assert passes >= 1 and passes * MEGA_THREADS == ship_blocks * SORT_BLOCK_M
    assert queues in (1, 2, 4, 8) and 2 * npes + LDS_FIRST <= 64

    @flyc.jit
    def ship(
        lds,
        lane0_add,
        pTable,
        pDownIds,
        num_blocks,
        me,
        queue,
        first_block,
        n_blocks,
        tid,
    ):
        lane = tid % 64
        wave = _uniform(tid // 64)
        table = fx.Int64(fx.ptrtoint(pTable))
        state = _load_i64(table + T_STATE * 8)
        # Every wave's Down rows are written through (sc0 sc1) before the task counts: the copy engine reads memory.
        rocdl.s_waitcnt(vmcnt=0)
        gpu.barrier()
        if wave == 0:
            done = _uniform(lane0_add(state + fx.Int64(first_block) * 4, 1))
            last = done == n_blocks * down_tiles - 1
            _lds_store(lds, LDS_CLOSING, last.select(fx.Int32(1), fx.Int32(0)))
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        closing = _uniform(_lds_load(lds, LDS_CLOSING))
        rocdl.s_waitcnt(lgkmcnt=0)
        gpu.barrier()
        if closing != 0:
            # Each source's rows of the unit are one range of landing positions: its lowest position and its row
            # count, from the unit's sorted IDs (all written: every block's Down ran).
            # As in the mega kernel, only wave-uniform branches stand next to a barrier (a lane-divergent one lets
            # LLVM move it): wave 0 holds lanes 0 .. 2 npes - 1, and the scan below selects its operands.
            if wave == 0:
                _inv_l1()
                if lane < 2 * npes:
                    _lds_store(
                        lds,
                        LDS_FIRST + lane,
                        (lane < npes).select(fx.Int32(0x7FFFFFFF), fx.Int32(0)),
                    )
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            ids_rsrc = _rsrc_of(pDownIds, num_blocks * (SORT_BLOCK_M * 4))
            rows = n_blocks * SORT_BLOCK_M
            for k in range_constexpr(passes):
                row = tid + k * MEGA_THREADS
                fused = _load_i32(
                    ids_rsrc,
                    (row < rows).select(
                        (first_block * SORT_BLOCK_M + row) * 4, fx.Int32(OOB_OFFSET)
                    ),
                )
                position = fused & TOKEN_MASK
                ok = (row < rows) & (position < bound) & (((fused >> 24) & 255) < topk)
                # Rows that are no route (padding, past the unit) leave source 0's range as it is.
                source = ok.select(position >> land_shift, fx.Int32(0))
                _lds_min(
                    lds,
                    LDS_FIRST + source,
                    ok.select(position & position_mask, fx.Int32(0x7FFFFFFF)),
                )
                _lds_add(
                    lds, LDS_FIRST + npes + source, ok.select(fx.Int32(1), fx.Int32(0))
                )
            rocdl.s_waitcnt(lgkmcnt=0)
            gpu.barrier()
            if wave == 0:
                # One poster at a time per SDMA queue (aiter's SdmaComm users post in turn: MORI was seen to lose
                # the remote signals of concurrent puts on one queue). Lane 0 holds the lock while lanes
                # 0 .. npes - 1 post, lane p to rank p.
                qid = queue & (queues - 1)
                lock = _ptr_i32(
                    _load_i64(table + T_LOCK * 8) + fx.Int64(qid * LOCK_STRIDE) * 4
                )
                if lane == 0:
                    held = fx.atomic_xchg(lock, fx.Int32(1), syncscope="agent-one-as")
                    while held != 0:
                        _sleep(1)
                        held = fx.atomic_xchg(
                            lock, fx.Int32(1), syncscope="agent-one-as"
                        )
                if lane < npes:
                    first = _lds_load(lds, LDS_FIRST + lane)
                    count = _lds_load(lds, LDS_FIRST + npes + lane)
                    via = _load_i64(table + fx.Int64(T_VIA + lane) * 8)
                    if (count > 0) & (via != 0):
                        offset = fx.Int64(first) * row_bytes
                        put(
                            _load_i64(table + T_DC * 8),
                            lane,
                            _load_i64(table + fx.Int64(T_PEER + lane) * 8) + offset,
                            _load_i64(table + fx.Int64(lane) * 8) + offset,
                            fx.Int64(count) * row_bytes,
                            qid,
                        )
                        sent = _load_i64(table + T_SENT * 8)
                        _atomic_add_at(
                            sent + fx.Int64(lane * queues + qid) * 4, 1, "agent-one-as"
                        )
                if lane == 0:
                    fx.atomic_xchg(lock, fx.Int32(0), syncscope="agent-one-as")

    @flyc.jit
    def emit(
        active,
        lds,
        lane0_add,
        pTable,
        pDownIds,
        num_blocks,
        me,
        queue,
        first_block,
        n_blocks,
        tid,
    ):
        if active:
            ship(
                lds,
                lane0_add,
                pTable,
                pDownIds,
                num_blocks,
                me,
                queue,
                first_block,
                n_blocks,
                tid,
            )

    return emit


def _compile_plan(E_LOCAL, NPES, hidden_dim):
    """After ep_prep (every rank's count row is in ws), one workgroup: cs [E_GLOBAL], this rank's routes to lower
    global experts; the table's per-call entries; the state reset.
    send_rows: rows of the send buffer (0: every source's rows are stored into its landing buffer).
    """
    E_GLOBAL = NPES * E_LOCAL
    COUNTS = NPES * E_GLOBAL
    PASSES = (COUNTS + PLAN_THREADS - 1) // PLAN_THREADS
    # LDS: this rank's count row, then per source the rows it gets back from this rank and the rows it gets back
    # from lower ranks (its first landing position here).
    MINE, TO_ME, BEFORE = 0, E_GLOBAL, E_GLOBAL + NPES
    row_bytes = hidden_dim * 2
    assert E_GLOBAL <= PLAN_THREADS

    @fx.struct
    class Shared:
        words: fx.Array[fx.Int32, E_GLOBAL + 2 * NPES, 16]

    @flyc.kernel(known_block_size=[PLAN_THREADS, 1, 1])
    def plan_kernel(
        pWs: fx.Pointer,
        pCs: fx.Pointer,
        pTable: fx.Pointer,
        pState: fx.Pointer,
        me: fx.Int32,
        send_rows: fx.Int32,
        blocks: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lds = _lds_base(fx.SharedAllocator().allocate(Shared).peek())
        if tid < 2 * NPES:
            _lds_store(lds, TO_ME + tid, 0)
        _sync_threads()
        for j in range_constexpr(PASSES):
            i = tid + j * PLAN_THREADS
            if i < COUNTS:
                count = _load(_addr(pWs, i))
                source = i // E_GLOBAL
                expert = i - source * E_GLOBAL
                dest = expert // E_LOCAL
                if source == me:
                    _lds_store(lds, MINE + expert, count)
                if dest == me:
                    _lds_add(lds, TO_ME + source, count)
                if dest < me:
                    _lds_add(lds, BEFORE + source, count)
        _sync_threads()
        if tid < E_GLOBAL:
            lower = fx.Int32(0)
            for k in range(tid):
                lower = lower + _lds_load(lds, MINE + fx.Int32(k))
            _store(_addr(pCs, tid), lower)
        if tid < NPES:
            # Send buffer segments in rank order, to the sources whose rows still fit.
            used = fx.Int32(0)
            first = fx.Int32(0)
            via = fx.Int32(0)
            for source in range_constexpr(NPES):
                rows = _lds_load(lds, TO_ME + source)
                takes = (me != source) & (rows > 0) & (used + rows <= send_rows)
                first = (tid == source).select(used, first)
                via = ((tid == source) & takes).select(fx.Int32(1), via)
                used = used + takes.select(rows, fx.Int32(0))
            segment = (
                _load_i64(_addr(pTable, T_SEND, 8))
                + (fx.Int64(first) - fx.Int64(_lds_load(lds, BEFORE + tid))) * row_bytes
            )
            direct = _load_i64(_addr(pTable, T_PEER + tid, 8))
            _store_i64(_addr(pTable, tid, 8), (via != 0).select(segment, direct))
            _store_i64(_addr(pTable, T_VIA + tid, 8), via)
        for b in range(tid, blocks, PLAN_THREADS):
            _store(_addr(pState, fx.Int32(b)), 0)

    @flyc.jit
    def launch(
        pWs: fx.Pointer,
        pCs: fx.Pointer,
        pTable: fx.Pointer,
        pState: fx.Pointer,
        me: fx.Int32,
        send_rows: fx.Int32,
        blocks: fx.Int32,
        stream: fx.Stream,
    ):
        plan_kernel(pWs, pCs, pTable, pState, me, send_rows, blocks).launch(
            grid=(1, 1, 1), block=(PLAN_THREADS, 1, 1), stream=stream
        )

    return launch


def _compile_finish(E_LOCAL, NPES, queues, bitcode):
    """ep_finish for "sdma" (after the mega kernel, same stream): send every rank the number of puts this rank ever
    posted to it per queue (`totals`, symmetric: row s written by rank s), tell it this rank is done and wait for
    all ranks (comm's combine flags), then wait until MORI's signal slots of (peer, queue) reach the peers'
    numbers: all of this rank's rows have landed. Then tell every rank so and wait for all of them (totals'
    "received" epochs): this rank's own puts have landed as well, so nothing of the call is in flight when it
    returns. Stores the call's epoch as ep_finish does."""
    FFLAG = layout(E_LOCAL, NPES)["FFLAG"]
    _, slot_of = _sdma_externs(bitcode)
    assert NPES * queues <= 64

    @flyc.kernel(known_block_size=[64, 1, 1])
    def finish_kernel(
        pWs: fx.Pointer,
        pWsPeers: fx.Pointer,
        pEpoch: fx.Pointer,
        pTotals: fx.Pointer,
        pTotalsPeers: fx.Pointer,
        pSent: fx.Pointer,
        pTable: fx.Pointer,
        me: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        # One wave: every lane reads the epoch before lane 0 stores the next one.
        epoch = _load(_addr(pEpoch, 0)) + 1
        peer = tid // queues
        queue = tid - peer * queues
        if tid < NPES * queues:
            _store(
                _load_i64(_addr(pTotalsPeers, peer, 8))
                + fx.Int64(me * MAX_QUEUES + queue) * 4,
                _atomic_load_at(_addr(pSent, tid), "agent-one-as"),
                "monotonic",
            )
        _fence_system()
        if tid < NPES:
            _signal_and_wait(pWsPeers, pWs, FFLAG, me, epoch, tid)
        if (tid < NPES * queues) & (peer != me):
            want = _load(_addr(pTotals, peer * MAX_QUEUES + queue), "acquire")
            slot = fx.Int64(slot_of(_load_i64(_addr(pTable, T_DC, 8)), peer, queue))
            # The slot's low half, in serial-number order (a slot counts every put since the communicator's creation).
            seen = _atomic_load_at(slot, "one-as")
            while (seen - want) < 0:
                _sleep(2)
                seen = _atomic_load_at(slot, "one-as")
        if tid < NPES:
            _signal_and_wait(pTotalsPeers, pTotals, TOTALS_RECEIVED, me, epoch, tid)
        if tid == 0:
            _store(_addr(pEpoch, 0), epoch)

    @flyc.jit
    def launch(
        pWs: fx.Pointer,
        pWsPeers: fx.Pointer,
        pEpoch: fx.Pointer,
        pTotals: fx.Pointer,
        pTotalsPeers: fx.Pointer,
        pSent: fx.Pointer,
        pTable: fx.Pointer,
        me: fx.Int32,
        stream: fx.Stream,
    ):
        finish_kernel(
            pWs, pWsPeers, pEpoch, pTotals, pTotalsPeers, pSent, pTable, me
        ).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _compile_signals(NPES, queues, bitcode):
    """out [NPES * queues] int32 <- this rank's signal slots (low halves): the puts each (sender, queue) landed."""
    _, slot_of = _sdma_externs(bitcode)

    @flyc.kernel(known_block_size=[64, 1, 1])
    def signals_kernel(pOut: fx.Pointer, dc: fx.Int64):
        tid = fx.Int32(fx.thread_idx.x)
        if tid < NPES * queues:
            peer = tid // queues
            slot = fx.Int64(slot_of(dc, peer, tid - peer * queues))
            _store(_addr(pOut, tid), _atomic_load_at(slot, "one-as"))

    @flyc.jit
    def launch(pOut: fx.Pointer, dc: fx.Int64, stream: fx.Stream):
        signals_kernel(pOut, dc).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch


def _compile_reduce(hidden_dim, topk, e_global):
    """out [T, H] bf16 <- each token's landed rows, summed in FP32 in slot order and rounded to nearest even once.
    A workgroup per token, a thread per 8 columns. Slots without a route (expert id outside [0, e_global)) add
    nothing, so a row without a route comes out as zeros."""
    H = hidden_dim
    threads = H // 8
    assert H % 512 == 0 and threads <= 1024

    @flyc.kernel(known_block_size=[threads, 1, 1])
    def reduce_kernel(
        pIds: fx.Pointer,
        pRouteIdx: fx.Pointer,
        pCs: fx.Pointer,
        pLand: fx.Pointer,
        pOut: fx.Pointer,
        num_tokens: fx.Int32,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        token = fx.Int32(fx.block_idx.x)
        ids_rsrc = _rsrc_of(pIds, num_tokens * (topk * 4))
        idx_rsrc = _rsrc_of(pRouteIdx, num_tokens * (topk * 4))
        cs_rsrc = _rsrc_of(pCs, e_global * 4)
        land = fx.Int64(fx.ptrtoint(pLand))
        # Every slot's landing position first, then the rows' loads back to back.
        rows = []
        for slot in range_constexpr(topk):
            route = token * topk + slot
            expert = _uniform(_load_i32(ids_rsrc, route * 4))
            ok = (expert >= 0) & (expert < e_global)
            position = _uniform(
                _load_i32(cs_rsrc, ok.select(expert * 4, fx.Int32(OOB_OFFSET)))
            ) + _uniform(_load_i32(idx_rsrc, route * 4))
            rows.append((ok, position))
        loads = []
        for ok, position in rows:
            # A descriptor per row (the buffer may pass 2 GiB), empty for a slot without a route: its loads are 0.
            row = buffer_rsrc_at(
                land + fx.Int64(position) * (H * 2),
                ok.select(fx.Int32(H * 2), fx.Int32(0)),
            )
            # Raw buffer load: util.buffer_load sets no cache bits, and these rows were written by the peers' CUs
            # and copy engines, not through this GPU's caches (sc0 sc1: read past them).
            loads.append(
                fx.rocdl.raw_ptr_buffer_load(
                    T.i32x4,
                    row,
                    (tid * 16).ir_value(),
                    fx.Int32(0).ir_value(),
                    aux=CM_SYS,
                )
            )
        total = [fx.Float32(0.0) for _ in range(8)]
        for words in loads:
            for i in range_constexpr(4):
                word = fx.Int32(Vec(words)[i])
                total[2 * i] = total[2 * i] + (word << 16).bitcast(fx.Float32)
                total[2 * i + 1] = total[2 * i + 1] + (word & -65536).bitcast(
                    fx.Float32
                )
        packed = pack_bf16x2_rne(total[:4]) + pack_bf16x2_rne(total[4:])
        buffer_store(
            Vec.from_elements(packed, fx.Int32).ir_value(),
            _rsrc_of(pOut, num_tokens * (H * 2)),
            token * (H * 2) + tid * 16,
        )

    @flyc.jit
    def launch(
        pIds: fx.Pointer,
        pRouteIdx: fx.Pointer,
        pCs: fx.Pointer,
        pLand: fx.Pointer,
        pOut: fx.Pointer,
        num_tokens: fx.Int32,
        stream: fx.Stream,
    ):
        reduce_kernel(pIds, pRouteIdx, pCs, pLand, pOut, num_tokens).launch(
            grid=(num_tokens, 1, 1), block=(threads, 1, 1), stream=stream
        )

    return launch


# ---- host side ------------------------------------------------------------------------------------------------------


def _ptr(tensor):
    return ptr_arg(tensor, fx.Int32)


class SdmaQueues:
    """MORI's SDMA queues between the EP ranks of this process's torch.distributed world: a MORI CCO communicator
    that holds no window (the rows stay in the MORI symmetric heap and in device memory), as aiter's SdmaComm
    builds one. One per process and queue count, shared by every layer: MORI's signal slots count per communicator.

    dc: the device communicator's address; bitcode: MORI's device bitcode; sent [world * queues] int32: the puts this
    rank ever posted to (peer, queue); locks: one per SDMA queue id, held while a workgroup posts on it.
    """

    _instances: ClassVar[dict] = {}

    @classmethod
    def get(cls, *, rank, world_size, queues):
        """Collective: every rank asks for the same queues in the same order."""
        key = (torch.cuda.current_device(), world_size, queues)
        if key not in cls._instances:
            cls._instances[key] = cls(rank, world_size, queues)
        return cls._instances[key]

    def __init__(self, rank, world_size, queues):
        import torch.distributed as dist

        if (
            not dist.is_initialized()
            or dist.get_world_size() != world_size
            or dist.get_rank() != rank
        ):
            raise RuntimeError(
                "combine='sdma' takes the EP ranks to be torch.distributed's world (as "
                "mori.shmem.shmem_torch_process_group_init has them): initialize it with "
                f"world_size={world_size} and this rank as rank {rank}"
            )
        self.rank, self.world, self.queues = rank, world_size, queues
        self.device = torch.device("cuda", torch.cuda.current_device())
        err = ""
        try:
            from .....communication import _mori, _mori_env, sdma_bitcode

            Communicator, Reqs, gda_none = _mori()
            self.bitcode = sdma_bitcode()
            uid = [Communicator.get_unique_id() if rank == 0 else None]
        except Exception as exc:  # noqa: BLE001 (reported on every rank below)
            err, uid = f"{type(exc).__name__}: {exc}", [None]
        dist.broadcast_object_list(uid, src=0)
        if not err and uid[0] is None:
            err = "rank 0 could not create MORI's communicator id"
        self._raise_any(dist, world_size, err)
        try:
            with _mori_env():
                # per_rank_vmm: only an address reservation (MORI rounds it up to 4 GiB); no window is made.
                self.comm = Communicator.init(
                    world_size, rank, uid[0], per_rank_vmm=1 << 30
                )
                reqs = Reqs()
                reqs.gda_connection_type = gda_none
                reqs.gda_signal_count = 0
                reqs.gda_counter_count = 0
                reqs.sdma_queue_count = queues
                self.dev_comm = self.comm.create_dev_comm(reqs)
            # MORI adopts what it really set up: 0 (with a logged error only) without SDMA, fewer where it clamps
            # the request. A kernel would then post on, or wait for, a queue that does not exist.
            built = int(self.dev_comm.sdma_num_queue)
            if built != queues:
                err = (
                    f"MORI built {built} SDMA queues per peer, not {queues} (0: MORI without "
                    "BUILD_CCO_SDMA=ON, or no SDMA between the ranks; fewer: try "
                    "AITER_MEGA_GFX942_SDMA_QUEUES)"
                )
        except Exception as exc:  # noqa: BLE001
            err = f"{type(exc).__name__}: {exc}"
        self._raise_any(dist, world_size, err)
        self.dc = int(self.dev_comm.ptr)
        self.locks = torch.zeros(
            MAX_QUEUES * LOCK_STRIDE, dtype=torch.int32, device=self.device
        )
        # Start from the peers' signal slots (0 on a new communicator): sent[p][q] is what p's slot of
        # (this rank, q) holds while nothing is in flight.
        seen = torch.zeros(world_size * queues, dtype=torch.int32, device=self.device)
        _run_compiled(
            launcher(
                _compile_signals,
                self.device.index,
                NPES=world_size,
                queues=queues,
                bitcode=self.bitcode,
            ),
            _ptr(seen),
            self.dc,
            current_stream_arg(),
        )
        torch.cuda.synchronize(self.device)
        slots = [None] * world_size
        dist.all_gather_object(slots, seen.view(world_size, queues).tolist())
        self.sent = torch.tensor(
            [slots[p][rank] for p in range(world_size)],
            dtype=torch.int32,
            device=self.device,
        ).reshape(-1)

    @staticmethod
    def _raise_any(dist, world_size, err):
        """Collective: raise on every rank if any rank failed."""
        errs = [None] * world_size
        dist.all_gather_object(errs, err)
        bad = {r: e for r, e in enumerate(errs) if e}
        if bad:
            raise RuntimeError(f"combine='sdma': MORI SDMA setup failed on ranks {bad}")

    def close(self):
        """Collective: free the device communicator and the communicator, with its signal slots (no kernel may use
        them any more). MORI keeps the hardware queues themselves until the process exits.
        """
        type(self)._instances = {
            k: v for k, v in type(self)._instances.items() if v is not self
        }
        try:
            self.dev_comm.close()
        finally:
            self.comm.destroy()


def landing_plan(op):
    """Run the plan kernel for a LargeMRuntime `op` whose ep_prep ran for this call."""
    _run_compiled(
        launcher(
            _compile_plan,
            op.dev.index,
            E_LOCAL=op.e_local,
            NPES=op.world,
            hidden_dim=op.hidden,
        ),
        _ptr(op.ws),
        _ptr(op.cs),
        _ptr(op.land_table),
        _ptr(op.land_state),
        op.rank,
        op.send_rows if op.combine == "sdma" else 0,
        op.s_cap // SORT_BLOCK_M,
        current_stream_arg(),
    )


def sdma_finish(op):
    """ep_finish for combine "sdma"."""
    _run_compiled(
        launcher(
            _compile_finish,
            op.dev.index,
            E_LOCAL=op.e_local,
            NPES=op.world,
            queues=op.sdma.queues,
            bitcode=op.sdma.bitcode,
        ),
        _ptr(op.ws),
        _ptr(op.tables["ws"]),
        _ptr(op.epoch),
        _ptr(op.totals),
        _ptr(op.tables["totals"]),
        _ptr(op.sdma.sent),
        _ptr(op.land_table),
        op.rank,
        current_stream_arg(),
    )


def landing_reduce(op, ids, num_tokens):
    """out[:num_tokens] <- the landed rows of this rank's tokens (after every rank's finish)."""
    if not num_tokens:
        return
    _run_compiled(
        launcher(
            _compile_reduce,
            op.dev.index,
            hidden_dim=op.hidden,
            topk=op.topk,
            e_global=op.experts,
        ),
        _ptr(ids),
        _ptr(op.route_idx),
        _ptr(op.cs),
        _ptr(op.land),
        _ptr(op.out),
        num_tokens,
        current_stream_arg(),
    )
