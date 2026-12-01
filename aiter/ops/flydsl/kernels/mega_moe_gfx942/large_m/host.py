# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""LargeMRuntime: MegaMoEGfx942's large-input path (large_M), the LDS mega kernel, on FP8 128x128 block-scale
experts (wq "fp8") or a8w4's fd2 MXFP4 experts (wq "fp4", decoded to FP8 on the way into LDS).

Per call, on the current stream (x is first quantized to FP8 per 1x128 by aiter's per_1x128 quant):
  ep_prep    count routes per global expert, exchange the count rows, derive every route's sorted row
  ep_plan    the send list and this rank's sorted blocks
  ep_mega    one persistent kernel: P2P dispatch, GateUp and Down interleaved, every route added with BF16 atomics
             into its source rank's out
  ep_finish  all ranks' adds done -> out is complete

The receive buffers hold the worst case (every route of every rank to this rank), so no route is ever dropped.
Construction is collective: every EP rank builds the same instances in the same order after MORI shmem is
initialized, and calls forward the same number of times.

``combine`` "store" / "sdma" (an experiment, sdma.py) replace the atomics by the landing combine: Down stores each
route's BF16 row, into its source rank's landing buffer ("store") or into this rank's send buffer, from where MORI's
SDMA queues carry it there ("sdma"), and the source rank sums each token's rows after all ranks finished:
  ep_prep, ep_plan, landing_plan, ep_mega, ep_finish / sdma_finish, landing_reduce
On top of the atomic path's buffers they take Tcap x topk rows of H bf16 in the symmetric heap (the landing buffer)
and, for "sdma", ``send_slack`` times as much device memory (the send buffer).
"""

from contextlib import nullcontext

import torch

from ..host import peer_table, symmetric
from ..protocol import EP_SIZES
from .comm import (
    ROW_BITS,
    SCHED_EXPECTED,
    ep_finish,
    ep_plan,
    ep_prep,
    layout,
    row_bits,
)
from .gateup import OOB_OFFSET, SORT_BLOCK_M
from .mega import ep_mega
from .sdma import (
    COMBINES,
    T_CS,
    T_DC,
    T_IDX,
    T_LOCK,
    T_PEER,
    T_SEND,
    T_SENT,
    T_STATE,
    TABLE_ENTRIES,
    TOTALS_RECEIVED,
    SdmaQueues,
    land_bits,
    landing_plan,
    landing_reduce,
    sdma_finish,
)
from .sdma import check as check_landing
from .sdma import settings as landing_settings

# (H, I, experts) of the layers the mega kernel runs: DeepSeek-V4-Flash / MiMo-V2.6-Flash and DeepSeek-V4.1-Flash.
_LAYERS = ((4096, 2048, 256), (5120, 2304, 384))
_MAX_TOPK = 8
# Producer workgroups of the mega kernel and the units Down lags GateUp by. On DSV4-Flash (8x MI300X, cold weights)
# 32 producers are 3-5% faster at 512 tokens per rank and 2-4% slower at 8192 and all-to-one; lag 1 or 3 is within
# 1.5% of 2.
_PRODUCERS, _LAG = 16, 2


def eligible(*, world_size, model_dim, inter_dim, experts, topk, act="silu"):
    """Whether the mega kernel runs the layer: gfx942, EP4 or EP8, one of _LAYERS, top-k <= 8, silu."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return (
        get_gfx_runtime() == "gfx942"
        and world_size in EP_SIZES
        and experts % world_size == 0
        and (model_dim, inter_dim, experts) in _LAYERS
        and 0 < topk <= _MAX_TOPK
        and act == "silu"
    )


def _on(stream):
    return torch.cuda.stream(stream) if stream is not None else nullcontext()


class LargeMRuntime:
    """One rank's EP4 / EP8 MoE layer on the LDS mega kernel; ``xcds``: XCDs of the GPU, 8 (MI300X)
    or 4 (MI308X)."""

    @staticmethod
    def check_capacity(*, world_size, model_dim, experts, topk, max_tok_per_rank):
        """-> the worst-case receive rows: every route of every rank to this rank, plus one
        partial block per local expert. Refuses a max_tok_per_rank whose rows overflow
        send_info's (wide) row field or whose routes overflow an ep_plan slice."""
        tcap = 1 << max(int(max_tok_per_rank - 1).bit_length(), 1)
        rows = world_size * tcap * topk + experts // world_size * SORT_BLOCK_M
        s_cap = -(-rows // SORT_BLOCK_M) * SORT_BLOCK_M
        bits = row_bits(experts, wide=True)
        if s_cap > 1 << bits:
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank}: the worst-case receive buffer of {s_cap} rows exceeds "
                f"send_info's {bits}-bit row field"
            )
        if tcap * topk > _PRODUCERS * 8 * 1024:
            raise ValueError(
                f"max_tok_per_rank={max_tok_per_rank}: too many routes per ep_plan slice"
            )
        return s_cap

    @staticmethod
    def is_wide(s_cap, model_dim, inter_dim):
        """Whether the receive rows or a2 reach OOB_OFFSET bytes (past the i32 offsets of one descriptor, whose
        masked lanes must stay out of range) or send_info's 19-bit row field: the kernels then address them per
        block and the plan packs wide rows (``compile_ep_mega``'s wide)."""
        return s_cap > 1 << ROW_BITS or s_cap * max(model_dim, inter_dim) >= OOB_OFFSET

    def __init__(
        self,
        *,
        rank,
        world_size,
        model_dim,
        inter_dim,
        experts,
        topk,
        max_tok_per_rank,
        xcds,
        swiglu_limit=0.0,
        wq="fp8",
        w1=None,
        w1_scale=None,
        w2=None,
        w2_scale=None,
        combine="atomic",
        ship_blocks=None,
        tail_blocks=None,
        send_slack=None,
        sdma_queues=None,
    ):
        """combine: how the routes' results reach their source rank's out: "atomic" (BF16 atomics), or the landing
        combine "store" / "sdma" (module docstring). An instance also runs the combines listed before its own
        (``set_combine``). ship_blocks, tail_blocks, send_slack, sdma_queues: "sdma"'s knobs (sdma.settings() by
        default)."""
        if not eligible(
            world_size=world_size,
            model_dim=model_dim,
            inter_dim=inter_dim,
            experts=experts,
            topk=topk,
        ):
            raise ValueError(
                f"LargeMRuntime does not run world_size={world_size}, model_dim={model_dim}, "
                f"inter_dim={inter_dim}, experts={experts}, topk={topk} on this device"
            )
        if not swiglu_limit >= 0:
            raise ValueError(
                f"swiglu_limit={swiglu_limit}: expected >= 0 (0: no clamp)"
            )
        if wq not in ("fp8", "fp4"):
            raise ValueError(f"wq={wq!r}: expected 'fp8' or 'fp4'")
        self.ship_blocks = self.tail_blocks = 0
        if combine == "sdma":
            # The knobs: the arguments, else the environment (sdma.settings), else the defaults.
            knobs = landing_settings()

            def knob(value, name, default=None):
                value = knobs[name] if value is None else value
                return default if value is None else value

            self.ship_blocks = int(knob(ship_blocks, "ship_blocks"))
            # By default the blocks whose Down runs after the queue's last GateUp: _LAG pairs.
            self.tail_blocks = int(knob(tail_blocks, "tail_blocks", _LAG * 2))
            send_slack = float(knob(send_slack, "send_slack"))
            sdma_queues = int(knob(sdma_queues, "queues"))
            if not send_slack >= 0:
                raise ValueError(f"send_slack={send_slack}: expected >= 0")
        check_landing(
            world_size=world_size,
            model_dim=model_dim,
            topk=topk,
            max_tok_per_rank=max_tok_per_rank,
            combine=combine,
            ship_blocks=self.ship_blocks,
            tail_blocks=self.tail_blocks,
            queues=sdma_queues,
        )
        import mori.shmem as ms

        import aiter

        self.rank, self.world, self.topk, self.experts = rank, world_size, topk, experts
        self.e_local = e_local = experts // world_size
        o = layout(e_local, world_size)
        self.hidden, self.inter = model_dim, inter_dim
        self.swiglu_limit = float(swiglu_limit)
        self.wq = wq
        self.xcds = int(xcds)
        self.token_shift = max(int(max_tok_per_rank - 1).bit_length(), 1)
        self.tcap = 1 << self.token_shift
        self.s_cap = self.check_capacity(
            world_size=world_size,
            model_dim=model_dim,
            experts=experts,
            topk=topk,
            max_tok_per_rank=max_tok_per_rank,
        )
        self.wide = self.is_wide(self.s_cap, model_dim, inter_dim)
        self.slices = _PRODUCERS * 8
        self.dev = torch.device("cuda", torch.cuda.current_device())
        H, I, S, dev = model_dim, inter_dim, self.s_cap, self.dev
        # The combines this instance holds the buffers of, and the one its calls run.
        self._combines = COMBINES[: COMBINES.index(combine) + 1]
        self.combine = combine
        landing = combine != "atomic"
        # MORI's SDMA queues before any allocation: where MORI has none, every rank raises here.
        self.sdma = None
        if combine == "sdma":
            self.sdma = SdmaQueues.get(
                rank=rank, world_size=world_size, queues=sdma_queues
            )
        self.recv_a = symmetric((S, H), torch.uint8)
        self.recv_scale = symmetric((S, H // 128), torch.float32)
        self.down_ids = symmetric((S,), torch.int32)
        self.recv_w = symmetric((S,), torch.float32)
        self.ws = symmetric((o["ARRIVED"] + S // SORT_BLOCK_M,), torch.int32)
        self.out = symmetric((self.tcap, H), torch.bfloat16)
        names = ["recv_a", "recv_scale", "down_ids", "recv_w", "ws", "out"]
        if landing:
            # The rows of this rank's routes, sorted by global expert, and the peers' put counts (sdma.py).
            self.land = symmetric((self.tcap * topk, H), torch.bfloat16)
            self.totals = symmetric((TOTALS_RECEIVED + world_size,), torch.int32)
            names += ["land", "totals"]
        torch.cuda.synchronize()
        ms.shmem_barrier_all()
        self.tables = {
            name: peer_table(getattr(self, name), rank, world_size) for name in names
        }

        def zeros(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=dev)

        routes = self.tcap * topk
        self.route_idx = zeros(routes)
        self.send_base = zeros(experts)
        self.gu_ids = zeros(S)
        self.expert_ids = zeros(S // SORT_BLOCK_M)
        self.num_valid = zeros(1)
        self.status = zeros(1)
        self.send_route = zeros(routes)
        self.send_info = zeros(routes)
        self.plan = zeros(o["PLAN_INTS"])
        self.sched = zeros(SCHED_EXPECTED + 3 * (S // SORT_BLOCK_M))
        # The call epoch (ep_prep and ep_finish use epoch[0] + 1; ep_finish stores it).
        self.epoch = zeros(1)
        # The mega kernel's GateUp A scales, transposed block by block from recv_scale; GateUp's FP8 output.
        self.recv_scale_t = torch.empty((H // 128, S), dtype=torch.float32, device=dev)
        self.a2 = torch.empty((S, I), dtype=torch.uint8, device=dev)
        self.a2_scale_t = torch.empty((I // 128, S), dtype=torch.float32, device=dev)
        self._quant = aiter.get_hip_quant(aiter.QuantType.per_1x128)
        if landing:
            self.land_shift = land_bits(self.tcap, topk)
            self.cs = zeros(experts)
            self.land_state = zeros(S // SORT_BLOCK_M)
            # Send buffer: send_slack x the rows of this rank's own routes, at most every peer's routes.
            self.send_rows = 0
            self.send = None
            if self.sdma is not None:
                self.send_rows = min(
                    int(send_slack * routes), (world_size - 1) * routes
                )
            if self.send_rows:
                self.send = torch.empty(
                    (self.send_rows, H), dtype=torch.bfloat16, device=dev
                )
            table = torch.zeros(TABLE_ENTRIES, dtype=torch.int64)
            table[T_PEER : T_PEER + world_size] = self.tables["land"].cpu()
            table[T_CS] = self.cs.data_ptr()
            table[T_IDX] = self.route_idx.data_ptr()
            table[T_STATE] = self.land_state.data_ptr()
            if self.sdma is not None:
                table[T_DC] = self.sdma.dc
                table[T_SENT] = self.sdma.sent.data_ptr()
                table[T_LOCK] = self.sdma.locks.data_ptr()
            if self.send is not None:
                table[T_SEND] = self.send.data_ptr()
            self.land_table = table.to(dev)
        self.w1 = self.w1_scale = self.w2 = self.w2_scale = None
        if w1 is not None:
            self.bind_weights(w1, w1_scale, w2, w2_scale)

    def set_combine(self, combine):
        """Run the next calls with ``combine``: one this instance holds the buffers of (its own and the ones
        COMBINES lists before it). Every rank must make the same choice."""
        if combine not in self._combines:
            raise ValueError(
                f"combine={combine!r}: this instance runs {self._combines} (built with "
                f"combine={self._combines[-1]!r})"
            )
        self.combine = combine

    def mega_combine(self):
        """compile_ep_mega's keys of the current combine (none for "atomic")."""
        if self.combine == "atomic":
            return {}
        key = {"combine": self.combine, "land_shift": self.land_shift}
        if self.combine == "sdma":
            key.update(
                ship_blocks=self.ship_blocks,
                tail_blocks=self.tail_blocks,
                sdma_queues=self.sdma.queues,
                sdma_bitcode=self.sdma.bitcode,
            )
        return key

    def bind_weights(self, w1, w1_scale, w2, w2_scale):
        """This rank's experts: w1 [E, 2I, H] / w2 [E, H, I] FP8 (float8_e4m3fnuz) in aiter's
        shuffle_weight(layout=(16, 16)) form, gate rows before up rows; w1_scale [E, 2I/128, H/128] and
        w2_scale [E, H/128, I/128] FP32 dequant scales of the 128x128 blocks (E: experts per rank).
        wq "fp4": a8w4's prepare_weights output instead, w1 [E, 2I, H/2] / w2 [E, H, I/2] bytes and
        w1_scale [E * 2I * (H/32 + 4)] / w2_scale [E * H * (I/32 + 4)] bytes."""
        H, I, E = self.hidden, self.inter, self.e_local
        expect = {
            "w1": (w1, (E, 2 * I, H), torch.float8_e4m3fnuz),
            "w1_scale": (w1_scale, (E, 2 * I // 128, H // 128), torch.float32),
            "w2": (w2, (E, H, I), torch.float8_e4m3fnuz),
            "w2_scale": (w2_scale, (E, H // 128, I // 128), torch.float32),
        }
        if self.wq == "fp4":
            expect = {
                "w1": (w1, (E, 2 * I, H // 2), None),
                "w1_scale": (w1_scale, (E * 2 * I * (H // 32 + 4),), None),
                "w2": (w2, (E, H, I // 2), None),
                "w2_scale": (w2_scale, (E * H * (I // 32 + 4),), None),
            }
        for name, (t, shape, dtype) in expect.items():
            if (
                tuple(t.shape) != shape
                or (t.dtype != dtype if dtype is not None else t.element_size() != 1)
                or not t.is_contiguous()
                or t.device != self.dev
            ):
                raise ValueError(
                    f"{name} {tuple(t.shape)} {t.dtype} on {t.device}: expected contiguous {shape} "
                    f"{dtype or 'bytes'} on {self.dev}"
                )
        self.w1, self.w1_scale, self.w2, self.w2_scale = w1, w1_scale, w2, w2_scale

    def forward(self, x, topk_weights, topk_ids, *, stream=None):
        """x bf16 [T, H], topk_weights [T, topk], topk_ids [T, topk] (ids out of [0, experts) are no route).
        Returns bf16 [T, H], a view of an internal buffer that the next call overwrites.
        """
        T = x.shape[0]
        if x.dim() != 2 or x.shape[1] != self.hidden or x.dtype != torch.bfloat16:
            raise ValueError(
                f"x {tuple(x.shape)} {x.dtype}: expected [T, {self.hidden}] bfloat16"
            )
        self._check_routes(T, topk_weights, topk_ids)
        with _on(stream):
            if T:
                x_q, x_scale = self._quant(
                    x.contiguous(), quant_dtype=torch.float8_e4m3fnuz
                )
            else:
                x_q = torch.empty(
                    (0, self.hidden), dtype=torch.float8_e4m3fnuz, device=x.device
                )
                x_scale = torch.empty(
                    (0, self.hidden // 128), dtype=torch.float32, device=x.device
                )
            return self._run(x_q, x_scale, topk_weights, topk_ids)

    __call__ = forward

    def forward_prequant(self, x_q, x_scale, topk_weights, topk_ids, *, stream=None):
        """forward on x quantized as forward does (aiter's per_1x128 FP8 quant): x_q
        float8_e4m3fnuz [T, H], x_scale f32 [T, H / 128]."""
        T = x_q.shape[0]
        if (
            x_q.dim() != 2
            or x_q.shape[1] != self.hidden
            or x_q.dtype != torch.float8_e4m3fnuz
            or tuple(x_scale.shape) != (T, self.hidden // 128)
            or x_scale.dtype != torch.float32
        ):
            raise ValueError(
                f"x_q {tuple(x_q.shape)} {x_q.dtype}, x_scale {tuple(x_scale.shape)} "
                f"{x_scale.dtype}: expected [T, {self.hidden}] float8_e4m3fnuz and "
                f"[T, {self.hidden // 128}] float32"
            )
        self._check_routes(T, topk_weights, topk_ids)
        with _on(stream):
            return self._run(
                x_q.contiguous(), x_scale.contiguous(), topk_weights, topk_ids
            )

    def _check_routes(self, T, topk_weights, topk_ids):
        if tuple(topk_ids.shape) != (T, self.topk) or tuple(topk_weights.shape) != (
            T,
            self.topk,
        ):
            raise ValueError(
                f"topk_ids {tuple(topk_ids.shape)}, topk_weights {tuple(topk_weights.shape)}: expected "
                f"[{T}, {self.topk}]"
            )
        if T > self.tcap:
            raise ValueError(f"{T} rows: at most {self.tcap} (max_tok_per_rank)")
        if self.w1 is None:
            raise RuntimeError("bind_weights first")

    def _run(self, x_q, x_scale, topk_weights, topk_ids):
        T = x_q.shape[0]
        ids = topk_ids.to(torch.int32).contiguous()
        w = topk_weights.to(torch.float32).contiguous()
        t = self.tables
        out = self.out[:T]
        landing = self.combine != "atomic"
        if not landing:
            # Peers add into out only after this rank's ep_prep signalled (stream order).
            out.zero_()
        routes = T * self.topk
        ep_prep(
            self.e_local,
            self.world,
            ids,
            routes,
            self.rank,
            self.epoch,
            self.route_idx,
            self.ws,
            t["ws"],
            self.send_base,
            self.num_valid,
            self.s_cap,
            self.status,
            self.sched,
            self.plan,
        )
        ep_plan(
            self.e_local,
            self.world,
            self.slices,
            ids,
            self.route_idx,
            routes,
            self.rank,
            self.s_cap,
            self.plan,
            self.ws,
            self.send_route,
            self.send_info,
            self.gu_ids,
            self.down_ids,
            self.expert_ids,
            self.sched,
            wide=self.wide,
        )
        if landing:
            landing_plan(self)
        ep_mega(self, x_q, x_scale, w, _PRODUCERS, _LAG)
        if self.combine == "sdma":
            sdma_finish(self)
        else:
            ep_finish(self.e_local, self.world, self.rank, self.epoch, self.ws, t["ws"])
        if landing:
            # Every rank's rows have landed: sum each token's.
            landing_reduce(self, ids, T)
        return out

    def rows_needed(self):
        """Rows the last call sent to this rank (synchronizes)."""
        return int(self.status[0].item())
