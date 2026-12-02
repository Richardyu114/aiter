# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Does it matter to an SDMA put what kind of memory it copies between? (8 GPUs)

MegaMoEGfx942's "sdma" combine (``large_m/sdma.py``) copies from plain device memory
into the MORI symmetric heap (``mori.shmem``: hipMalloc + hipIpc) and takes only the SDMA
queues from MORI's CCO communicator. MORI's own SDMA examples keep both ends in a CCO
window (``Communicator.alloc_mem``: HIP VMM, mapped into CCO's flat address space). This
bench runs the same puts between each kind of memory, so the two can be compared on the
machine at hand:

  cco->cco      both ends in a CCO window (as mori's examples/cco sdma_bandwidth.py)
  shm->shm      both ends in the mori.shmem symmetric heap
  torch->shm    plain torch device memory to the symmetric heap (the "sdma" combine)
  torch->cco    plain torch device memory to a CCO window
  torch->tsym   (``--torch-symm``) plain torch device memory to a torch.symm_mem tensor of
                MORI's torch backend, which is a CCO window underneath; needs MORI's
                mori_torch_symm extension and torch >= 2.9

One kernel for every case, only the addresses differ: every rank sends to every peer at
once, a wave per peer posting ``--puts`` back-to-back puts of ``--mb`` MiB (on
``--queues`` SDMA queues in turn) and then waiting until its queues have drained. What
landed is checked once per case. The table is GB/s per link (one rank to one peer), the
mean over the ranks.

On a kernel built without CONFIG_DMABUF_MOVE_NOTIFY, MORI's known-issues note says VMM
memory is pinned into host memory: the columns whose destination is a CCO window should
then fall to PCIe speed while the shm ones do not (expected from that note, not seen:
this bench has only run on a 6.8 kernel, where both kinds of memory measured the same).

    python3 op_tests/multigpu_tests/bench_sdma_backends.py --mb 0.25 0.5 1 2 4
"""

import argparse
import os
import socket

os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "8G")

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import aiter


def _free_port():
    with socket.socket() as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def _kernels(npes, rank, puts, queues):
    """launch(dev_comm, dst_table, src, nbytes, stride, stream): lane 0 of the wave of
    peer p posts ``puts`` puts of nbytes from src + p * puts * stride + i * stride to
    dst_table[p] + i * stride, then drains its queues to p.
    launch_ptrs(win, out, offset, stream): out [npes] int64 <- every rank's address of
    ``offset`` in the CCO window ``win`` as mapped here."""
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    import mori.cco.device.flydsl as cco
    from flydsl.expr import range_constexpr

    from aiter.ops.flydsl.kernels.mega_moe_gfx942.hw import _u as _uniform
    from aiter.ops.flydsl.kernels.mega_moe_gfx942.mem import _pointer

    @flyc.kernel(
        name=f"bench_sdma_backends_p{npes}_n{puts}_q{queues}_r{rank}",
        known_block_size=[256, 1, 1],
    )
    def xfer(
        dev_comm: fx.Int64,
        dst_table: fx.Int64,
        src: fx.Int64,
        nbytes: fx.Int64,
        stride: fx.Int64,
    ):
        tid = fx.Int32(fx.thread_idx.x)
        lane = tid % 64
        peer = fx.Int32(fx.block_idx.x) * 4 + _uniform(tid // 64)
        if (peer < npes) & (peer != rank) & (lane == 0):
            sdma = cco.DevComm(dev_comm).sdma()
            dst = fx.generic_load(_pointer(dst_table + fx.Int64(peer) * 8, fx.Int64, 8))
            mine = src + fx.Int64(peer) * (stride * puts)
            for i in range_constexpr(puts):
                offset = fx.Int64(i) * stride
                sdma.put_ptr(peer, dst + offset, mine + offset, nbytes, i % queues)
            sdma.quiet(peer)

    @flyc.kernel(
        name=f"bench_sdma_backends_ptrs_p{npes}_r{rank}", known_block_size=[64, 1, 1]
    )
    def ptrs(win: fx.Int64, out: fx.Int64, offset: fx.Int64):
        lane = fx.Int32(fx.thread_idx.x)
        if lane < npes:
            fx.generic_store(
                _pointer(out + fx.Int64(lane) * 8, fx.Int64, 8),
                fx.Int64(cco.Window(win).lsa_ptr(lane, offset)),
            )

    @flyc.jit
    def launch(
        dev_comm: fx.Int64,
        dst_table: fx.Int64,
        src: fx.Int64,
        nbytes: fx.Int64,
        stride: fx.Int64,
        stream: fx.Stream,
    ):
        xfer(dev_comm, dst_table, src, nbytes, stride).launch(
            grid=((npes + 3) // 4, 1, 1), block=(256, 1, 1), stream=stream
        )

    @flyc.jit
    def launch_ptrs(win: fx.Int64, out: fx.Int64, offset: fx.Int64, stream: fx.Stream):
        ptrs(win, out, offset).launch(grid=(1, 1, 1), block=(64, 1, 1), stream=stream)

    return launch, launch_ptrs


def _device_bytes(ptr, nbytes, device):
    """A torch uint8 view of device memory that torch did not allocate (a CCO window)."""

    class Raw:
        def __init__(self):
            self.__cuda_array_interface__ = {
                "shape": (nbytes,),
                "typestr": "|u1",
                "data": (int(ptr), False),
                "version": 2,
            }

    return torch.as_tensor(Raw(), device=device)


def _torch_symm(total, device):
    """(tensor, every rank's address of it) in torch symmetric memory with MORI's
    backend, or (None, why not). Collective."""
    err, tensor, peers = "", None, None
    try:
        import mori.allocator  # noqa: F401 (registers the "MORI" backend)
        import torch.distributed._symmetric_memory as symm_mem

        symm_mem.set_backend("MORI")
        tensor = symm_mem.empty(total, dtype=torch.uint8, device=device)
        handle = symm_mem.rendezvous(tensor, dist.group.WORLD.group_name)
        peers = [int(p) for p in handle.buffer_ptrs]
    except Exception as exc:  # noqa: BLE001 (reported on every rank below)
        err = f"{type(exc).__name__}: {exc}"
    errs = [None] * dist.get_world_size()
    dist.all_gather_object(errs, err)
    bad = [e for e in errs if e]
    return (None, bad[0]) if bad else (tensor, peers)


def _bench(rank, args):
    import flydsl.expr as fx  # noqa: F401 (FlyDSL before mori.cco's device wrappers)
    import mori.shmem as ms
    from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements, Communicator

    from aiter.ops.flydsl.kernels.mega_moe_gfx942.host import peer_table, symmetric
    from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled, current_stream_arg

    world, puts, queues = args.world, args.puts, args.queues
    device = torch.device("cuda", rank)
    stride = (int(max(args.mb) * (1 << 20)) + 4095) // 4096 * 4096
    block = stride * puts  # what one rank sends to one peer
    total = (
        block * world
    )  # a send area (a block per peer), a receive area (a block per sender)

    # MORI's SDMA queues, and a CCO window holding a send area and a receive area.
    os.environ.setdefault("MORI_ENABLE_SDMA", "1")
    uid = [Communicator.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(world, rank, uid[0], per_rank_vmm=max(2 * total, 1 << 30))
    mem = comm.alloc_mem(2 * total)
    window = comm.register_window(mem.ptr, mem.size)
    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    reqs.gda_signal_count = 0
    reqs.gda_counter_count = 0
    reqs.sdma_queue_count = queues
    dev_comm = comm.create_dev_comm(reqs)
    built = [None] * world
    dist.all_gather_object(built, int(dev_comm.sdma_num_queue))
    if any(b != queues for b in built):
        raise SystemExit(
            f"MORI built {built} SDMA queues per peer, not {queues}: it needs "
            "BUILD_CCO_SDMA=ON and SDMA between the GPUs"
        )
    torch.cuda.synchronize()
    comm.barrier()
    cco_send = _device_bytes(window.local_ptr, total, device)
    cco_recv = _device_bytes(int(window.local_ptr) + total, total, device)

    shm_send = symmetric((total,), torch.uint8)
    shm_recv = symmetric((total,), torch.uint8)
    torch.cuda.synchronize()
    ms.shmem_barrier_all()
    torch_send = torch.zeros(total, dtype=torch.uint8, device=device)

    launch, launch_ptrs = _kernels(world, rank, puts, queues)
    dc = int(dev_comm.ptr)
    cco_peers = torch.zeros(world, dtype=torch.int64, device=device)
    _run_compiled(
        launch_ptrs,
        int(window.handle),
        cco_peers.data_ptr(),
        total,
        current_stream_arg(),
    )
    torch.cuda.synchronize()

    def table(peers):
        # this rank's block in every rank's receive area
        return torch.tensor(
            [int(p) + rank * block for p in peers], dtype=torch.int64, device=device
        )

    shm_peers = peer_table(shm_recv, rank, world).tolist()
    # name -> (destination table, source address, this rank's receive area)
    cases = {
        "cco->cco": (table(cco_peers.tolist()), int(window.local_ptr), cco_recv),
        "shm->shm": (table(shm_peers), shm_send.data_ptr(), shm_recv),
        "torch->shm": (table(shm_peers), torch_send.data_ptr(), shm_recv),
        "torch->cco": (table(cco_peers.tolist()), torch_send.data_ptr(), cco_recv),
    }
    if args.torch_symm:
        tsym, peers = _torch_symm(total, device)
        if tsym is None:
            if rank == 0:
                aiter.logger.warning("torch->tsym skipped: %s", peers)
        else:
            cases["torch->tsym"] = (table(peers), torch_send.data_ptr(), tsym)

    def put(name, nbytes):
        dst, src, _ = cases[name]
        _run_compiled(
            launch, dc, dst.data_ptr(), src, nbytes, stride, current_stream_arg()
        )

    # What lands, once per case: block p of a send area holds (7 p + 13 rank + 3 case) % 251.
    wrong = 0
    peers_of = torch.arange(world, device=device)
    for case, (name, (_, _, recv)) in enumerate(cases.items()):
        pattern = ((peers_of * 7 + rank * 13 + case * 3) % 251).to(torch.uint8)
        for send in (cco_send, shm_send, torch_send):
            send.view(world, block)[:] = pattern[:, None]
        recv.zero_()
        torch.cuda.synchronize()
        dist.barrier()
        put(name, stride)
        torch.cuda.synchronize()
        dist.barrier()
        got = recv.view(world, block)
        want = ((rank * 7 + peers_of * 13 + case * 3) % 251).to(torch.uint8)
        senders = peers_of != rank
        wrong += int((got[senders] != want[senders, None]).sum())
    total_wrong = torch.tensor([float(wrong)], device=device)
    dist.all_reduce(total_wrong)

    rows = []
    for mb in args.mb:
        nbytes = int(mb * (1 << 20))
        row = {"MiB per put": mb}
        for name in cases:
            for _ in range(3):
                put(name, nbytes)
            torch.cuda.synchronize()
            dist.barrier()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                put(name, nbytes)
            end.record()
            torch.cuda.synchronize()
            seconds = start.elapsed_time(end) * 1e-3 / args.iters
            rate = torch.tensor([nbytes * puts / seconds / 1e9], device=device)
            dist.all_reduce(rate)
            row[name] = float(rate) / world
        rows.append(row)
    if rank == 0:
        import pandas as pd

        aiter.logger.info(
            "SDMA puts by memory backend, %d ranks, %d puts per peer on %d queue(s), "
            "%d launches per cell; bytes that landed wrong: %d\nGB/s per link "
            "(markdown):\n%s",
            world,
            puts,
            queues,
            args.iters,
            int(total_wrong),
            pd.DataFrame(rows).to_markdown(index=False, floatfmt=".1f"),
        )
    torch.cuda.synchronize()
    dist.barrier()
    dev_comm.close()
    comm.destroy()
    if int(total_wrong):
        raise SystemExit(f"{int(total_wrong)} bytes landed wrong")


def _worker(rank, port, args):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "localhost", str(port)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "cpu:gloo,cuda:nccl",
        rank=rank,
        world_size=args.world,
        device_id=torch.device("cuda", rank),
    )
    import mori.shmem as ms

    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    try:
        _bench(rank, args)
    finally:
        torch.cuda.synchronize()
        dist.barrier()
        ms.shmem_finalize()
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.RawTextHelpFormatter,
        description="SDMA puts between the kinds of memory MORI shares between GPUs",
    )
    parser.add_argument("-w", "--world", type=int, default=8, help="ranks (GPUs)")
    parser.add_argument(
        "--mb", type=float, nargs="*", default=[0.25, 0.5, 1, 2, 4], help="MiB per put"
    )
    parser.add_argument(
        "--puts", type=int, default=8, help="back-to-back puts per peer and launch"
    )
    parser.add_argument(
        "--queues", type=int, default=2, help="SDMA queues per peer (1, 2, 4 or 8)"
    )
    parser.add_argument("--iters", type=int, default=100, help="launches per cell")
    parser.add_argument(
        "--torch-symm",
        action="store_true",
        help="also torch symmetric memory with MORI's backend (mori_torch_symm)",
    )
    args = parser.parse_args()
    if torch.cuda.device_count() < args.world:
        aiter.logger.warning(
            "bench_sdma_backends skipped: needs %d GPUs, found %d",
            args.world,
            torch.cuda.device_count(),
        )
        return
    try:
        import mori.cco
        import mori.shmem  # noqa: F401
    except ImportError:
        aiter.logger.warning("bench_sdma_backends skipped: needs mori")
        return
    mp.spawn(_worker, args=(_free_port(), args), nprocs=args.world, join=True)


if __name__ == "__main__":
    main()
