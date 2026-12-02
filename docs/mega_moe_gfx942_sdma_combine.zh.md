# MegaMoEGfx942 large_M：合并回传改用 SDMA（实验）

设计文档。对应分支 `gfx942_megamoe_cco`：在 aiter main 上先 cherry-pick 了 PR #8530 的 30 个提交，再加上本文描述的改动。

**状态（2026-12-02）**：功能在两台 8 × MI355X（gfx950）的机器上验证过，方法是把架构探测伪装成 gfx942；全部新 kernel 按 gfx942 目标编译通过。**没有在任何 gfx942 机器上运行过，没有任何 gfx942 上的性能数据**；性能要在 MI300X 上量，步骤在第 13 节。默认行为不变，新路径要显式打开。第 14 节逐条列出验证了什么、没验证什么。

**2026-12-02 的修订**：测试脚本和 bench 脚本默认的层换成 DeepSeek-V4.1-Flash，并用它在另一台 8 × MI355X（ROCm 7.2.0）上把第 13 节的命令重跑了一遍，功能全部通过（第 14 节）。文档新增或重写的是：2.3（CCO 怎么预留地址、什么时候才占显存，带一个能直接跑的脚本和实测输出）、2.5（不采用 CCO 窗口的理由）、2.6（分发要不要用 SDMA）、第 11 节里 `MORI_ENABLE_SDMA` 的说明。重跑时顺带看到：在 MI355X 上、用这个层，`sdma` 没有比原子加快（第 15 节）。这不是 gfx942 的结论。

**模型**：本文的流量、内存和命令都按 DeepSeek-V4.1-Flash 的层来写：H = 5120，I = 2304，384 个专家，top-6，EP8 时每个 rank 48 个专家。两个脚本的默认值也是它。引用别处在其他层上量的数据时，在原处注明。

## 1. 做了什么，没做什么

large_M（大批量路径）现在的合并是：gemm2 的收尾把每条路由的结果用 BF16 原子加直接加进源 rank 的输出。这份改动给它加了两种可选的合并方式，统称“落地合并”：

- `store`：gemm2 把每条路由的结果行**写**（不是加）到源 rank 的一块“落地缓冲区”里，所有行到齐后，源 rank 把每个 token 的几行加起来。传输仍然是 kernel 自己对对端显存做写。它是对照组：只把“加”换成“写再求和”，不换搬运方式。
- `sdma`：gemm2 把结果行写进**本机**的发送缓冲区，按“回到哪个 rank”排好；每算完一批，由 SDMA 拷贝引擎搬到源 rank 的落地缓冲区；到齐后同样由源 rank 求和。

没做的：

- **FP8 回传**：按要求不做，回传的仍是 BF16。
- **把缓冲区搬进 CCO 窗口**：没做，理由集中在 2.5（背景在 2.3、2.4）。本文说的“用 CCO”只指向 MORI 的 CCO communicator 借 SDMA 队列和信号槽。
- **分发（dispatch）那一半**：不动，仍是生产者 workgroup 直接写对端。要不要也换成 SDMA，结论和依据见 2.6。
- **主路径和 small_M**：不动。

名词：一条**路由**是（token，槽位）到一个专家的一次计算；**源 rank** 是这个 token 所在的 rank；**目的 rank** 是专家所在的 rank。合并就是把目的 rank 算出的结果行送回源 rank 并按 token 求和。

## 2. 为什么是这个方案

### 2.1 SDMA 换掉的是什么

现在的做法里，Down（gemm2）任务的收尾对每一行发 BF16 原子加，目标是源 rank 的 `out`。发起这些原子加的 wave 要不要等链路、等多久，PR 没有给数据。gfx950 上有人量过类似结构：aiter #7196 的说明里说，MegaMoEV2 第二阶段里“写对端”约占四分之一，而且因为是从 gemm2 收尾里发出的，没法和计算叠起来。

SDMA 的思路是让计算单元只写本机显存，跨 GPU 的搬运交给拷贝引擎，计算单元接着算下一块。

### 2.2 代价和收益的账

同样的字节、同样的链路，SDMA 不会让链路变快。它改变的是谁在等。按 DeepSeek-V4.1-Flash 的层（H = 5120，top-6，EP8）、每 rank 8192 个 token、均匀路由来算：

| 项目 | 原子加（现在） | `sdma` |
|---|---|---|
| 每个 rank 要送回的结果行 | 49152 行 × 10 KiB = 480 MiB，其中 420 MiB 去别的 rank | 相同 |
| 每条链路每个方向 | 60 MiB | 相同 |
| 计算单元写的内存 | 对端显存，原子加（读改写） | 大部分写本机发送缓冲区，其余直接写落地缓冲区 |
| 额外的内存流量 | 无 | 拷贝引擎读一遍发送缓冲区；源 rank 求和时读 480 MiB、写 80 MiB |
| kernel 发起次数 | – | 净增一次：多了规划和求和；收尾等待替换了原来的 `ep_finish`；调用开头给 `out` 清零的那一次省掉了 |

所以 `sdma` 要赚回来的是：求和这一遍，多出来的一次 kernel 启动，以及最后一批行的搬运时间。

**解读（我的估计，没有实测）**：求和读 480 MiB、写 80 MiB，按每张卡 1 到 2 TB/s 算是 0.3 到 0.6 毫秒。PR #8530 的说明里报告的 large_M 在这个规模是 4.6 毫秒（DeepSeek-V4.1-Flash，a8w4，MI300X，热权重）。也就是说，`sdma` 至少要从“计算单元不等链路”里省出 6% 到 13% 才打平。能不能省出来，只有在 gfx942 上测了才知道。`store` 这个对照组就是为了把“求和的代价”和“SDMA 的收益”分开看。

MI355X（gfx950）上用这个层顺带量过，结果是没有打平：`sdma` 比原子加慢 0.5% 到 3%，也不比 `store` 快（第 15 节）。那台机器的 CU 数、链路和拷贝引擎都和 MI300X 不同，这不能当作 gfx942 的结论；但它说明“打不平”是实际会出现的结果，不只是账面上的担心。

### 2.3 对称堆和 CCO 窗口：显存怎么来

这个分支只向 CCO communicator 要两样东西：SDMA 队列，和信号槽。数据全部留在原处：

- 落地缓冲区在 MORI 对称堆里（和 `recv_a`、`out` 一样用 `mori_shmem_create_tensor` 分配）；
- 发送缓冲区是普通显存，只有本机读写。

aiter 给 TP 版 MegaMoE 写的 `SdmaComm` 是同样的组合（它的数据放在自己的 hipIpc arena 里）。这里没有复用 `SdmaComm` 的 arena，因为对称堆在目标机器上已经是跑通的路径。

**源码事实**：MORI 的 SDMA 信号槽本身是用 `hipMalloc` 加 hipIpc 共享的，不是 VMM 窗口。按这里的参数建 communicator 时，MORI 只预留一段地址空间，不建窗口（它只在需要 GDA 信号、计数器或 barrier 时才建）。

为什么不把数据也搬进 CCO 窗口，理由集中在 2.5。这一节先讲两种显存各是怎么来的。

MORI 里有三种“让别的 GPU 能直接读写的显存”，名字容易混，这里用到的是第一种：

| | `mori.shmem` 对称堆 | CCO 窗口 | torch 对称内存的 MORI 后端 |
|---|---|---|---|
| 怎么用 | `mori_shmem_create_tensor` | `Communicator.alloc_mem` 加 `register_window` | `symm_mem.set_backend("MORI")` 后 `symm_mem.empty`、`rendezvous` |
| 显存怎么分配 | 初始化时每个 rank 申请一整块堆并清零（默认的静态堆模式），缓冲区从里面切 | HIP VMM：建 communicator 时只预留一段地址空间，每次 `alloc_mem` 才申请这一块的显存并映射进去 | HIP VMM，由 torch 持有 |
| 大小在哪里定 | 整块堆：进程启动前的环境变量 `MORI_SHMEM_HEAP_SIZE`，默认 4 GiB，用不用都占着，不够时分配失败。每个缓冲区：`mori_shmem_create_tensor(shape)` | 地址空间：`Communicator.init(per_rank_vmm=...)`，向上取整到 4 GiB，不占显存。每个缓冲区：`alloc_mem(size)`，向上取整到 VMM 的粒度 | `symm_mem.empty(shape)` |
| 对端怎么映射 | hipIpc 句柄 | 映射进 CCO 的统一地址空间 | `rendezvous` 时注册成 CCO 窗口，所以底下就是第二种 |
| 对端地址怎么来 | 主机端的 `shmem_ptr_p2p`，每个缓冲区存一张按 rank 的地址表给 kernel | 算出来的：自己的地址加“rank 号之差 × 固定步长”，不用表 | `buffer_ptrs`，就是 CCO 算出的地址 |
| 受 2.5 第 3 条那几个环境问题影响 | 否 | 是 | 是 |
| 谁在用 | 上游的 gfx942 MegaMoE，这个分支 | MORI 的 SDMA 示例（教程例 7、10 到 12），aiter 的跨节点 MegaMoE | 教程例 9；需要 torch 2.9 以上 |

教程例 8 是另一种组合：用 torch 默认选用的对称内存后端分配，再用 `register_external_window` 注册成 CCO 窗口。

**CCO 怎么预留地址，什么时候才占显存。** 两种内存都要调用方给出每个缓冲区的大小，区别在显存什么时候占。CCO 把“地址”和“显存”分成两步（**源码事实**，MORI main `8516c1f8` 的 `src/cco/cco_init.cpp`）：

1. **预留地址。** `Communicator.init(nranks, rank, uid, per_rank_vmm=N)`：每个进程用 `hipMemAddressReserve` 预留一段连续的虚拟地址，长度是“同机的 rank 数 × N”。N 向上取整到 4 GiB；Python 封装的默认值就是 4 GiB，传 0 时取这块 GPU 的显存总量。第 r 个 rank 用其中第 r 格，从 `flat_base + r × per_rank_size` 开始。这一步不占显存，所以 N 可以放心给大。
2. **占显存。** `comm.alloc_mem(size)`：size 向上取整到 VMM 的粒度，在自己那一格里找第一个放得下的空位，`hipMemCreate` 申请这么多显存，`hipMemMap` 映射到那个位置，`hipMemSetAccess` 授权。显存到这一步才占，占的就是这一块的大小。
3. **让对端看见。** `comm.register_window(ptr, size)` 是集合操作：各 rank 交换这一块的句柄，把每个对端的那一块映射到“对端那一格、同样的偏移”上。那是对端的显存，本机不多占。偏移相同，靠的是各 rank 按同样的顺序申请同样的大小。
4. **用。** 对端的地址是算出来的：`自己的地址 + (对端号 − 自己的号) × per_rank_size`，kernel 里不用查表。
5. **还。** `close()` 做 `hipMemUnmap` 和 `hipMemRelease`；预留的地址到 communicator 销毁（`hipMemAddressFree`）才放。

所以“用多少分配多少”说的是第 2 步：显存按每次 `alloc_mem` 的大小占，和 `per_rank_vmm` 无关。教程例 10 里 `per_rank_vmm` 传的是窗口大小的两倍加 64 MiB（MORI 会取整到 4 GiB），随后的 `alloc_mem(self.window_bytes)` 才占显存，大小正好是控制区加输入加输出。对称堆默认是进程初始化时先占一整块，再从里面切。

下面这个脚本把五步各走一遍，每一步之后打印这块 GPU 的显存占用相对起点的变化（`torch.cuda.mem_get_info`，也就是驱动报的数）。它只依赖 torch 和 MORI，两张卡就能跑，和 MegaMoE 无关。分支里没有这个文件，存成 `cco_reserve_commit.py` 就能用：

```python
"""MORI CCO：预留地址和占用显存是两步。--shmem 换成 mori.shmem 的对称堆作对照。

    torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py                    # 两块各 1 GiB
    torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py --sizes 1024 256   # 两块大小不同
    torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py --shmem            # 对称堆

每一步之后，各 rank 打印自己那块 GPU 的显存占用相对起点的变化（驱动的数字）。
"""

import argparse
import os
import sys

import torch
import torch.distributed as dist

GiB, MiB = 1 << 30, 1 << 20


def cco(rank, world, say, sizes):
    from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements, Communicator, UniqueId
    from mori.tensor_utils import from_gpu_ptr

    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)

    # 1. 预留地址：本进程预留 world × 64 GiB 的虚拟地址。不占显存。
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=64 * GiB)
    say("Communicator.init(per_rank_vmm=64 GiB)")

    # 2. 占显存：每次 alloc_mem 申请这么多显存，映射到自己那一格里下一个空位。
    #    各 rank 按同样的顺序申请同样的大小，所以偏移一致。
    a = comm.alloc_mem(sizes[0] * MiB)
    say(f"alloc_mem({sizes[0]} MiB)")
    b = comm.alloc_mem(sizes[1] * MiB)
    say(f"alloc_mem({sizes[1]} MiB)")

    # 3. 让对端看见（集合操作）：把每个对端的 a 映射到“对端那一格、同样的偏移”。
    #    那是对端的显存，本机不多占。
    win = comm.register_window(a.ptr, a.size)
    say("register_window(a)")

    # 4. 对端的地址是算出来的，不查表。
    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    dc = comm.create_dev_comm(reqs)
    slot = dc.flat_base + dc.lsa_rank * dc.per_rank_size  # 我这一格的起点
    peer = (rank + 1) % world
    peer_a = a.ptr + (peer - dc.lsa_rank) * dc.per_rank_size  # 对端的 a 在本进程里的地址
    print(
        f"[rank {rank}] 预留 {dc.lsa_size} 格 x {dc.per_rank_size // GiB} GiB，起点 {dc.flat_base:#x}；"
        f"a 在本格偏移 {a.ptr - slot:#x}，b 在 {b.ptr - slot:#x}；rank {peer} 的 a 在 {peer_a:#x}",
        flush=True,
    )

    # 验证：本 GPU 的 kernel 直接写下一个 rank 的显存，对方读到。
    mine = from_gpu_ptr(a.ptr, (1024,), torch.int32)
    mine.zero_()
    torch.cuda.synchronize()
    dist.barrier()
    from_gpu_ptr(peer_a, (1024,), torch.int32).fill_(100 + rank)
    torch.cuda.synchronize()
    dist.barrier()
    writer = (rank - 1) % world
    ok = bool((mine == 100 + writer).all())
    print(f"[rank {rank}] rank {writer} 写进来的值：{'对' if ok else '不对'}", flush=True)

    # 5. 归还：close 解除映射并释放这一块（hipMemUnmap、hipMemRelease）；
    #    预留的地址到 communicator 销毁才放。
    del mine
    dc.close()
    win.close()
    b.close()
    a.close()
    say("win / b / a .close()")
    comm.destroy()
    say("comm.destroy()")
    return ok


def shmem(rank, world, say, sizes):
    import mori.shmem as ms

    # 整块堆在这里申请并清零：MORI_SHMEM_HEAP_SIZE，默认 4 GiB。
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    say(f"shmem 初始化（堆 {os.environ.get('MORI_SHMEM_HEAP_SIZE', '默认 4G')}）")

    # 张量从堆里切，显存不再变。
    t = ms.mori_shmem_create_tensor((sizes[0] * MiB,), torch.uint8)
    say(f"mori_shmem_create_tensor({sizes[0]} MiB)")
    u = ms.mori_shmem_create_tensor((sizes[1] * MiB,), torch.uint8)
    say(f"mori_shmem_create_tensor({sizes[1]} MiB)")

    # 对端的地址：每个（张量，对端）问一次主机端的 shmem_ptr_p2p，kernel 用的是存下来的表。
    peer = (rank + 1) % world
    peer_t = ms.shmem_ptr_p2p(t.data_ptr(), rank, peer)
    print(f"[rank {rank}] t 在 {t.data_ptr():#x}；rank {peer} 的 t 在 {peer_t:#x}", flush=True)
    del t, u
    dist.barrier()
    ms.shmem_finalize()
    say("shmem_finalize()")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--shmem", action="store_true")
    parser.add_argument("--sizes", type=int, nargs=2, default=[1024, 1024], metavar="MiB")
    args = parser.parse_args()
    local = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local)
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.zeros(1, device="cuda")  # 先把 HIP 上下文建好，再取起点

    def used():
        torch.cuda.synchronize()
        free, total = torch.cuda.mem_get_info()
        return (total - free) / GiB

    base = used()

    def say(step):
        dist.barrier()  # 各 rank 都做完这一步再读数
        print(f"[rank {rank}] {step:<40} 显存 {used() - base:+.3f} GiB", flush=True)

    ok = (shmem if args.shmem else cco)(rank, world, say, args.sizes)
    dist.barrier()
    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
```

**本机实测**（2 × MI355X，ROCm 7.2.0，MORI main `8516c1f8`；只列 rank 0，rank 1 的数字相同）：

```text
$ torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py
[rank 0] Communicator.init(per_rank_vmm=64 GiB)   显存 +0.000 GiB
[rank 0] alloc_mem(1024 MiB)                      显存 +1.000 GiB
[rank 0] alloc_mem(1024 MiB)                      显存 +2.000 GiB
[rank 0] register_window(a)                       显存 +2.002 GiB
[rank 0] 预留 2 格 x 64 GiB，起点 0x739a8fe00000；a 在本格偏移 0x0，b 在 0x40000000；rank 1 的 a 在 0x73aa8fe00000
[rank 0] rank 1 写进来的值：对
[rank 0] win / b / a .close()                     显存 +2.016 GiB
[rank 0] comm.destroy()                           显存 +0.016 GiB

$ torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py --shmem
[rank 0] shmem 初始化（堆 默认 4G）               显存 +4.004 GiB
[rank 0] mori_shmem_create_tensor(1024 MiB)       显存 +4.004 GiB
[rank 0] mori_shmem_create_tensor(1024 MiB)       显存 +4.004 GiB
[rank 0] t 在 0x7e6453e00400；rank 1 的 t 在 0x7e6353c00400
[rank 0] shmem_finalize()                         显存 +4.002 GiB
```

和上面五步对得上的：

- 预留了 2 × 64 GiB 的地址，显存没动；两次 `alloc_mem` 各多占 1 GiB，正好是申请的大小；`register_window` 把对端的 1 GiB 映射进来，本机只多 2 MiB。
- b 紧跟在 a 后面（偏移 0x40000000 就是 1 GiB）；rank 1 的 a 比 rank 0 的 a 高出正好一格（64 GiB）。
- 对称堆那一组：初始化时一次占 4 GiB，之后建张量不再变。

和预期不一样的有两件，都是这个 ROCm 版本上的实际情况：

- **`close()` 之后驱动报的占用没有降，`comm.destroy()` 之后才降回去。** 按源码，`close()` 已经调了 `hipMemUnmap` 和 `hipMemRelease`；占用为什么不降，我没有查下去。另外试了两种情形：没注册过窗口的一块，`close()` 之后再申请同样大小，占用不再增加；注册过窗口的一块，`close()` 之后再申请，占用继续增加。对称堆类似，`shmem_finalize()` 之后也没有降。所以在 ROCm 7.2.0 上，“按需占用”成立，“用完就还”只在 communicator 销毁时成立。别的 ROCm 版本没有试。
- **两块大小不同时直接失败。** `--sizes 1024 256` 跑了 8 次，8 次都失败：5 次死在第二个 `alloc_mem`（`ccoMemAlloc: hipMemSetAccess failed after retries: 1 (invalid argument)`），3 次死在 `register_window`（`ccoWindowRegister: hipMemSetAccess PE 0 failed after retries: 1`）。两块等大的 3 次都通过。这就是 2.5 第 3 条里 ROCm 7.0 到 7.2.x 的那个 bug：按 MORI 的 known-issues，授权时 HIP 要求这一次的大小正好等于“从第一块起连续几块的大小之和”，所以等大的能过，不等大的过不了。教程例 10 只申请一块，碰不到。

`mori.shmem` 也有按需占用显存的模式：`MORI_SHMEM_MODE=vmm_heap`，预留 16 GiB 地址空间（同样由 `MORI_SHMEM_HEAP_SIZE` 改），按 64 MiB 一块申请。这个包用不了它。**源码事实**（MORI main `8516c1f8`）：主机端的 `shmem_ptr_p2p` 只换算静态堆范围内的地址（`src/shmem/memory.cpp` 的 `ShmemPtrP2p`），别的地址返回 0，而 `host.py` 的 `peer_table()` 靠它取每个 rank 的地址。它底下同样是 HIP VMM，按 known-issues 的说法，建在 HIP VMM 上的都受 2.5 第 3 条的内核问题影响；这一点我没有验证。

### 2.4 把缓冲区换成 CCO 窗口，会不会让 SDMA 更快

不会。有两条证据。

**源码事实**：窗口版的 put 只是把“窗口加偏移”解析成两个地址，然后调用地址版的 put。C++ 里 `ccoSdma::put` 直接转给 `putPtr`（`include/mori/cco/cco.hpp`），FlyDSL 的封装也一样（`mori/cco/device/flydsl/handles.py`）。这个分支链接的 `cco_sdma_put_ptr_rsig__thread` 就是 `putPtr` 的一个实例。所以拷贝引擎收到的命令完全相同，区别只在两个地址背后的显存是怎么分配、怎么共享的。

**本机实测**（8 × MI355X，不是 gfx942）：`op_tests/multigpu_tests/bench_sdma_backends.py` 用同一个 kernel 在不同来源的显存之间做同样的 put。8 个 rank 同时互发，每个对端连发 8 个 put（轮流发在 2 个队列上），每格是 100 次的平均，单位是每条链路 GB/s：

| 每次 put | CCO 窗口到 CCO 窗口 | 对称堆到对称堆 | 普通显存到对称堆（本分支的组合） | 普通显存到 CCO 窗口 |
|---|---|---|---|---|
| 0.25 MiB | 26.6 | 27.0 | 26.8 | 26.6 |
| 0.5 MiB | 37.1 | 37.4 | 37.2 | 37.1 |
| 1 MiB | 45.3 | 45.6 | 45.4 | 45.2 |
| 2 MiB | 50.7 | 50.9 | 50.8 | 50.8 |
| 4 MiB | 55.6 | 55.7 | 55.7 | 55.6 |

表里的数字是单条链路的（一个 rank 到一个对端），是在 56 条链路同时满载时量的；一个 rank 的总发送量是它的 7 倍。“对称堆到对称堆”只是对照，上游和这个分支都不是这样搬的。要放进对称堆的只有别的 GPU 要写进来的缓冲区；搬运的源头只有本机读，用普通显存就行。上游的分发本来就是“普通显存到对称堆”：量化后的输入是普通的 torch 张量，由计算单元写进对端对称堆里的 `recv_a`。这个分支的发送缓冲区同理。把它也放进对称堆没有好处，还要占那块固定大小的堆（默认 4 GiB；DeepSeek-V4.1-Flash 的 large_M 原有的缓冲区加上落地缓冲区，容量 8192 时是 2.5 GiB，16384 时是 5.0 GiB，见第 12 节）。

四种组合在每个尺寸上最多相差 1.5%，重复一遍的结果和上表相差不超过 0.2。torch 对称内存的 MORI 后端没有测：测试环境里没有编出它的扩展。按 MORI 自己的说明，它底下就是 CCO 窗口。

所以“数据放在哪种内存里”对 SDMA 的速度没有影响。这是没有做“整个 MegaMoE 搬进 CCO”这个对比的原因之一，其余的见 2.5。

CCO 的 SDMA 接口里还有几样这个分支没用的东西，它们也改变不了量级：

- **引擎侧等待**（`post_wait_mem_put_ptr`，教程例 12）：把“等一个标志再搬”交给拷贝引擎。MORI 在 gfx950 上量到的差别是每次固定 1.5 到 3 微秒，它自己的结论是“真正的好处是没有计算单元在等”。这条路径里本来就没有计算单元在等，发 put 的是刚算完那个单元的 workgroup。能省的只有它发货的那几微秒，代价是标志要放进 CCO 窗口，put 的地址和长度也要提前在规划时算好。
- **攒一批再敲门铃**（Aggregate 加 commit）：同一个队列连发多个 put 时才有用。这里每个单元对每个对端只发一个。
- **一个命令两个目的地**（`put_broadcast`）：MORI 量到目的地在对端时反而更慢。

在 MI300X 上想亲自确认这一节，直接跑上面那个脚本。它顺带能查 2.5 第 3 条的内核问题：按 known-issues 讲的机理，有问题的机器上目的地在 CCO 窗口里的两列应当掉到 PCIe 的水平，对称堆那两列不受影响。这一点我没有见过实际的样子：做测量的两台机器都是 6.8 内核，两种内存的数字一样，应当没有这个问题（容器里看不到内核的配置文件）。

### 2.5 不采用 CCO 窗口的理由

先分清两样东西。**CCO communicator** 这个分支是用的：SDMA 队列和信号槽都向它借。**CCO 窗口**（用 HIP VMM 分配、映射进统一地址空间的显存，也叫 CCO VMM）没有用：数据都留在 `mori.shmem` 对称堆和普通显存里。这一节把“为什么不把数据搬进 CCO 窗口”的理由集中列出来，2.3 和 2.4 是依据。

| | 理由 | 依据 | 性质 |
|---|---|---|---|
| 1 | 要的功能都不依赖 CCO 窗口 | SDMA 的 put 只认两个地址；gemm1 直接读对端写进来的缓冲区、gemm2 直接写对端，对称堆上已经是这样 | 源码事实 |
| 2 | 速度没有差别 | 2.4 的实测；MORI 自己量的带宽 | gfx950 上的实测，gfx942 上待确认 |
| 3 | 多出对内核、驱动、ROCm 版本的要求 | MORI 的 known-issues；其中一个在本机复现了 | 文档，加一条本机实测 |
| 4 | 要动已经跑通的路径 | 上游三条路径都建在对称堆上 | 判断 |
| 5 | 它真正的好处只有显存管理，对这个包分量不大 | 第 12 节的内存表；2.3 的实测 | 判断 |

**1. 要的功能都不依赖 CCO 窗口。**

- **SDMA。** put 只认源地址和目的地址（2.4 的源码事实），地址背后是哪种显存它不管。它需要的队列和信号槽来自 CCO communicator，而建 communicator 不必建窗口。
- **通信和计算叠在一起。** MORI 的教程例 10 用 CCO 窗口演示“边搬边算”，但这个性质来自“计算直接读写别的 GPU 能写的显存”，不来自窗口。上游的 gfx942 MegaMoE 在对称堆上已经做到：gemm1 直接在对端写进来的 `recv_a` 上读，不再拷一遍；gemm2 的收尾直接把结果加进源 rank 的 `out`，落地合并则是直接写进源 rank 的落地缓冲区。

**2. 速度没有差别。**

- SDMA：2.4 的表，四种内存组合在每个尺寸上最多差 1.5%。
- kernel 直接写对端：MORI 的 known-issues 在 8 × MI355X 上量的带宽，对称堆（EPv1）是分发 345、合并 377 GB/s，CCO 窗口（EPv2）是 340、390 GB/s。
- 两组数字都是 gfx950 上的。MI300X 上跑一遍 `bench_sdma_backends.py`（第 13 节）就能确认。

**3. 多出对内核、驱动和 ROCm 版本的要求。** 对称堆走 hipIpc，没有已知问题。CCO 窗口有三个，都记在 MORI 的 known-issues 里（MORI 仓库的 `.claude/skills/known-issues/SKILL.md`）：

- **内核和 amdgpu 驱动的组合。** 用 HIP VMM 分配、再授权给对端的缓冲区，在某些机器上会被钉进主机内存，“写对端”实际变成写主机内存，流量掉到一条 PCIe 的水平。MORI 量到的是 36、54 GB/s（正常是上面的 340、390），也见过 EPv2 直接卡住，过程中没有任何报错。要同时满足两个条件才会中招：内核编译时没开 `CONFIG_DMABUF_MOVE_NOTIFY`，并且装的 amdgpu 驱动带着对这个选项的检查（DKMS 6.16.13 有，一个 7.2.0 的预发布版本没有）。它点名的内核有两个：Ubuntu 22.04 自带的 5.15，和在 MI308X 机器上见到的 Alibaba Cloud Linux 3 的 5.10.134。这是内核的编译选项，不是版本号的问题。目标机器是不是这种组合还不知道。查法有三种：那份文档附带的探测程序 `vmm_peer_probe.cpp`（几秒钟）；2.4 的脚本（有问题时目的地在 CCO 窗口的两列会掉下去）；MORI main 建 communicator 时也会顺带看内核有没有 `CONFIG_PCI_P2PDMA`（通常和上面那个选项同有同无），没有就打一条警告。
- **ROCm 7.0 到 7.2.x：`hipMemSetAccess` 的 bug。** 同一段预留地址里映射了几块大小不同的窗口时，第一块之后的授权报 invalid argument。known-issues 说单节点的 CCO 通常还能过，出问题的是跨节点。**本机（ROCm 7.2.0，单节点）用 2.3 的脚本就能复现**：两块大小不同，8 次全部失败。MegaMoE 的缓冲区大小各不相同（第 12 节），在这些 ROCm 版本上要搬进 CCO 窗口，就得先并成一整块再自己切，或者按 known-issues 的办法重编 clr。7.14 起修好了。
- **ROCm 7.2.x：VMM 的分配不理会“不经缓存”的标志**，CCO 窗口落在普通的显存池里。一个 GPU 轮询别人写进来的标志时要多等，MORI 量到 CCO 的合并因此慢 10 到 15 微秒。mega kernel 里这样的轮询很多（每个块的到达计数、几组握手标志）。按这个机理，它们搬进 CCO 窗口后在 7.2.x 上也会变慢；这一点我没有验证。对称堆不走 VMM，没有这个问题。7.14 起修好了。

这个分支只建 communicator、不建窗口，这三个问题都在窗口那条路径上，所以碰不到：本机就是 ROCm 7.2.0，`sdma` 方式的功能测试全部通过（第 14 节）。

**4. 要动已经跑通的路径。** 上游 gfx942 MegaMoE 的主路径、small_M、large_M 都建在对称堆上，在目标机器上是跑通的。换内存的代码量不大：这个包里接触 `mori.shmem` 的只有 `host.py` 的 `symmetric()`、`peer_table()` 两个函数和三处 `shmem_barrier_all()`，kernel 拿到的都是地址，不用动。但换完之后三条路径都要在 gfx942 上重新验证，而按第 1、2 条，换不来功能，也换不来速度。

**5. 它真正的好处只有显存管理，对这个包分量不大。**

- 好处是真的：显存按每次 `alloc_mem` 的大小占，不用在进程启动前用 `MORI_SHMEM_HEAP_SIZE` 估一个总量。对称堆是初始化时占一整块，估小了分配失败，估大了白占。默认的 4 GiB 是 MORI 的默认值，不是 MegaMoE 定的。aiter 的跨节点 MegaMoE 建在 CCO 窗口上，按容量自己算大小，它的文档写明不需要这个环境变量。
- 对这个包的分量：large_M 的缓冲区在构造时按容量一次分完，之后不增不减，“按需”省下的只是堆里用不到的那部分。DeepSeek-V4.1-Flash、容量 8192、`sdma` 方式要 2.54 GiB 对称堆（第 12 节），默认的 4 GiB 里有 1.5 GiB 用不到；容量 16384 要 5.03 GiB，环境变量非设不可。
- 归还也不比对称堆强：本机实测，`close()` 之后驱动报的占用不降，到 communicator 销毁才还（2.3）。

**什么时候该重新考虑。**

- EP 跨节点。对称堆给的直接地址（`shmem_ptr_p2p`）只在同机有效；aiter 的跨节点 MegaMoE 就是建在 CCO 窗口上的。
- 要和 torch 对称内存（MORI 后端）共用缓冲区。
- 显存紧到要按需占用，并且目标机器是 ROCm 7.14 以上、内核带 `CONFIG_DMABUF_MOVE_NOTIFY`。这时第 3 条不成立，剩下的是第 4 条的验证成本。

### 2.6 分发那一半要不要用 SDMA

**结论：这一版不做。分发有 SDMA 的机会，但要不要做，等 MI300X 上的两项测量再定；真要做，也不是把搬运者换成拷贝引擎这么简单，得连前端一起重做。** 理由概括成四条，依据在后面：

1. 字节少一半。分发送的是 FP8，每条链路上的字节是合并的 52%。
2. 分发本来就和计算叠着。发的是 16 个专职的 workgroup，不是算力的主体；只把搬运者换成拷贝引擎，MI300X 上最多拿回 5% 的算力（MI308X 上 20%）。合并正相反：发的是 gemm2 的收尾，算完才发，叠不起来，这才是 SDMA 在合并上有文章可做的原因。
3. 大批量时分发的快慢不是限制。上游量过：生产者加倍、或者让生产者发得更快，大批量反而更慢；有收益的是几百个 token 的调用。
4. gfx950 上分发换成 SDMA 的原型（MORI 教程例 13）确实快了 1.1 到 1.5 倍，但收益有一大部分来自一起重做的前端，不只是拷贝引擎。

| | 合并（这个分支做了） | 分发（没做） |
|---|---|---|
| 送的东西 | BF16 的结果行，每个 rank 480 MiB | FP8 的行加缩放系数，每个 rank 248 MiB |
| 现在谁在发 | gemm2 的收尾，也就是算力的主体 | 16 个专职的生产者 workgroup |
| 现在是否和计算叠着 | 否 | 是 |
| SDMA 的收益从哪来 | 计算单元不等链路 | 腾出生产者的算力；更大的一块来自重做前端 |
| 预期有利的批量 | 大批量 | 几百到两千个 token |
| 要改的地方 | Down 的收尾，加规划和求和 | 行布局、量化、GateUp 的放行条件、两个规划 kernel |

（表里的字节数是 DeepSeek-V4.1-Flash、每 rank 8192 个 token。）gfx942 上没有任何数据，下面是源码和别处的测量。

**字节数。** 分发送的是 FP8：每条路由 H 字节的行，加 H/128 个 FP32 的缩放系数，再加 8 字节的专家号和权重。DeepSeek-V4.1-Flash、每 rank 8192 个 token 时，每个 rank 是 248 MiB，每条链路每个方向 31 MiB，是合并（480 MiB、60 MiB）的 52%。

**谁在发。** 这是和合并最大的不同。合并的原子加由 gemm2 的收尾发出，也就是算力的主体在发，SDMA 的收益来自让它们不等链路。分发由 16 个专职的生产者 workgroup 发（`large_m/host.py` 的 `_PRODUCERS`）。整个 kernel 大约每个 CU 一个 workgroup，MI300X 是 304 个，MI308X 是 80 个；其余的 workgroup 同时在算已经到齐的块，生产者发完也转去算。所以分发本来就和计算叠着。换成拷贝引擎，最多拿回这 16 个 workgroup 在发送期间的算力：MI300X 上是 5%，MI308X 上是 20%。

**上游留在代码注释里的两条测量。**

- 生产者从 16 个加到 32 个（8 × MI300X，DeepSeek-V4-Flash，冷权重）：每 rank 512 个 token 时快 3% 到 5%，8192 个和全部路由压到一个 rank 时慢 2% 到 4%（`large_m/host.py`）。
- 让生产者发得更快（上一批的写还没落地就取下一批）：整体更慢。注释给的原因是最前面几个块的 GateUp 会碰上更多的内存和功耗争用（`large_m/mega.py`）。

也就是说，大批量时分发的快慢不是限制，发得更快反而和计算抢资源；分发速度起作用的是几百个 token 的调用。PR #8530 也说大批量是计算受限的。拷贝引擎搬的是同样的字节，内存上的争用不会因为换了搬运者而消失。

**gfx950 上的参照。** MORI 的教程例 13（`examples/cco/python/13_flydsl_mega_moe_stage1_sdma`，原型）把 MegaMoEV2 第一阶段的分发换成了 SDMA。8 × MI355X，DeepSeek-V4.1-Flash 的层，第一阶段（量化、分发、gemm1）相对 aiter 的加速：

| 每 rank token | 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|
| 加速 | 1.32 | 1.49 | 1.33 | 1.42 | 1.18 | 1.11 |

教程例 11 给合并做的同类原型（glm52 的层，FP8 回传，对应 aiter #7196），第二阶段加合并相对 aiter：128 个 token 时 0.71，512 时 0.78，2048 时 1.01，4096 时 1.12，8192 时 1.23，16384 时 1.35。两边的形状相反：合并的 SDMA 在大批量赢、小批量输；分发的在中小批量赢得多，大批量收窄。

例 13 的加速不全来自拷贝引擎，它同时重做了前端。按它自己的分项：

- 每个 token 对每个目的 rank 只发一次，接收端用一张行号表间接读。top-6 均匀落在 8 个 rank 上时，一个 token 平均去 4.43 个 rank，字节比“每条路由发一次”少 26%。这一条和 SDMA 无关，直接写也能用，但接收端同样要改成间接读。
- 量化和打包合成一步，直接写进发送缓冲区。它改进这一步的写法后，8192 时端到端省 78 微秒。
- 不跑 aiter 的规划 kernel，规划并进发送端；小批量时连这一步也省掉，256 时再省 12 微秒。
- 接收端按块到齐的先后调度；8192 时省 62 微秒。
- 它也记了代价：最前面的块要等最慢的那个对端的第一段落地，从发出 put 到落地是 70 到 85 微秒。大批量时两边跑的是同一个 gemm1，加速有上限。

**在 gfx942 large_M 上做要改什么。**

- 目的端的行布局。现在同一个专家的行里，各个源 rank 轮流占一行（`comm._mega_row`），一个源 rank 发来的行在 `recv_a` 里不连续，而拷贝引擎一次只能搬连续的一段。要么改成专家内按源 rank 分段（每个源、每个专家一次 put）；要么像例 13 那样每个源一整段，GateUp 通过行号表间接读。只有后一种能同时拿到“每个 token 只发一次”。
- 发送端多一遍写：行要先按目的 rank 排进本机的发送缓冲区，现在生产者是读一行就直接写到对端。large_M 的 `forward` 本来有一个单独的量化 kernel，让它直接写发送缓冲区可以抵掉这一遍。
- GateUp 的放行条件：现在等的是 `arrived[块]` 这个计数（生产者每写完一条路由加一），要换成等 SDMA 的信号。
- `ep_prep`、`ep_plan` 两个规划 kernel 要跟着改。

**在 MI300X 上先量什么，怎么判断**（我的建议；MI300X 上没有实测，命令在第 13 节第四步）：

1. **总时间对分发速度敏不敏感。** 把生产者的个数（`large_m/host.py` 的 `_PRODUCERS`，默认 16）改成 8 和 32，各跑一遍每 rank 512、1024、2048、8192 个 token。这是最便宜的探针：生产者越多分发越快，不用改 kernel。
   - 512 到 2048 这几档，32 个比 16 个快 3% 以上：这几档还在等分发，分发的 SDMA 值得做原型。
   - 32 个不比 16 个快：16 个时分发已经不是限制，换成拷贝引擎只剩“腾出生产者的算力”这一份（MI300X 上至多 5%），不做。8 个比 16 个慢多少，只说明离“不够用”还有多远。
   - 这个探针有一个局限：加生产者同时多占了 CU，拷贝引擎不占。所以“32 个更慢”严格说只证明靠加生产者不行；要把拷贝引擎也排除，还得结合上游的第二条测量（不加 CU、只让生产者发得更快，整体也更慢）。
   - MI355X 上顺带跑过一遍（gfx950，256 个 CU；数字在第 15 节）：8 个比 16 个慢 8% 到 12%（512 到 2048）和 3%（8192），32 个比 16 个慢 0.2% 到 3.4%，按上面的读法是第二种情形。这和上游在 MI300X 上量到的（512 时 32 个快 3% 到 5%）不一样，所以 MI300X 上要重新量。
2. **这几档在实际负载里占多少时间。** 合并的 SDMA 针对大批量，分发的针对几百到两千个 token，两者不重叠，要分开看。大部分 extend 步如果都接近容量（8192），分发的 SDMA 就算有效也没有多少可省。
3. **MI308X 单独看。** 它只有 80 个 CU，16 个生产者占 20%，同样的测量可能给出不同的结论。

如果判断下来要做，按例 13 的经验，工作量明显比合并大，顺序应当是：先做“每个 token 对每个目的 rank 只发一次”（字节少 26%，不依赖 SDMA，直接写也能用），再把搬运者换成拷贝引擎。

## 3. 三种合并方式

| | `atomic`（默认） | `store` | `sdma` |
|---|---|---|---|
| gemm2 收尾对每行做什么 | BF16 原子加到源 rank 的 `out` | 写到源 rank 的落地缓冲区 | 写到本机发送缓冲区；自己的行和每个队列最后几块的行直接写落地缓冲区 |
| 谁跨 GPU 搬 | 计算单元 | 计算单元 | 拷贝引擎（少部分是计算单元） |
| 求和 | 原子加的同时完成，BF16 逐次舍入，顺序不定 | 源 rank 用 FP32 按槽位顺序求和，舍入一次 | 同 `store` |
| 结果是否每次相同 | 否（取决于到达顺序） | 是 | 是，且和 `store` 逐位相同 |
| 需要 MORI 的 SDMA | 否 | 否 | 是 |
| 多占的内存 | – | 落地缓冲区 | 落地缓冲区加发送缓冲区 |

一个用较后的方式构造的实例也能跑排在它前面的方式（`set_large_m_combine`），方便同一个实例上交替对比。

## 4. 数据怎么摆

### 4.1 落点

每个 rank 有一块落地缓冲区 `land`，`[Tcap × topk, H]` 的 BF16。一个 rank 自己的全部路由在里面各占一行，按全局专家号排序：

```
落点(路由 r) = cs[专家(r)] + route_idx[r]
```

- `route_idx[r]`：这条路由在“本 rank 去往同一个专家的路由”里排第几。这是 `ep_prep` 已经算好的。
- `cs[g]`：本 rank 去往专家号小于 g 的路由总数。这是新增的规划 kernel 算的。

这样摆有一个关键性质：**目的 rank 上任意一段连续的排序块，回给同一个源 rank 的行，在源 rank 的落地缓冲区里是连续的一段。** 理由有两条，都出自现有代码：

1. 目的 rank 的排序块按专家号顺序排列（`ep_prep` 里专家从 256 行的边界开始，依次排）。
2. 同一个专家的行里，同一个源 rank 的路由按 `route_idx` 递增出现（`comm._mega_row`：各个源轮流出一行，对固定的源来说位置随 `route_idx` 严格递增）。

拷贝引擎一次只能搬一段连续内存，有了这个性质，一批块回给一个源 rank 只要一次搬运。这个性质还依赖“没有路由被丢弃”，large_M 的接收缓冲区按最坏情况开，本来就保证这一点。

发送端把落点写进排序 ID。原来排序 ID 的低位是 token 号，现在是落点；高位仍然是源 rank 号和槽位号。Down 收尾的寻址逻辑不用改：地址 = 表[源 rank] + 落点 × 行字节数。

落点最多 Tcap × topk 个，容量 16384、top-8 时是 17 位，加上 3 位 rank 号，放得进排序 ID 的 24 位。

### 4.2 发送缓冲区

`send`，普通显存。每个源 rank 在里面占一段，段内的顺序和它落地缓冲区里的顺序一致。每次调用由规划 kernel 按 rank 号顺序分段。

### 4.3 一张表

Down 的收尾原本就按“64 项 int64”的范围读一张表（`pOutTable`），原子加方式下里面是每个 rank 的 `out` 地址，只用到前 world_size 项。落地合并把它换成一张真有 64 项的表，mega kernel 的参数列表一个也没加：

| 表项 | 内容 | 何时写 |
|---|---|---|
| `[0, NPES)` | 每个源 rank 的行该写到哪：落点 0 对应的地址 | 每次调用，规划 kernel |
| `[8, 8 + NPES)` | 这个源 rank 的行是否走发送缓冲区和 SDMA | 每次调用，规划 kernel |
| `[16, 16 + NPES)` | 每个 rank 的落地缓冲区在本进程里的地址（“直接写”用的一组） | 构造时 |
| 24 到 30 | MORI 设备句柄、`cs`、`route_idx`、计数器、累计发送数、发送缓冲区、锁的地址 | 构造时 |

第一组的“落点 0 对应的地址”有三种取值：自己的落地缓冲区（源就是本 rank）；对端落地缓冲区映射到本进程的地址（直接写）；或者“发送缓冲区里这一段的起点，减去这个源 rank 的行在它落地缓冲区里的起始落点”。第三种算出来可能在缓冲区之前，但加上实际落点后一定落在段内。

## 5. 一次调用的流程

```
ep_prep        不变：数路由、交换计数、算 route_idx
ep_plan        不变：发送清单、排序块
landing_plan   新增：算 cs、填表的每次调用部分、清零计数器          （1 个 workgroup）
ep_mega        改动：发送端写落点；Down 写行而不是原子加；sdma 时边算边发
sdma_finish    新增（sdma）：互报已发数量，等信号槽到数，再互相确认     （1 个 wave）
 或 ep_finish  不变（store）：互相告知“我写完了”
landing_reduce 新增：每个 token 的几行求和，写进 out               （每个 token 1 个 workgroup）
```

全部在当前 stream 上依次发起，主机不读任何显存内容，所以和原来一样可以被 CUDA graph 捕获。

## 6. 边算边发（`sdma`）

mega kernel 有 8 个任务队列，每个队列负责连续的一段排序块，块按两个一对来排任务。在此之上：

- **发货单元**：一个队列里连续的 `ship_blocks` 个块（默认 2，最后一个单元可以不满）。
- **计数**：每个 Down 任务收尾写完、等自己的写落到内存之后，给所在单元的计数器加一。
- **收尾的 workgroup**：把计数器加到“块数 × 每块的 Down 任务数”的那个 workgroup 负责发货。它先扫一遍这个单元的排序 ID，用 LDS 原子操作求出每个源 rank 的最小落点和行数（根据 4.1 的性质，这就是连续的一段）。然后 lane p 负责 rank p：行数不为零且该源走 SDMA，就发一个 put，从发送缓冲区搬到对端的落地缓冲区。
- **一个 SDMA 队列同一时刻只有一个发货者**：每个 SDMA 队列一把自旋锁，由 lane 0 持有。aiter 现有的 SDMA 用法也是轮流发，它的注释说 MORI 在同一队列并发 put 时丢过信号。锁放在进程级的 `SdmaQueues` 里，多个层共用。每个对端默认只建 2 个 SDMA 队列，8 个任务队列分摊着用：到同一个对端只有一条链路，多建队列并不增加带宽，而 MORI 的源码显示每个引擎上的队列名额有限，建多了有创建失败的风险。
- **不会死锁**：mega kernel 的规则是“任务只等本队列票号更低的任务”。发货者等的锁，持有者只可能在等拷贝引擎腾出队列空间，不等任何任务。

写发送缓冲区用的是 `global_store_dword … sc0 sc1 nt`，也就是直接写穿到内存，和这个包里写对端用的缓存位相同。拷贝引擎读的是内存而不是 GPU 的缓存，所以计数之前必须等写落地（`s_waitcnt vmcnt(0)`）。

**每个队列最后几个块不走 SDMA**（`tail_blocks`，默认 4）。原因：mega kernel 里 Down 比 GateUp 晚两对块，所以每个队列最后 4 个块的 Down 运行时，这个队列已经没有 GateUp 可以和它叠在一起。如果这些行也交给拷贝引擎，搬运要等它们算完才开始，会在 kernel 结束后拖出一段纯等待。所以规则是：一个发货单元只要碰到队列的最后 `tail_blocks` 个块，整个单元就改成直接把行写到对端的落地缓冲区（和 `store` 一样），写和算是叠着的。实现上只是让这些 Down 任务查表时用第三组表项而不是第一组。默认值取的就是 Down 落后的块数。附带的效果是：块很少的小调用会自动全部走直接写，不付 SDMA 的固定开销。

## 7. 怎么知道收齐了（`sdma`）

用的是 MORI 的“带远端信号的 put”：每个 put 落地之后，拷贝引擎在同一个队列上紧接着给对端的信号槽加一。信号槽按（发送者，队列）编号，从 communicator 建立起只增不清。

麻烦在于接收方不知道这次调用该等多少个 put：对方发了几个取决于对方的块怎么分单元、哪些单元里有自己的行。做法是不让接收方算，而是让发送方报：

- 每个 rank 保存一个累计数 `sent[对端][队列]`：从建立 communicator 起一共向它发了多少个 put。发货者每发一个就加一。
- mega kernel 结束后，`sdma_finish` 把自己的累计数写给每个对端，然后用现有的 `FFLAG` 握手告诉对方“我发完了”，并等所有对端也这么说。
- 然后对每个（对端，队列）等自己的信号槽达到对方报来的累计数。达到了就说明别人发给我的 put 全部落地。
- 最后再互相确认一轮：每个 rank 告诉所有 rank“我收齐了”，并等所有 rank 都这么说。这样一个 rank 的调用返回时，它自己发出去的 put 也已经落地，没有任何东西还在路上（原子加方式本来就有这个性质）。

累计数和信号槽都在显存里，主机不参与，不需要每次调用的基数，也不需要两块缓冲区交替。communicator 和 `sent` 按（GPU，rank 数，队列数）建一份，进程内的各层共用，所以层与层之间不会数错。

零长度的 put 在 MORI 里是空操作、不发信号，所以行数为零时不发也不计数。

## 8. 发送缓冲区放不下时

发送缓冲区按 `send_slack × Tcap × topk` 行来开（默认 2 倍，也就是路由均匀时实际用量的两倍多）。规划 kernel 按 rank 号顺序分段，哪个源 rank 的行放不下，这次调用它的行就改走 `store` 的方式：表里它那一项填对端地址，发货者跳过它。每个 rank 各自决定自己这边，接收方不需要知道行是怎么来的。

所以任何路由分布下结果都是对的，只是放不下的那部分退回直接写。`send_slack` 设成 `world_size − 1` 就是最坏情况的大小，永远不回退。

## 9. 求和

`landing_reduce`：每个 token 一个 workgroup，每个线程负责 8 列。先算出这个 token 每个槽位的落点，再把 topk 行连着读出来，FP32 累加，按就近取偶舍入成 BF16 写进 `out`。没有路由的槽位读到的是零，所以没有路由的行输出全零，不需要事先清零。读落地缓冲区用的是 `sc0 sc1`（绕过本 GPU 的缓存），因为这些行是对端的计算单元或拷贝引擎写的。

和原子加相比，数值上的差别只有舍入：原子加每加一次舍入一次且顺序不定，这里只舍入一次。

## 10. 代码改动

全部在 `aiter/ops/flydsl/kernels/mega_moe_gfx942/` 下，另加测试和 bench。

| 文件 | 改动 |
|---|---|
| `large_m/sdma.py`（新） | 规划、收尾等待、求和三个 kernel；mega kernel 里用的发货逻辑 `ship_emitter`；`SdmaQueues`（建 MORI communicator、核对队列数、读初始信号槽）；参数和容量检查 |
| `large_m/down.py` | `down_task_emitter(..., combine="store")`：收尾的原子加换成写，其余完全相同；可选的 `table_offset` 用来选表 |
| `large_m/mega.py` | 发送端在排序 ID 里写落点；Down 任务结束后调用发货逻辑；主机端传表。`combine="atomic"` 时生成的 kernel 和 PR 相同 |
| `large_m/host.py` | `LargeMRuntime(combine=...)`：分配缓冲区、填表、按方式走不同的 kernel 序列；`set_combine` |
| `mega_moe.py` | `MegaMoEGfx942(large_m_combine=...)`、`set_large_m_combine`、环境变量默认值 |
| `op_tests/multigpu_tests/test_mega_moe_gfx942.py` | `--combine store sdma`：新方式作为额外路径参加现有全部用例，并新增逐位对比；默认的层换成 DeepSeek-V4.1-Flash |
| `op_tests/multigpu_tests/bench_mega_moe_gfx942.py` | 新配置 `sglang+store`、`sglang+sdma`，`--mtpr`，`--model`；默认的层换成 DeepSeek-V4.1-Flash |
| `op_tests/multigpu_tests/bench_sdma_backends.py`（新） | 同样的 SDMA put 在对称堆、CCO 窗口、普通显存之间的带宽对比（2.4 节）。不依赖 MegaMoE |

链接的 MORI 设备函数只有两个，和 aiter 现有的 SDMA 用法相同：`cco_sdma_put_ptr_rsig__thread` 和 `cco_sdma_signal_slot`。

## 11. 开关和参数

构造参数（每个 rank 必须一致）：

```python
MegaMoEGfx942(..., large_m_enabled=True, large_m_combine="sdma")   # "atomic" | "store" | "sdma"
mega.set_large_m_combine("atomic")                                 # 之后的调用换方式
```

`large_m_combine` 不传时取环境变量，所以不改 sglang 也能打开：

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `AITER_MEGA_GFX942_COMBINE` | `atomic` | large_M 的合并方式 |
| `AITER_MEGA_GFX942_SDMA_SHIP_BLOCKS` | 2 | 每个发货单元的块数（2 的幂，至少 2）。均匀路由、EP8、H = 5120 时每块约 320 KiB 每对端，2 就是每次 put 约 0.6 MiB |
| `AITER_MEGA_GFX942_SDMA_TAIL_BLOCKS` | 4 | 每个队列最后几个块直接写对端（碰到它们的单元整个直接写）。0 是全部走 SDMA |
| `AITER_MEGA_GFX942_SDMA_SEND_SLACK` | 2 | 发送缓冲区行数，以 Tcap × topk 为单位 |
| `AITER_MEGA_GFX942_SDMA_QUEUES` | 2 | 每个对端的 SDMA 队列数（1、2、4、8）。2 是 MORI 自己的默认值；mega kernel 的 8 个任务队列共用它们，任务队列 q 发在第 q mod 队列数 个上 |

这几个环境变量是为了做实验方便。PR #8530 里原有的两个 MegaMoE 环境变量开关已经随主干一起去掉了，如果这条路径要进主干，应当改成显式参数。

**`MORI_ENABLE_SDMA=1` 仍然是必需的，只是不用你来设。** MORI 只在这个变量打开时才肯建 SDMA 队列（建几个由 communicator 的参数给，aiter 会传）；选了 `sdma` 之后，aiter 在建 CCO communicator 的那一小段里替你把它设成 1，建完恢复原状。所以启动命令和 sglang 的环境里都不用写它。

**源码事实**（MORI main `8516c1f8`）：MORI 在每个 `Context` 对象构造时读一次这个变量，之后不再读（`src/application/context/context.cpp`）；每个 CCO communicator 自带一个 `Context`（`src/cco/cco_init.cpp`）。`SdmaQueues` 建 communicator 的那一段包在 `aiter/ops/communication.py` 的 `_mori_env()` 里：这个变量没设时临时设成 1，退出时恢复。aiter 的 `SdmaComm` 用的是同一个函数。`mori.shmem` 自己的 `Context` 在这之前已经建好，那时变量还没设，所以对称堆的传输方式不变，仍然是直接写。

**本机实测**（MI355X，第 14 节的第二轮）：环境里这个变量的三种状态，各跑了一遍带 `sdma` 的测试。

| 环境里的 `MORI_ENABLE_SDMA` | 结果 |
|---|---|
| 不设（推荐） | 通过，`sdma` 确实发出了 put。第 14 节的测试都是这样跑的 |
| 进程启动前设成 1（MORI 的示例和 aiter 的跨节点 MegaMoE 要求这样设） | 通过，put 的个数和不设时相同。按源码，区别是 `mori.shmem` 初始化时就把同机的传输方式定成 SDMA 并建好队列，CCO communicator 之后复用它们；这个包的 kernel 不调用 `mori.shmem` 的设备端搬运函数，所以对它没有用处 |
| 显式设成 0 | aiter 不覆盖它。MORI 先打一行 `no SDMA queues will be created (MORI_ENABLE_SDMA is not enabled; sdmaQueueCount=2)`，随后 8 个 rank 都报 `RuntimeError: combine='sdma': MORI SDMA setup failed`，不会卡住。aiter 这条报错只说“MORI 建了 0 个队列”，没有点名这个变量，原因要看前面 MORI 那一行 |

另一个前提也在 MORI 这一边：编译时带 `BUILD_CCO_SDMA=ON`（默认就是），而且不早于 2026-10-16 的 MORI #786，这个分支链接的两个设备函数是它加的。

## 12. 内存开销

large_M 一个实例的量，DeepSeek-V4.1-Flash（EP8，H = 5120，384 个专家，top-6），按 `large_m/host.py` 的分配算出：

| max_tok_per_rank | 原有缓冲区（对称堆） | 落地缓冲区（对称堆） | 对称堆合计 | 发送缓冲区（默认 2 倍） | 发送缓冲区（最坏情况，7 倍） |
|---|---|---|---|---|---|
| 2048 | 0.56 GiB | 0.12 GiB | 0.68 GiB | 0.23 GiB | 0.82 GiB |
| 4096 | 1.07 GiB | 0.23 GiB | 1.30 GiB | 0.47 GiB | 1.64 GiB |
| 8192 | 2.08 GiB | 0.47 GiB | 2.54 GiB | 0.94 GiB | 3.28 GiB |
| 16384 | 4.09 GiB | 0.94 GiB | 5.03 GiB | 1.88 GiB | 6.56 GiB |

“原有缓冲区”是原子加方式本来就占的对称堆（`recv_a`、`recv_scale`、`down_ids`、`recv_w`、`out`）。新增的是后面几列：`store` 只要落地缓冲区，`sdma` 再加发送缓冲区。发送缓冲区是普通显存，不占对称堆。原有的普通显存（gemm1 的输出等）是 0.26 / 0.49 / 0.96 / 1.89 GiB，没有变。

别的层按行宽和 top-k 换算：落地缓冲区和发送缓冲区正比于 top-k × H。MiMo-V2.6-Flash（H = 4096，256 个专家，top-8）是上表的 16/15，对称堆合计是 0.69 / 1.35 / 2.66 / 5.29 GiB。

**`MORI_SHMEM_HEAP_SIZE` 要按“对称堆合计”来设**，并把进程里别的实例加上：sglang 的实例同时带 small_M，它的固定槽位另占对称堆，DeepSeek-V4.1-Flash、128 个 token 时是 0.30 GiB（按 `protocol.py` 的 `small_sym_layout` 算的）。MORI 默认的 4 GiB，容量 8192 时够用（2.54 加 0.30）；容量 16384 时连原子加方式都不够（4.09 GiB）。测试脚本默认设 16G，bench 脚本默认设 8G。

## 13. 在 MI300X / MI325X 上怎么测

前提：

- MORI 带 SDMA（`BUILD_CCO_SDMA=ON`，默认就是），并且不早于 2026-10-16 的 MORI #786。`MORI_ENABLE_SDMA` 不用自己设，aiter 会设（第 11 节）。可以先跑 `python3 op_tests/multigpu_tests/test_mori_smoke.py`，其中 `cco_sdma` 一项按这里的方式建 communicator。它只说明 communicator 建得起来，不检查队列数，也不发任何搬运。
- 队列实际建了几个由 `SdmaQueues` 检查：MORI 建少了（没有 SDMA 时是 0）会在所有 rank 上报 RuntimeError。但如果 MORI 在创建硬件队列时失败，它会直接退出进程，没有 Python 异常。默认的 2 个是 MORI 自己的默认值；如果还是这样退出，把 `AITER_MEGA_GFX942_SDMA_QUEUES` 设成 1 再试。
- EP 的各个 rank 就是 torch.distributed 的 world（sglang 和测试脚本都是这样）。
- `MORI_SHMEM_HEAP_SIZE` 够大（见第 12 节的表；测试脚本默认设 16G，bench 脚本默认设 8G，两个默认值对下面的命令都够）。
- 测试脚本和 bench 脚本默认的层就是 DeepSeek-V4.1-Flash，下面的命令不用写 `--model`。

可以先花一分钟看这台机器上 SDMA 本身的带宽，以及 CCO 窗口有没有 2.5 第 3 条的内核问题（不需要 gfx942 的 kernel，任何 8 卡机器都能跑；它每个 rank 只申请一块窗口，碰不到同一条里 `hipMemSetAccess` 的问题，ROCm 7.2.0 上也能跑）：

```bash
python3 op_tests/multigpu_tests/bench_sdma_backends.py
```

第一步，正确性。新方式会参加现有的每一个用例（和 fp32 参考值比，容差不变），另有逐位对比：

```bash
python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py --combine store sdma
```

逐位对比（`test_landing_combines`）检查三件事：`store` 和 `sdma` 的输出完全相同；每行只有一个槽位权重非零时，三种方式的输出完全相同；`sdma` 确实发出了 put。每次被检查的调用之前，落地缓冲区先填满 NaN，所以漏掉的行、求和时还没到的行都会显形。容量 1000 的那组实例把 `TAIL_BLOCKS` 设成 0（否则它们每个队列只有几块，全在“尾部”里，根本不走 SDMA），满容量的实例用默认值。

第二步，性能。同一个实例上交替跑三种方式：

```bash
python3 op_tests/multigpu_tests/bench_mega_moe_gfx942.py \
    --configs sglang sglang+store sglang+sdma sglang#2 \
    --cases extend:2048 extend:4096 extend:8192 --mtpr 8192
```

`sglang` 是现在的原子加，`sglang#2` 是它的重复，用来看测量噪声。跑一遍不到一分钟。

`--trace` 能带上真实的路由倾斜，但 trace 要从 sglang 里录，而 DeepSeek-V4.1-Flash 还不能在 sglang 里用 megamoe 跑（见第三步），所以目前只有合成的 `--cases`（均匀路由）可用。

建议扫的参数（都加 `AITER_MEGA_GFX942_SDMA_` 前缀）：`SHIP_BLOCKS` 取 2、4、8；`TAIL_BLOCKS` 取 0、2、4、8；`QUEUES` 取 1、2、4、8；容量 16384 也跑一次。

怎么读结果：

- `store` 比 `atomic` 慢多少，就是“先收后加”的净代价。
- `sdma` 比 `store` 快多少，就是拷贝引擎带来的收益。`sdma` 要比 `atomic` 快，后者必须大于前者。
- `TAIL_BLOCKS=0` 明显变慢是正常的，那是 kernel 结束后等最后一批搬运的时间。
- MI355X 上这个层的结果是 `sdma` 没有比 `store` 快（第 15 节）。gfx942 上如果也是这样，把 `TAIL_BLOCKS` 调大（8、16）看 `sdma` 是不是单调地向 `store` 靠拢：是的话，说明在这个层上拷贝引擎搬的每一块都是净亏的，不用再扫别的参数。

第三步，sglang 里试。**DeepSeek-V4.1-Flash 目前做不了这一步**：按 PR #8530 的说明，它的 DSpark draft MoE 层（128 个专家，top-3）还不支持，sglang 不能用 megamoe 跑它，它只有算子级的测试。等这一层支持之后，做法是：所有 rank 的进程设 `AITER_MEGA_GFX942_COMBINE=sdma`。**同时要设 `SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR`**，否则 decode 也走 large_M，每步只有几个 token 也要付规划和求和的固定开销。即使设了，混合步里 token 很少的调用仍然走 large_M，这时由于块少，行基本都走直接写，但规划和求和两个 kernel 的开销还在。

第四步，给“分发要不要用 SDMA”（2.6）取数：看总时间对分发速度敏不敏感。生产者的个数是 `large_m/host.py` 里的常量，要是 8 的倍数；8 个时容量不能超过 10922（top-6）。下面的改法只在 aiter 是从这个源码树做的可编辑安装时生效：

```bash
F=aiter/ops/flydsl/kernels/mega_moe_gfx942/large_m/host.py
for n in 8 16 32; do
    sed -i "s/^_PRODUCERS, _LAG = .*/_PRODUCERS, _LAG = $n, 2/" $F
    python3 op_tests/multigpu_tests/bench_mega_moe_gfx942.py --configs sglang sglang#2 \
        --cases extend:512 extend:1024 extend:2048 extend:8192 --mtpr 8192
done
git checkout $F
```

读法见 2.6 末尾。改成 32 个之后不要拿测试脚本当回归跑：`test_capacity_checked_before_allocation` 断言容量 32768 必须被拒绝，而这个上限跟着生产者数走（32 个、top-6 时是 43690），那一项会失败。bench 不受影响。

## 14. 验证了什么，没验证什么

**在 8 × MI355X 上验证过（架构探测伪装成 gfx942），前后两轮，是两台不同的机器。** MI355X 上 FP8 的 MFMA 按 OCP 格式读操作数，和 gfx942 的 FNUZ 不同，所以输出和 fp32 参考值对不上，只能做方式之间的对比。

第一轮（2026-12-01，开发时）验证的内容：

- `sdma` 和 `store` 的输出在所有用例里逐位相同。
- 每行只有一个非零权重时，`atomic`、`store`、`sdma` 逐位相同。
- 普通权重下，新方式和 `atomic` 只差舍入（最大偏差是行均方根的 7%，`atomic` 自己两次运行之间能差到 19%）；新方式两次运行逐位相同；没有路由的行输出全零。
- 覆盖的情形：DeepSeek-V4.1-Flash 的层，以及 H = 4096、256 个专家的层（top-6，和 MiMo-V2.6-Flash 的 top-8）；EP8 和 EP4；a8w4 和 a8w8；各 rank 行数不等、有空 rank、有 padding 行；全部路由压到 rank 0（触发发送缓冲区回退）；容量 1000 到 16384（后者是宽地址 kernel）；`SHIP_BLOCKS` 2 到 16、`TAIL_BLOCKS` 0 到 8、`QUEUES` 1 到 8、`SEND_SLACK` 0.25 和 7；两个实例共用 SDMA 队列；连续多次调用。每种参数组合都在“全部走 SDMA”和默认尾部设置下各跑过。
- PR 自带的测试脚本加 `--combine store sdma` 完整跑通，包括 CUDA graph 捕获和回放。这一项是用一个不在分支里的本机脚本跑的，它把和 fp32 参考值比较的容差关掉了，原因同上。bench 脚本的新配置也跑通了。

第二轮（2026-12-02）换了一台机器，用默认的层 DeepSeek-V4.1-Flash 把第 13 节的命令照着跑。环境：8 × MI355X，Linux 6.8，ROCm 7.2.0，torch 2.9.1，MORI main `8516c1f8`，FlyDSL 0.5.3；a8w4。

| 跑了什么 | 结果 |
|---|---|
| 第 13 节第一步的命令（`--combine store sdma`，其余默认：直接调用和 CUDA graph 回放，容量 1000、2048、16384，均匀路由和全部压到 rank 0） | 147 项检查全部通过。逐位对比 6 组全部相同；一个 rank 在两次调用里发出的 put，各组最多是 186、264、266、740、2616、6102 个 |
| 同一个测试，EP4（`--world 4`；只跑直接调用，容量 1000 和 2048） | 96 项全部通过 |
| 同一个测试，生产者改成 8 个、32 个（只跑直接调用，容量 1000 和 2048） | 各 96 项通过。32 个时跳过了 `test_capacity_checked_before_allocation`，原因见第 13 节第四步 |
| 同一个测试，环境里把 `MORI_ENABLE_SDMA` 设成 1、设成 0（上面几行都没有设） | 设成 1：96 项通过。设成 0：所有 rank 立即报 RuntimeError，符合预期（第 11 节） |
| 第二步的 bench 命令 | 跑通（3 遍，每遍 132 次调用）。数字在第 15 节 |
| 第四步的 bench 命令，生产者 8、16、32 个 | 跑通。数字在第 15 节 |
| `bench_sdma_backends.py` | 跑通（3 遍），落错位置的字节数是 0。这台机器间歇有别的负载，每一遍都有几格偏低；每格取三遍里最高的，和 2.4 的表相差不超过 0.3 GB/s |
| 2.3 的 CCO 示例脚本 | 两块等大时通过；两块不等大时 8 次全部失败，是 ROCm 7.2.0 的 `hipMemSetAccess` 问题（2.5 第 3 条） |

这一轮同样是用不在分支里的本机脚本跑的，它做三件事：

- 架构探测答 gfx942，并让 `MegaMoEGfx942` 接受 256 个 CU。kernel 仍然按真实的设备 gfx950 编译。
- kernel 之外生成的 FP8（测试的预量化，aiter 的 per_1x128 量化）按 OCP 编码，但标成 FNUZ 类型交给这一层。这一条是必须的：这一层只收 FNUZ 类型的张量，而 gfx950 的 MFMA 会把真正的 FNUZ 字节 0x7F、0xFF（每个量化组里绝对值最大的那个数）读成 NaN。kernel 自己的转换用的是硬件指令，在这台机器上写出的本来就是 OCP。
- 和 fp32 参考值比较的容差关掉，原因同第一轮。不依赖参考值的检查都在：没有路由的行是零，带 NaN 的行保持 NaN，有路由的行不能出 NaN，落地合并逐位对比。

这一轮确认了一件上一版只能按源码推断的事：`sdma` 方式建的 CCO communicator（不建窗口）在 ROCm 7.2.0 上能用。a8w8 这一轮没有跑：测试脚本把它的权重量化成真正的 FNUZ，本机脚本没有处理。

**SDMA 的速度和内存来源无关**，第一台 MI355X 上量的，第二台上重复过，见 2.4 节。

**按 gfx942 目标编译通过（只编译不运行）。** 用 FlyDSL 的 `COMPILE_ONLY` 加 `FLYDSL_GPU_ARCH=gfx942`，MORI 的设备 bitcode 也按 gfx942 生成。三个模型的层、两种权重格式、宽窄地址、EP8 和 EP4，mega kernel 一共编了 45 个变体。对比汇编：

- `combine="atomic"` 时和 PR 原版逐条指令相同（DeepSeek-V4-Flash，a8w4，容量 8192：8639 条）。
- `store` 版把 64 处 `global_atomic_pk_add_bf16` 一对一换成 `global_store_dword … sc0 sc1 nt`，多出约 100 条指令（发送端查落点）。
- `sdma` 版再多约 1300 条（发货逻辑和内联进来的 MORI put）。
- 全部 45 个变体里，MFMA 数量都没变；寄存器溢出的读写没有一处落在乘加循环里；没有任何 barrier 落在按 lane 分叉的分支里。

**另请一个独立的复核过了一遍代码和这份文档。** 它没有发现会算错或卡死的问题，并用一个 CPU 模型验证了 4.1 的连续性和分段、发货单元、尾部的逻辑（3456 种情形）。它指出的测试盲区、报错路径和文档错误已经改掉。

**没有验证的：**

- gfx942 硬件上的一切：正确性、SDMA 队列能否建起来、拷贝引擎写对称堆、信号行为、性能。也包括 FNUZ 编码的 FP8：MI355X 上喂给 kernel 的都是 OCP 编码的字节。
- 写发送缓冲区用的缓存位（`sc0 sc1 nt`）在 gfx942 上是否足以让拷贝引擎读到最新数据。gfx950 上是对的；gfx942 上这个包写对端用的是同样的位，但“本机写、拷贝引擎读”这个组合没有先例。如果第 13 节第一步的逐位对比失败，先怀疑这里。
- MI308X（4 个 XCD）：这台机器伪装不了，一次也没跑过。
- 性能。第 15 节 MI355X 上的数字只是功能验证时顺带看到的：不是 gfx942，机器上还间歇有别的负载。
- sglang 端到端。

## 15. 已知限制和风险

- **可能更慢。** 见 2.2 的账，gfx942 上没有数据。MI355X 上用默认的层量到的就是略慢（见本节末尾）。
- **只有实例级的开关。** 一个实例的所有 large_M 调用用同一种方式（或由调用方显式切换）。没有“按这次调用的规模自动选”，因为选择必须所有 rank 一致，而各 rank 的行数不同。`TAIL_BLOCKS` 让小调用自动不用 SDMA，但规划和求和的开销还在。
- **多占内存**，见第 12 节。
- **SDMA 队列建好后不释放。** MORI 的硬件队列要到进程退出才回收。`SdmaQueues.close()` 只释放 communicator 和信号槽，而且没有接到 `MegaMoEGfx942` 上。
- **队列建不起来时可能直接退出进程**，见第 13 节的前提。
- **依赖 torch.distributed 的 world 等于 EP 的 rank 集合**，用来广播 communicator 的 id。不满足时构造会报错。
- **收尾的行是一个 dword 一个 dword 写的**，沿用了原子加的排布（每条指令两行 × 128 字节）。写本机内存其实可以用更宽的指令，没有做。

### MI355X 上顺带看到的数字

这些数字来自 2026-12-02 做功能验证的那台机器：8 × MI355X，是 gfx950 不是 gfx942（256 个 CU，不是 304 个），架构探测是伪装的，链路和拷贝引擎都和 MI300X 不同，机器上还间歇有别的负载。**它们不能当作 gfx942 的预期。** 放在这里只为说明两件事：这份实现在默认的层上跑得起来，没有量级上的性能缺陷；`sdma` 不一定更快，这一点不只是账面上的担心。

**三种合并方式。** 第 13 节第二步的命令：DeepSeek-V4.1-Flash，a8w4，容量 8192，均匀路由；每次调用单独计时，取最慢的 rank、三轮的中位数，每档 43 次调用。单位是微秒，括号里是相对 `atomic`。同一条命令跑了三遍，表里是其中一遍：

| 每 rank token | `atomic` | `store` | `sdma`（默认参数） | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 1187 | 1200（+1.1%） | 1223（+3.0%） | 1186 |
| 4096 | 1908 | 1915（+0.4%） | 1940（+1.7%） | 1905 |
| 8192 | 3379 | 3403（+0.7%） | 3395（+0.5%） | 3380 |

三遍合起来，`store` 是 +0.4% 到 +1.9%；`sdma` 在 2048 是 +3.0% 到 +3.2%，4096 是 +1.7% 到 +1.9%，8192 是 +0.5% 到 +1.9%（另有一遍的 8192 那一格被干扰了，不算）。也就是说，**在这台机器上、用这个层，`sdma` 没有比原子加快，也没有比 `store` 快。**

对照：同一台机器、同一条命令，把层换成 H = 4096、256 个专家、top-6 的（`--model DeepSeek-V4-Flash`），两遍里 `sdma` 是 −1.4% 到 −1.9%、−1.8% 到 −2.0%、−6.0% 到 −6.1%，和第一轮那台机器上量到的（−1.8%、−2.3%、−6.2%）一致。所以差别来自层的形状，不是机器，也不是代码退化。原因没有查。

**参数的影响**（同一台机器、同一个层，每个设置只跑了一遍；相对同一遍里的 `atomic`，三个数依次是 2048、4096、8192）：

| 设置 | `sdma` | 同一遍里的 `store` |
|---|---|---|
| `TAIL_BLOCKS=0`（全部走 SDMA） | +13.5% / +9.1% / +4.6% | +1.2% / +0.6% / +0.9% |
| `TAIL_BLOCKS=2` | +5.5% / +3.8% / +1.9% | +1.1% / +0.5% / +1.3% |
| 默认（`TAIL_BLOCKS=4`，`SHIP_BLOCKS=2`） | +3.0% / +1.7% / +0.5% | +1.1% / +0.4% / +0.7% |
| `TAIL_BLOCKS=8` | +2.1% / +1.2% / +0.8% | +1.2% / +0.5% / +0.9% |
| `SHIP_BLOCKS=4` | +2.6% / +2.9% / +1.2% | +1.3% / +0.6% / +0.9% |

走 SDMA 的块越多越慢，尾部留得越多越接近 `store`：在这台机器上、用这个层，拷贝引擎搬的每一块都是净亏的。`SHIP_BLOCKS=8`、`QUEUES=1`、`QUEUES=8` 这三遍被别的负载打断了（同一遍里 `atomic` 自己的两次测量能差到几倍），不列；`QUEUES` 没被打断的几格和默认值没有差别。

**生产者个数的探针**（第 13 节第四步的命令，2.6 用；`atomic`，三个进程分开跑，各一遍，括号里是相对 16 个）：

| 每 rank token | 8 个 | 16 个（默认） | 32 个 |
|---|---|---|---|
| 512 | 835（+8%；它的重复是 907） | 771 | 778（+0.9%） |
| 1024 | 930（+12.3%） | 828 | 856（+3.4%） |
| 2048 | 1317（+11.7%） | 1179 | 1192（+1.1%） |
| 8192 | 3510（+3.4%） | 3393 | 3399（+0.2%） |

这些数字里只有“不留尾部会明显变慢”是结构性的，换一种硬件应当仍然成立。其余的，包括 `sdma` 相对 `atomic` 是快是慢、生产者多少个合适，都要在 gfx942 上重新量。

## 16. 后续可以做的

按我估计的价值排：

1. 先测。如果 `store` 相对 `atomic` 的代价就已经很大，SDMA 很难翻盘，后面的都不用做。
2. 求和并进下一步。求和 kernel 单独读一遍落地缓冲区；如果下游本来就要读 `out`（比如残差相加），可以合成一遍。
3. 收尾改用 16 字节的写，减少指令数。
4. 按调用规模自动选方式：所有 rank 在 `ep_prep` 之后都知道完整的计数矩阵，可以在显存里做一个一致的决定，让不该跑的那个 kernel 空转退出。
5. FP8 回传：字节减半，对 `sdma` 和 `store` 都有效。这次按要求没做。
6. 分发那一半的 SDMA：针对的是中小批量，和上面几条不重叠。先按 2.6 末尾的办法量出中等批量的调用对分发速度有多敏感，再决定做不做。

不在这个单子上的：把缓冲区搬进 CCO 窗口（理由在 2.5），以及改用引擎侧等待（2.4 末尾）。
