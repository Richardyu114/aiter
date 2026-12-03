# MegaMoEGfx942 large_M：合并回传改用 SDMA（实验）

设计文档。对应分支 `gfx942_megamoe_cco`：在 aiter main 上先 cherry-pick 了 PR #8530 的 30 个提交，再加上本文描述的改动。

**状态（2026-12-02）**：在一台 8 × MI300X（gfx942）的机器上实测过，层是 DeepSeek-V4.1-Flash。正确性：PR 自带的测试加上两种新方式全部通过，没有改代码（第 14 节）。性能：**在这台机器上两种新方式都没有收益。** a8w4、每 rank 2048 到 8192 行时，`sdma` 比现在的原子加慢 2% 到 5%，`store` 慢 1% 到 2%；到 16384 行 `sdma` 才比原子加快 1% 左右。a8w8 时 `sdma` 在 8192 行上快 1% 左右，到 16384 行又不快了（第 15 节）。把缓冲区从对称堆换成 CCO 窗口也试过，速度一样，显存没有省，同样没有收益（第 17 节）。默认行为不变，新路径要显式打开。第 14 节逐条列出验证了什么、没验证什么。

**数据来源**：本文的实测数字都来自这台 MI300X（Linux 6.8，ROCm 7.2.0，amd_mori 1.2.5）。第 13 节建议的测量，除了第三步（sglang 里试，DeepSeek-V4.1-Flash 目前做不了）和带 trace 的 bench，都在它上面做了。早先版本里在 MI355X 上伪装架构做的功能验证和顺带量到的数字，已经被这些实测取代，不再保留。引用别处在 MI355X 上的测量（MORI 的文档和教程、aiter #7196）时在原处注明，只作参照。

**2026-12-02 的修订**：测试脚本和 bench 脚本默认的层换成 DeepSeek-V4.1-Flash。文档新增或重写的是：2.3（CCO 怎么预留地址、什么时候才占显存，带一个能直接跑的脚本和实测输出）、2.5（不采用 CCO 窗口的理由，以及在 MI300X 上把缓冲区搬进 CCO 窗口的对比实验的摘要）、2.6（分发要不要用 SDMA，以及 MI300X 上的生产者探针）、第 11 节里 `MORI_ENABLE_SDMA` 的说明。

**2026-12-03 的修订**：新增第 17 节（附录），收齐“把缓冲区搬进 CCO 窗口”这个实验的材料：补丁的 diff 全文、跑法，以及正确性、速度、显存的全部数字。结论是在这台 MI300X 上换成 CCO 窗口没有收益。2.5 末尾原来的实验小节缩成摘要。17.7 是之后的一轮复测：这台机器上 CCO 窗口拿到的是经缓存的显存（MORI 的那个已知问题在这里成立），但 MegaMoE 的速度和显存的种类无关；测试自带的计时里窗口慢 8% 的那一格，原因是 Python 的垃圾回收落在了计时里。

**范围**：目前只关注 kernel 本身的性能，也就是算子级的测试和 bench。sglang 框架里的集成测试（第 13 节第三步）先不做。

**模型**：本文的流量、内存和命令都按 DeepSeek-V4.1-Flash 的层来写：H = 5120，I = 2304，384 个专家，top-6，EP8 时每个 rank 48 个专家。两个脚本的默认值也是它。引用别处在其他层上量的数据时，在原处注明。

## 1. 做了什么，没做什么

large_M（大批量路径）现在的合并是：gemm2 的收尾把每条路由的结果用 BF16 原子加直接加进源 rank 的输出。这份改动给它加了两种可选的合并方式，统称“落地合并”：

- `store`：gemm2 把每条路由的结果行**写**（不是加）到源 rank 的一块“落地缓冲区”里，所有行到齐后，源 rank 把每个 token 的几行加起来。传输仍然是 kernel 自己对对端显存做写。它是对照组：只把“加”换成“写再求和”，不换搬运方式。
- `sdma`：gemm2 把结果行写进**本机**的发送缓冲区，按“回到哪个 rank”排好；每算完一批，由 SDMA 拷贝引擎搬到源 rank 的落地缓冲区；到齐后同样由源 rank 求和。

没做的：

- **FP8 回传**：按要求不做，回传的仍是 BF16。
- **把缓冲区搬进 CCO 窗口**：没做，理由集中在 2.5（背景在 2.3、2.4）。在 MI300X 上用一个不合入的补丁试过一次，没有收益，补丁和数据在第 17 节。本文说的“用 CCO”只指向 MORI 的 CCO communicator 借 SDMA 队列和信号槽。
- **分发（dispatch）那一半**：不动，仍是生产者 workgroup 直接写对端。要不要也换成 SDMA，结论和依据见 2.6。
- **主路径和 small_M**：不动。

名词：一条**路由**是（token，槽位）到一个专家的一次计算；**源 rank** 是这个 token 所在的 rank；**目的 rank** 是专家所在的 rank。合并就是把目的 rank 算出的结果行送回源 rank 并按 token 求和。

## 2. 为什么是这个方案

### 2.1 SDMA 换掉的是什么

现在的做法里，Down（gemm2）任务的收尾对每一行发 BF16 原子加，目标是源 rank 的 `out`。发起这些原子加的 wave 要不要等链路、等多久，PR 没有给数据。gfx950 上有人量过类似结构：aiter #7196 的说明里说，MegaMoEV2 第二阶段里“写对端”约占四分之一，而且因为是从 gemm2 收尾里发出的，没法和计算叠起来。那是另一种芯片上另一个实现的数字，这里只是动机的来源。MI300X 上实测到的比例小得多：让计算单元完全不写对端，mega kernel 在每 rank 8192 行时只快 4%，2048 行时看不出差别（第 15 节的分阶段计时）。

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

**MI300X 上的实测**（分阶段计时，第 15 节）：这个规模下一次调用是 5.1 毫秒（冷权重），其中 mega kernel 4.7 到 4.8 毫秒。新增的求和是 0.16 毫秒，规划 0.01 毫秒。换来的是：

- 把原子加换成写（`store`）：mega kernel 快 0.06 到 0.12 毫秒（1% 到 3%）。
- 计算单元完全不写对端（`sdma`，不留尾部）：mega kernel 比 `store` 的再快 0.12 毫秒，但收尾要多等 0.18 毫秒，让最后一批搬运落地。
- 按默认留尾部的 `sdma`：mega kernel 和 `store` 的一样快，收尾多等 0.04 到 0.05 毫秒。

结果是这个规模上 `store` 净慢 1.3%，默认的 `sdma` 慢 2.6%（bench 脚本三种方式轮换着跑，三遍的平均；让它们各自单独跑是 +0.6% 和 +4.6%），都没有赚回求和的 0.16 毫秒。每 rank 2048 和 4096 行时两种新方式同样更慢（`store` 2% 左右，`sdma` 2% 到 3%）；只有到每 rank 16384 行，`sdma` 才比原子加快 1%。

**解读**：这台机器上、这个层上，计算单元花在“写对端”上的时间是 mega kernel 的 4% 左右（不留尾部的那一遍里：原子加换成写省 0.06 毫秒，再完全不写对端省 0.12 毫秒，合计 0.18 毫秒），和求和的 0.16 毫秒相抵，再付上等最后一批搬运的时间，SDMA 就没有赚头。求和读 480 MiB、写 80 MiB 只用 0.16 毫秒，相当于每秒读 3 TB，本身没有多少可以再省的。`store` 这个对照组就是为了把“求和的代价”和“SDMA 的收益”分开看。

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

**实测**（2 × MI300X，ROCm 7.2.0，amd_mori 1.2.5；只列 rank 0，rank 1 的数字相同；第一条命令跑了三遍，显存的数字每遍都一样）：

```text
$ torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py
[rank 0] Communicator.init(per_rank_vmm=64 GiB)   显存 +0.000 GiB
[rank 0] alloc_mem(1024 MiB)                      显存 +1.000 GiB
[rank 0] alloc_mem(1024 MiB)                      显存 +2.000 GiB
[rank 0] register_window(a)                       显存 +2.002 GiB
[rank 0] 预留 2 格 x 64 GiB，起点 0x7f08e7e00000；a 在本格偏移 0x0，b 在 0x40000000；rank 1 的 a 在 0x7f18e7e00000
[rank 0] rank 1 写进来的值：对
[rank 0] win / b / a .close()                     显存 +2.018 GiB
[rank 0] comm.destroy()                           显存 +0.018 GiB

$ torchrun --standalone --nproc_per_node=2 cco_reserve_commit.py --shmem
[rank 0] shmem 初始化（堆 默认 4G）               显存 +4.004 GiB
[rank 0] mori_shmem_create_tensor(1024 MiB)       显存 +4.004 GiB
[rank 0] mori_shmem_create_tensor(1024 MiB)       显存 +4.004 GiB
[rank 0] t 在 0x7f734fe00400；rank 1 的 t 在 0x7f724fc00400
[rank 0] shmem_finalize()                         显存 +4.002 GiB
```

和上面五步对得上的：

- 预留了 2 × 64 GiB 的地址，显存没动；两次 `alloc_mem` 各多占 1 GiB，正好是申请的大小；`register_window` 把对端的 1 GiB 映射进来，本机只多 2 MiB。
- b 紧跟在 a 后面（偏移 0x40000000 就是 1 GiB）；rank 1 的 a 比 rank 0 的 a 高出正好一格（64 GiB）。
- 对称堆那一组：初始化时一次占 4 GiB，之后建张量不再变。

和预期不一样的有两件，都是这个 ROCm 版本上的实际情况：

- **`close()` 之后驱动报的占用没有降，`comm.destroy()` 之后才降回去。** 按源码，`close()` 已经调了 `hipMemUnmap` 和 `hipMemRelease`；占用为什么不降，我没有查下去。另外用一个类似的脚本试了“关掉之后再申请同样大小”，连做三轮：没注册过窗口的一块，再申请时占用不再增加，也就是那 1 GiB 被重新用上了；注册过窗口的一块，再申请时占用先多出 1 GiB，到下一次 `register_window` 又降回去，三轮都在 +1 GiB 和 +2 GiB 之间来回，没有越积越多。对称堆类似，`shmem_finalize()` 之后也没有降。所以在 ROCm 7.2.0 上，“按需占用”成立，“用完就还”只在 communicator 销毁时成立。别的 ROCm 版本没有试。
- **两块大小不同时直接失败。** `--sizes 1024 256` 跑了 8 次，8 次都失败，都死在第二个 `alloc_mem`，两个 rank 都报 `ccoMemAlloc: hipMemSetAccess failed after retries: 1 (invalid argument)`；先小后大（`--sizes 256 1024`）也一样。两块等大的 3 次都通过。这就是 2.5 第 3 条里 ROCm 7.0 到 7.2.x 的那个 bug：按 MORI 的 known-issues，授权时 HIP 要求这一次的大小正好等于“从第一块起连续几块的大小之和”，所以等大的能过，不等大的过不了。教程例 10 只申请一块，碰不到。

`mori.shmem` 也有按需占用显存的模式：`MORI_SHMEM_MODE=vmm_heap`，预留 16 GiB 地址空间（同样由 `MORI_SHMEM_HEAP_SIZE` 改），按 64 MiB 一块申请。这个包用不了它。**源码事实**（MORI main `8516c1f8`）：主机端的 `shmem_ptr_p2p` 只换算静态堆范围内的地址（`src/shmem/memory.cpp` 的 `ShmemPtrP2p`），别的地址返回 0，而 `host.py` 的 `peer_table()` 靠它取每个 rank 的地址。它底下同样是 HIP VMM，按 known-issues 的说法，建在 HIP VMM 上的都受 2.5 第 3 条的内核问题影响；这一点我没有验证。

### 2.4 把缓冲区换成 CCO 窗口，会不会让 SDMA 更快

不会。有两条证据。

**源码事实**：窗口版的 put 只是把“窗口加偏移”解析成两个地址，然后调用地址版的 put。C++ 里 `ccoSdma::put` 直接转给 `putPtr`（`include/mori/cco/cco.hpp`），FlyDSL 的封装也一样（`mori/cco/device/flydsl/handles.py`）。这个分支链接的 `cco_sdma_put_ptr_rsig__thread` 就是 `putPtr` 的一个实例。所以拷贝引擎收到的命令完全相同，区别只在两个地址背后的显存是怎么分配、怎么共享的。

**实测**（8 × MI300X）：`op_tests/multigpu_tests/bench_sdma_backends.py` 用同一个 kernel 在不同来源的显存之间做同样的 put。8 个 rank 同时互发，每个对端连发 8 个 put（轮流发在 2 个队列上），每格是 100 次的平均，单位是每条链路 GB/s：

| 每次 put | CCO 窗口到 CCO 窗口 | 对称堆到对称堆 | 普通显存到对称堆（本分支的组合） | 普通显存到 CCO 窗口 |
|---|---|---|---|---|
| 0.25 MiB | 26.0 | 26.2 | 26.1 | 26.2 |
| 0.5 MiB | 33.2 | 33.6 | 33.5 | 33.5 |
| 1 MiB | 38.5 | 38.6 | 38.6 | 38.7 |
| 2 MiB | 41.5 | 41.6 | 41.6 | 41.5 |
| 4 MiB | 44.3 | 44.3 | 44.3 | 44.3 |

表里的数字是单条链路的（一个 rank 到一个对端），是在 56 条链路同时满载时量的；一个 rank 的总发送量是它的 7 倍，4 MiB 时约 310 GB/s。“对称堆到对称堆”只是对照，上游和这个分支都不是这样搬的。要放进对称堆的只有别的 GPU 要写进来的缓冲区；搬运的源头只有本机读，用普通显存就行。上游的分发本来就是“普通显存到对称堆”：量化后的输入是普通的 torch 张量，由计算单元写进对端对称堆里的 `recv_a`。这个分支的发送缓冲区同理。把它也放进对称堆没有好处，还要占那块固定大小的堆（默认 4 GiB；DeepSeek-V4.1-Flash 的 large_M 原有的缓冲区加上落地缓冲区，容量 8192 时是 2.5 GiB，16384 时是 5.0 GiB，见第 12 节）。

四种组合在每个尺寸上最多相差 1.2%；另外跑的几遍（包括这一版代码上的两遍）和上表相差不超过 0.5 GB/s，落错位置的字节数都是 0。torch 对称内存的 MORI 后端没有测：测试环境的 torch 里没有注册它（`SymmetricMemory does not find allocation backend MORI`）。按 MORI 自己的说明，它底下就是 CCO 窗口。

所以“数据放在哪种内存里”对 SDMA 的速度没有影响。这是分支里没有把缓冲区搬进 CCO 窗口的原因之一，其余的见 2.5；在这台机器上把整个 MegaMoE 搬进 CCO 窗口做的对比实验在第 17 节。

CCO 的 SDMA 接口里还有几样这个分支没用的东西，它们也改变不了量级：

- **引擎侧等待**（`post_wait_mem_put_ptr`，教程例 12）：把“等一个标志再搬”交给拷贝引擎。MORI 在 gfx950 上量到的差别是每次固定 1.5 到 3 微秒（gfx942 上没有量过），它自己的结论是“真正的好处是没有计算单元在等”。这条路径里本来就没有计算单元在等，发 put 的是刚算完那个单元的 workgroup。能省的只有它发货的那几微秒，代价是标志要放进 CCO 窗口，put 的地址和长度也要提前在规划时算好。
- **攒一批再敲门铃**（Aggregate 加 commit）：同一个队列连发多个 put 时才有用。这里每个单元对每个对端只发一个。
- **一个命令两个目的地**（`put_broadcast`）：MORI 量到目的地在对端时反而更慢。

这个脚本顺带能查 2.5 第 3 条的内核问题：按 known-issues 讲的机理，有问题的机器上目的地在 CCO 窗口里的两列应当掉到 PCIe 的水平，对称堆那两列不受影响。有问题的机器上实际是什么样子，我没有见过。做实测的这台 MI300X 是 6.8 内核（容器里看不到内核的配置文件），用三种办法确认了它没有这个问题：

- 上表里目的地是 CCO 窗口的两列和对称堆的两列一样快。一个 rank 同时发出约 310 GB/s，远高于一条 PCIe 5.0 x16 链路的理论上限（约 63 GB/s）。
- MORI 自带的探针（known-issues 里的 `vmm_peer_probe.cpp`）：在一张卡上分配 8 GB 的 VMM 内存，授权给另一张卡的前后，显存占用都是 +8.49 GB。
- 8 个进程各建一个 4 GiB 的 CCO 窗口（用一个不在分支里的脚本），在各个对端映射它的前后看每张卡的显存：映射之后没有一张卡的显存减少，主机可用内存只少了 0.4 GiB，是映射本身的页表，不是窗口的 32 GiB。这时每张卡的 GTT 计数会涨 7 个窗口的大小，那是导入方的记账，背后没有主机内存，不能当作出问题的迹象。

所以这台机器可以放心地把 MegaMoE 的缓冲区放进 CCO 窗口做对比，结果在第 17 节（摘要在 2.5 末尾）。

### 2.5 不采用 CCO 窗口的理由

先分清两样东西。**CCO communicator** 这个分支是用的：SDMA 队列和信号槽都向它借。**CCO 窗口**（用 HIP VMM 分配、映射进统一地址空间的显存，也叫 CCO VMM）没有用：数据都留在 `mori.shmem` 对称堆和普通显存里。这一节把“为什么不把数据搬进 CCO 窗口”的理由集中列出来，2.3 和 2.4 是依据。做实测的这台 MI300X 能跑 CCO 窗口，所以另外做了一个实验：把三条路径的缓冲区整个搬进 CCO 窗口，和对称堆对比。实验的补丁、跑法和全部数字在第 17 节，摘要在本节末尾，下面各条里引用它的结论。

| | 理由 | 依据 | 性质 |
|---|---|---|---|
| 1 | 要的功能都不依赖 CCO 窗口 | SDMA 的 put 只认两个地址；gemm1 直接读对端写进来的缓冲区、gemm2 直接写对端，对称堆上已经是这样 | 源码事实 |
| 2 | 速度没有差别 | 2.4 的实测；第 17 节的实验 | MI300X 上的实测 |
| 3 | 多出对内核、驱动、ROCm 版本的要求 | MORI 的 known-issues；三个问题里这台 MI300X 有两个 | 文档，加 MI300X 上的实测 |
| 4 | 要动已经跑通的路径 | 上游三条路径都建在对称堆上 | 判断 |
| 5 | 它真正的好处只有显存管理，对这个包分量不大 | 第 12 节的内存表；2.3 的实测 | 判断 |

**1. 要的功能都不依赖 CCO 窗口。**

- **SDMA。** put 只认源地址和目的地址（2.4 的源码事实），地址背后是哪种显存它不管。它需要的队列和信号槽来自 CCO communicator，而建 communicator 不必建窗口。
- **通信和计算叠在一起。** MORI 的教程例 10 用 CCO 窗口演示“边搬边算”，但这个性质来自“计算直接读写别的 GPU 能写的显存”，不来自窗口。上游的 gfx942 MegaMoE 在对称堆上已经做到：gemm1 直接在对端写进来的 `recv_a` 上读，不再拷一遍；gemm2 的收尾直接把结果加进源 rank 的 `out`，落地合并则是直接写进源 rank 的落地缓冲区。

**2. 速度没有差别。**

- SDMA：2.4 的表（MI300X），四种内存组合在每个尺寸上最多差 1.2%。
- kernel 直接读写对端：第 17 节的实验（MI300X）。三条路径的缓冲区整个放进 CCO 窗口之后，从 4 个 token 的 decode 调用到每 rank 16384 行的 large_M，bench 量到的时间和放在对称堆里相差不到 1%，在测量噪声以内。
- 别处的参照：MORI 的 known-issues 在 8 × MI355X 上量的带宽，对称堆（EPv1）是分发 345、合并 377 GB/s，CCO 窗口（EPv2）是 340、390 GB/s，同样没有差别。

**3. 多出对内核、驱动和 ROCm 版本的要求。** 对称堆走 hipIpc，没有已知问题。CCO 窗口有三个，都记在 MORI 的 known-issues 里（MORI 仓库的 `.claude/skills/known-issues/SKILL.md`）：

- **内核和 amdgpu 驱动的组合。** 用 HIP VMM 分配、再授权给对端的缓冲区，在某些机器上会被钉进主机内存，“写对端”实际变成写主机内存，流量掉到一条 PCIe 的水平。MORI 量到的是 36、54 GB/s（正常是上面的 340、390），也见过 EPv2 直接卡住，过程中没有任何报错。要同时满足两个条件才会中招：内核编译时没开 `CONFIG_DMABUF_MOVE_NOTIFY`，并且装的 amdgpu 驱动带着对这个选项的检查（DKMS 6.16.13 有，一个 7.2.0 的预发布版本没有）。它点名的内核有两个：Ubuntu 22.04 自带的 5.15，和在 MI308X 机器上见到的 Alibaba Cloud Linux 3 的 5.10.134。这是内核的编译选项，不是版本号的问题。查法有三种：那份文档附带的探测程序 `vmm_peer_probe.cpp`（几秒钟）；2.4 的脚本（有问题时目的地在 CCO 窗口的两列会掉下去）；MORI main 建 communicator 时也会顺带看内核有没有 `CONFIG_PCI_P2PDMA`（通常和上面那个选项同有同无），没有就打一条警告。**做实测的这台 MI300X（6.8 内核）没有这个问题**，前两种查法的结果在 2.4 末尾。别的目标机器是不是这种组合，要逐台查。
- **ROCm 7.0 到 7.2.x：`hipMemSetAccess` 的 bug。** 同一段预留地址里映射了几块大小不同的窗口时，第一块之后的授权报 invalid argument。known-issues 说单节点的 CCO 通常还能过，出问题的是跨节点。**这台 MI300X（ROCm 7.2.0，单节点）用 2.3 的脚本就能复现**：两块大小不同，8 次全部失败。MegaMoE 的缓冲区大小各不相同（第 12 节），在这些 ROCm 版本上要搬进 CCO 窗口，就得先并成一整块再自己切（第 17 节的实验就是这样做的），或者按 known-issues 的办法重编 clr。7.14 起修好了。
- **ROCm 7.2.x：VMM 的分配不理会“不经缓存”的标志**，CCO 窗口落在普通的显存池里。一个 GPU 轮询别人写进来的标志时要多等，MORI 量到它自己的 CCO 合并因此慢 10 到 15 微秒。**这台 MI300X（ROCm 7.2.0）有这个问题**：17.7 的探针显示，窗口不管要的是哪一种，拿到的都是普通（经缓存）的显存，而对称堆是不经缓存的。**但 MegaMoE 的 kernel 没有因此变慢**：mega kernel 里这样的轮询很多（每个块的到达计数、几组握手标志），可是同一份代码放在四种内存上（不经缓存的堆、普通显存的堆、两种要法的窗口），速度分不出差别，4 到 24 个 token 的 decode 调用（small_M 是 160 到 290 微秒，主路径是 190 到 345 微秒）相差不超过 3 微秒（17.7）。原因在源码里：这些 kernel 轮询标志、写对端、读别的 GPU 写进来的数据时都自己写明了缓存策略，不依赖显存本身经不经缓存。MORI 那个数字量的是它自己的合并 kernel。对称堆不走 VMM，本来就没有这个问题。7.14 起修好了。

这个分支只建 communicator、不建窗口，这三个问题都在窗口那条路径上，所以碰不到：这台 MI300X 就是 ROCm 7.2.0，`sdma` 方式的功能测试全部通过（第 14 节）。

**4. 要动已经跑通的路径。** 上游 gfx942 MegaMoE 的主路径、small_M、large_M 都建在对称堆上，在目标机器上是跑通的。换内存的代码量不大：这个包里接触 `mori.shmem` 的只有 `host.py` 的 `symmetric()`、`peer_table()` 两个函数和三处 `shmem_barrier_all()`，kernel 拿到的都是地址，不用动。第 17 节的实验只改了这两个函数，测试脚本原样通过。但那是一台机器、一个 ROCm 版本上的结果；真要换，三条路径在每种目标机器上都要重新验证，而按第 1、2 条，换不来功能，也换不来速度。

**5. 它真正的好处只有显存管理，对这个包分量不大。**

- 好处是真的：显存按每次 `alloc_mem` 的大小占，不用在进程启动前用 `MORI_SHMEM_HEAP_SIZE` 估一个总量。对称堆是初始化时占一整块，估小了分配失败，估大了白占。默认的 4 GiB 是 MORI 的默认值，不是 MegaMoE 定的。aiter 的跨节点 MegaMoE 建在 CCO 窗口上，按容量自己算大小，它的文档写明不需要这个环境变量。
- 对这个包的分量：large_M 的缓冲区在构造时按容量一次分完，之后不增不减，“按需”省下的只是堆里用不到的那部分。DeepSeek-V4.1-Flash、容量 8192、`sdma` 方式要 2.54 GiB 对称堆（第 12 节），默认的 4 GiB 里有 1.5 GiB 用不到；容量 16384 要 5.03 GiB，环境变量非设不可。
- 归还也不比对称堆强：MI300X 上实测，`close()` 之后驱动报的占用不降，到 communicator 销毁才还（2.3）。
- 在 ROCm 7.0 到 7.2.x 上“按每个缓冲区的大小占”做不到：受第 3 条里 `hipMemSetAccess` 的限制，同一个 communicator 里申请的几块显存必须一样大（2.3），而 MegaMoE 的缓冲区大小各不相同。第 17 节的实验把它们并成一整块，这一块的大小同样要在分配第一个缓冲区之前定下来，和对称堆的 `MORI_SHMEM_HEAP_SIZE` 是一回事。

**在 MI300X 上把缓冲区搬进 CCO 窗口的实验（摘要）。** 上面第 2 到第 5 条在这台机器上是不是成立，直接试了一遍。补丁（diff 全文）、跑法和全部数字在第 17 节，这里只说做法和结果。环境同第 15 节：8 × MI300X，Linux 6.8，ROCm 7.2.0，amd_mori 1.2.5。

做法：一个不在分支里的补丁，只改 `host.py` 的 `symmetric()` 和 `peer_table()`。设 `AITER_MEGA_GFX942_MEM=cco` 之后，主路径、small_M、large_M 的对称缓冲区都从每个 rank 的一块 CCO 窗口里切，包括 `sdma` 方式下拷贝引擎写入的落地缓冲区；kernel、测试脚本和 bench 脚本不动。同一份代码，两种内存交替着跑。

结果：

- **正确性。** 第 13 节第一步的测试跑了 6 组配置，864 项检查全部通过；`sdma` 发出的 put 个数和缓冲区在对称堆里时逐个相同。
- **速度。** 三种合并方式在每 rank 2048 到 16384 行上，CCO 窗口相对对称堆是 −0.7% 到 +0.7%（20 个格子，平均相差不到 0.1%），比同一种内存各遍之间的出入（1.2%）还小。三条路径上的小调用（4 到 24 个 token 的 decode，512 和 2048 行的 extend）30 个格子相差不超过 0.7%，其中 decode 调用相差不超过 2 微秒。
- **显存的种类。** 这台机器上窗口实际拿到的是普通（经缓存）的显存，堆是不经缓存的（第 3 条的第三个问题）。把两者各换一种要法、凑成四种内存再比一遍，速度仍然分不出差别（17.7）。
- **显存。** 没有省。窗口和堆一样先定大小、一次占满；用 CCO 窗口时对称堆还得留一小块。不用 CCO、只把 `MORI_SHMEM_HEAP_SIZE` 设小，比换成同样大小的 CCO 窗口还少占 1 GiB。

结论：在这台 MI300X 上，缓冲区放进 CCO 窗口能跑，结果正确，速度和对称堆一样。它没有换来速度，在这个 ROCm 版本上也没有换来显存，所以分支保持对称堆不变。这个结论只对这台机器的组合成立（6.8 内核，ROCm 7.2.0）：第 3 条里的内核问题这里没有，换一台机器要先查。

**什么时候该重新考虑。**

- EP 跨节点。对称堆给的直接地址（`shmem_ptr_p2p`）只在同机有效；aiter 的跨节点 MegaMoE 就是建在 CCO 窗口上的。
- 要和 torch 对称内存（MORI 后端）共用缓冲区。
- 显存紧到要按需占用，并且目标机器是 ROCm 7.14 以上、内核带 `CONFIG_DMABUF_MOVE_NOTIFY`。这时第 3 条不成立，剩下的是第 4 条的验证成本。

### 2.6 分发那一半要不要用 SDMA

**结论：这一版不做；MI300X 上量过之后，在 DeepSeek-V4.1-Flash 的层上也看不到做的理由。** 本节末尾建议的两项测量里，便宜的那一项量了（生产者个数的探针）：16 个生产者时，从每 rank 512 行到 8192 行，分发的快慢都不是限制。真要做，也不是把搬运者换成拷贝引擎这么简单，得连前端一起重做。理由概括成四条，依据在后面：

1. 字节少一半。分发送的是 FP8，每条链路上的字节是合并的 52%。
2. 分发本来就和计算叠着。发的是 16 个专职的 workgroup，不是算力的主体；只把搬运者换成拷贝引擎，MI300X 上最多拿回 5% 的算力（MI308X 上 20%）。合并正相反：发的是 gemm2 的收尾，算完才发，叠不起来，这才是 SDMA 在合并上有文章可做的原因。
3. 分发的快慢不是限制。上游在 DeepSeek-V4-Flash 的层上量过：生产者加倍、或者让生产者发得更快，大批量反而更慢，有收益的只是几百个 token 的调用。这次在 MI300X 上把生产者加倍那一条重新量了：DeepSeek-V4-Flash 的层上只有每 rank 512 行那一档快 3%，DeepSeek-V4.1-Flash 的层上哪一档都不更快。
4. gfx950 上分发换成 SDMA 的原型（MORI 教程例 13）确实快了 1.1 到 1.5 倍，但收益有一大部分来自一起重做的前端，不只是拷贝引擎。

| | 合并（这个分支做了） | 分发（没做） |
|---|---|---|
| 送的东西 | BF16 的结果行，每个 rank 480 MiB | FP8 的行加缩放系数，每个 rank 248 MiB |
| 现在谁在发 | gemm2 的收尾，也就是算力的主体 | 16 个专职的生产者 workgroup |
| 现在是否和计算叠着 | 否 | 是 |
| SDMA 的收益从哪来 | 计算单元不等链路 | 腾出生产者的算力；更大的一块来自重做前端 |
| 预期有利的批量 | 大批量 | 几百到两千个 token |
| 要改的地方 | Down 的收尾，加规划和求和 | 行布局、量化、GateUp 的放行条件、两个规划 kernel |

（表里的字节数是 DeepSeek-V4.1-Flash、每 rank 8192 个 token。）下面依次是源码、别处的测量，和 MI300X 上的探针。

**字节数。** 分发送的是 FP8：每条路由 H 字节的行，加 H/128 个 FP32 的缩放系数，再加 8 字节的专家号和权重。DeepSeek-V4.1-Flash、每 rank 8192 个 token 时，每个 rank 是 248 MiB，每条链路每个方向 31 MiB，是合并（480 MiB、60 MiB）的 52%。

**谁在发。** 这是和合并最大的不同。合并的原子加由 gemm2 的收尾发出，也就是算力的主体在发，SDMA 的收益来自让它们不等链路。分发由 16 个专职的生产者 workgroup 发（`large_m/host.py` 的 `_PRODUCERS`）。整个 kernel 大约每个 CU 一个 workgroup，MI300X 是 304 个，MI308X 是 80 个；其余的 workgroup 同时在算已经到齐的块，生产者发完也转去算。所以分发本来就和计算叠着。换成拷贝引擎，最多拿回这 16 个 workgroup 在发送期间的算力：MI300X 上是 5%，MI308X 上是 20%。

**上游留在代码注释里的两条测量。**

- 生产者从 16 个加到 32 个（8 × MI300X，DeepSeek-V4-Flash，冷权重）：每 rank 512 个 token 时快 3% 到 5%，8192 个和全部路由压到一个 rank 时慢 2% 到 4%（`large_m/host.py`）。做实测的这台 MI300X 上用同一个层重复过（第 15 节）：512 个 token 时快 3.0%，1024 个时慢 1.9%，2048 个持平，8192 个慢 0.4%。小批量那一头和注释一致，大批量变慢的幅度比注释小。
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

**在 MI300X 上量什么，怎么判断**（命令在第 13 节第四步）：

1. **总时间对分发速度敏不敏感。** 把生产者的个数（`large_m/host.py` 的 `_PRODUCERS`，默认 16）改成 8 和 32，各跑一遍每 rank 512、1024、2048、8192 个 token。这是最便宜的探针：生产者越多分发越快，不用改 kernel。
   - 512 到 2048 这几档，32 个比 16 个快 3% 以上：这几档还在等分发，分发的 SDMA 值得做原型。
   - 32 个不比 16 个快：16 个时分发已经不是限制，换成拷贝引擎只剩“腾出生产者的算力”这一份（MI300X 上至多 5%），不做。8 个比 16 个慢多少，只说明离“不够用”还有多远。
   - 这个探针有一个局限：加生产者同时多占了 CU，拷贝引擎不占。所以“32 个更慢”严格说只证明靠加生产者不行；要把拷贝引擎也排除，还得结合上游的第二条测量（不加 CU、只让生产者发得更快，整体也更慢）。
   - **MI300X 上的实测**（DeepSeek-V4.1-Flash，数字在第 15 节）：32 个在每一档都不比 16 个快，512 行时慢 0.4%，1024 行和 8192 行时慢 1%，2048 行时慢 5%；8 个比 16 个慢 0.7% 到 1.4%。按上面的读法是第二种情形：16 个时分发已经不是限制，连 8 个都只差 1%。DeepSeek-V4-Flash 的层（H = 4096）上不完全一样：512 行时 32 个快 3.0%，刚够上第一种情形的线，但 1024 行时已经反过来慢 1.9%，2048 行持平。也就是说，对分发速度敏感的只有 512 行上下的一小段，而且只在窄的那个层上。
2. **这几档在实际负载里占多少时间。** 合并的 SDMA 针对大批量，分发的针对几百到两千个 token，两者不重叠，要分开看。大部分 extend 步如果都接近容量（8192），分发的 SDMA 就算有效也没有多少可省。这一项没有量：它要用 sglang 里录的 trace，而 DeepSeek-V4.1-Flash 还不能在 sglang 里用 megamoe 跑（第 13 节第三步）。按第 1 项的结果，它的答案不再影响结论。
3. **MI308X 单独看。** 它只有 80 个 CU，16 个生产者占 20%，同样的测量可能给出不同的结论。手头没有这种机器，没有量。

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
- **一个 SDMA 队列同一时刻只有一个发货者**：每个 SDMA 队列一把自旋锁，由 lane 0 持有。aiter 现有的 SDMA 用法也是轮流发，它的注释说 MORI 在同一队列并发 put 时丢过信号。锁放在进程级的 `SdmaQueues` 里，多个层共用。每个对端默认只建 2 个 SDMA 队列，8 个任务队列分摊着用：到同一个对端只有一条链路，多建队列并不增加带宽，而 MORI 的源码显示每个引擎上的队列名额有限，建多了有创建失败的风险。MI300X 上实测每个对端 1、2、4、8 个队列都能建起来，速度没有差别（第 15 节），但每个对端每多一个队列，每张卡要多占约 1.4 GiB 显存（第 12 节）。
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

**实测**（8 × MI300X，amd_mori 1.2.5）：环境里这个变量的三种状态，各跑了一遍第 13 节第一步的测试。

| 环境里的 `MORI_ENABLE_SDMA` | 结果 |
|---|---|
| 不设（推荐） | 147 项通过，`sdma` 确实发出了 put。第 14 节其余的测试都是这样跑的 |
| 进程启动前设成 1（MORI 的示例和 aiter 的跨节点 MegaMoE 要求这样设） | 147 项通过，每一组 put 的个数和不设时相同。按源码，区别是 `mori.shmem` 初始化时就把同机的传输方式定成 SDMA 并建好队列，CCO communicator 之后复用它们；这个包的 kernel 不调用 `mori.shmem` 的设备端搬运函数，所以对它没有用处 |
| 显式设成 0 | aiter 不覆盖它。每个 rank 上 MORI 先打一行 `no SDMA queues will be created (MORI_ENABLE_SDMA is not enabled; sdmaQueueCount=2)`，随后 8 个 rank 都报 `RuntimeError: combine='sdma': MORI SDMA setup failed`，进程在建第一个 `sdma` 实例时就退出，不会卡住。aiter 这条报错只说“MORI 建了 0 个队列”，没有点名这个变量，原因要看前面 MORI 那一行 |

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

`sdma` 还有一项不在上表里：**MORI 的 SDMA 队列本身占显存**。MI300X 上实测（EP8，DeepSeek-V4.1-Flash，bench 脚本建一个容量 8192 的实例，看每张卡显存占用的峰值比 `atomic` 的实例多多少）：

| 每个对端的 SDMA 队列数 | 1 | 2（默认） | 4 | 8 |
|---|---|---|---|---|
| 每张卡多占的显存 | 1.4 GiB | 2.8 GiB | 5.6 GiB | 11.1 GiB |

也就是每个队列约 0.2 GiB，和层的大小无关（上一版代码用 H = 4096 的层量到的是同样的四个数）。四档之间的差正好和队列数成正比（每个对端每多一个队列，每张卡多 1.39 GiB），所以这些数字就是队列本身。发送缓冲区的 0.94 GiB 没有在峰值里显形；我的推断（没有验证）是 torch 用了建权重时已经向驱动要来、之后空出来的显存。队列按（GPU，rank 数，队列数）只建一份，进程里的各层共用，建好后到进程退出才释放（第 15 节）。默认的 2 个队列就比上表里容量 8192 的两块缓冲区加起来（1.4 GiB）还多。

同一组测量里，`store` 的实例和 `atomic` 的实例显存峰值相同（每张卡相差不到 2 MiB）：落地缓冲区是从已经占好的对称堆里切的，只要堆够大，驱动报的占用不变。

## 13. 在 MI300X / MI325X 上怎么测

前提：

- MORI 带 SDMA（`BUILD_CCO_SDMA=ON`，默认就是），并且不早于 2026-10-16 的 MORI #786。按发布的 wheel 说：amd_mori 1.2.5 可以，MI300X 上的实测用的就是它；1.2.4 没有 `cco_sdma_put_ptr_rsig__thread`、`cco_sdma_signal_slot` 和 `sdma_num_queue`，`sdma` 和 2.4 节的脚本在它上面都跑不了。FlyDSL 用 `requirements.txt` 钉的 0.5.3。`MORI_ENABLE_SDMA` 不用自己设，aiter 会设（第 11 节）。可以先跑 `python3 op_tests/multigpu_tests/test_mori_smoke.py`，其中 `cco_sdma` 一项按这里的方式建 communicator。它只说明 communicator 建得起来，不检查队列数，也不发任何搬运。
- 队列实际建了几个由 `SdmaQueues` 检查：MORI 建少了（没有 SDMA 时是 0）会在所有 rank 上报 RuntimeError。但如果 MORI 在创建硬件队列时失败，它会直接退出进程，没有 Python 异常。默认的 2 个是 MORI 自己的默认值；如果还是这样退出，把 `AITER_MEGA_GFX942_SDMA_QUEUES` 设成 1 再试。
- EP 的各个 rank 就是 torch.distributed 的 world（sglang 和测试脚本都是这样）。
- `MORI_SHMEM_HEAP_SIZE` 够大（见第 12 节的表；测试脚本默认设 16G，bench 脚本默认设 8G，两个默认值对下面的命令都够）。
- 测试脚本和 bench 脚本默认的层就是 DeepSeek-V4.1-Flash，下面的命令不用写 `--model`。
- **测性能前关掉内核的 NUMA balancing**（`/proc/sys/kernel/numa_balancing` 为 0），或者让测试进程不受它影响：给进程一个显式的内存策略，内核就不再扫描它，相当于 `numactl --membind=all python3 …`。ROCm 的 MI300X 调优文档要求关掉它，aiter 在 import 时也会警告。开着的时候，内核周期性地取消映射进程的内存页来采样，KFD 因此把这个进程的 GPU 队列停掉再恢复（`/sys/class/kfd/kfd/proc/<pid>/stats_<gpu>/evicted_ms` 会增长）。在做实测的 MI300X 上，表现是所有 rank 一起停约 8 毫秒，每秒约 4 次：2.4 节的脚本每格连发 1000 次时平均低 3.6%，默认的 100 次里有一成多的格子随机低 3% 到 19%。本文的数字除了注明的以外，都是让测试进程不受它影响之后量的；bench 和分阶段计时全程驱逐时间为 0。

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
- `sglang#2` 和 `sglang` 的差不全是噪声。bench 把这几列轮换着跑，一次调用的快慢和前一次是哪种方式有关：MI300X 上每 rank 8192 行时，跟在 `sdma` 后面的 `atomic` 调用慢 2% 左右（第 15 节）。要看一种方式在“每一层都用它”时的代价，就让它单独占一个进程：`--configs sglang+sdma`、`--configs sglang`、`--configs sglang+store` 各跑一遍，交替着多跑几遍来抵消进程之间的漂移。
- `sdma` 没有比 `store` 快时，把 `TAIL_BLOCKS` 调大（8、16）看 `sdma` 是不是单调地向 `store` 靠拢：是的话，说明在这个层上拷贝引擎搬的每一块都是净亏的，不用再扫别的参数。

MI300X 上按这个流程量到的结果在第 15 节：每 rank 8192 行以内 `sdma` 没有比 `store` 快，2048 行时随尾部加大单调地向 `store` 靠拢；16384 行时 `sdma` 比 `atomic` 快 1%。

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

**在 8 × MI300X（gfx942）上实测过。** 环境见第 15 节。跑的是第 13 节第一步的测试脚本，带 `--combine store sdma`，代码和容差都没有改。这一版代码上一共 22 次运行，3036 项检查、110 个逐位对比的用例，全部通过，没有一次报错或卡住：

| 跑了什么 | 结果 |
|---|---|
| 第 13 节第一步的命令，其余默认：DeepSeek-V4.1-Flash，a8w4，EP8；直接调用和 CUDA graph 回放；容量 1000、2048、16384；均匀路由和全部压到 rank 0 | 147 项通过。逐位对比 6 组全部相同；一个 rank 在两次调用里发出的 put，各组最多是 186、264、266、740、2642、6106 个 |
| 同一个层：容量 8192（`--mtpr 8192`）；a8w8；EP4（`--world 4`） | 129、147、147 项通过 |
| 另外两种层：DeepSeek-V4-Flash 的 a8w4 和 a8w8；MiMo-V2.6-Flash 的 a8w4，以及 a8w8 加 EP4 | 各 147 项通过。put 最多的是 MiMo-V2.6-Flash（top-8），8144 个 |
| `sdma` 的参数，容量 2048：`QUEUES` 取 1、4、8；`SHIP_BLOCKS=4`；`TAIL_BLOCKS=0`；`SEND_SLACK` 取 0.25 和 7 | 各 129 项通过。`SEND_SLACK=0.25` 时有的用例发送缓冲区一个源 rank 也放不下，put 是 0 个，结果同样逐位相同 |
| 容量 8192：`TAIL_BLOCKS=8`；`SHIP_BLOCKS=16`。容量 16384：`QUEUES=8`、`SHIP_BLOCKS=4`、`TAIL_BLOCKS=0` 一起设 | 各 129 项通过 |
| 生产者改成 8 个（容量 2048 和 8192）、32 个（第 13 节第四步） | 各 147 项通过。32 个时跳过了 `test_capacity_checked_before_allocation`，原因见第 13 节第四步 |
| 环境里把 `MORI_ENABLE_SDMA` 设成 1 | 147 项通过。设成 0 的那一次所有 rank 立即报 RuntimeError，符合预期（第 11 节），不计在 22 次里 |
| NUMA balancing 开着（GPU 队列不断被驱逐再恢复，见第 13 节的前提） | 147 项通过 |

这些检查说明的是：

- **和 fp32 参考值比**（允许的偏差是行均方根的 0.5 倍）：两种新方式参加的每个用例都在容差内，包括 CUDA graph 的捕获和回放。最大偏差 `atomic`、`store`、`sdma` 都是 0.29；同一个用例里新方式和 `atomic` 最多差 0.011，那是舍入方式不同。没有路由的行输出全零。
- **逐位对比**：`sdma` 和 `store` 的输出在所有用例里逐位相同，重复一次也相同；每行只有一个非零权重时，`atomic`、`store`、`sdma` 逐位相同。每次对比前落地缓冲区都填满 NaN，上一次调用用的是另一组输入，所以拷贝引擎读到旧数据、行没到齐就求和，都会显形。这也说明写发送缓冲区用的缓存位（`sc0 sc1 nt`）足以让拷贝引擎读到最新数据。
- **确实走了拷贝引擎**：一个 rank 在一个对比用例里（两次调用）发出的 put 最多 8144 个。应当全部直接写的情形也碰到了（上表的 `SEND_SLACK=0.25`）。
- **覆盖的情形**：这个包支持的三种层；EP8 和 EP4；a8w4 和 a8w8；各 rank 行数不等、有空 rank、有 padding 行、无效路由和 NaN 输入；全部路由压到 rank 0（触发发送缓冲区回退）；容量 1000、2048、8192、16384（最后一个是宽地址 kernel）；`SHIP_BLOCKS` 2、4、16，`TAIL_BLOCKS` 0、4、8，`QUEUES` 1、2、4、8，`SEND_SLACK` 0.25、2、7；生产者 8、16、32 个；同一进程里先后建的几个实例共用 SDMA 队列；每条路径连续调用二十多次。容量 1000 的实例总是全部走 SDMA，满容量的实例用所设的尾部。

同一台机器上另外跑过的：

- 上一版代码（测试脚本默认的层还是 DeepSeek-V4-Flash 的时候）跑过同一个测试 19 次，2595 项检查全部通过。
- 把缓冲区搬进 CCO 窗口的实验（第 17 节，补丁不在分支里）：6 次运行，864 项检查全部通过。
- ROCm 7.2.0 上，`sdma` 方式建的 CCO communicator（不建窗口）没有碰到 MORI 已知的 CCO 问题：SDMA 队列每个对端 1 到 8 个都建得起来，`test_mori_smoke.py` 全部通过。
- 2.4 节的脚本对每种内存组合核对一次搬过去的内容，没有错一个字节；第 13 节第二步和第四步的 bench 都跑完，数字在第 15 节。

**SDMA 的速度和内存来源无关**，见 2.4 节。

**汇编对比（按 gfx942 目标只编译不运行）。** 用 FlyDSL 的 `COMPILE_ONLY` 加 `FLYDSL_GPU_ARCH=gfx942`，MORI 的设备 bitcode 也按 gfx942 生成。三个模型的层、两种权重格式、宽窄地址、EP8 和 EP4，mega kernel 一共编了 45 个变体。对比汇编：

- `combine="atomic"` 时和 PR 原版逐条指令相同（DeepSeek-V4-Flash，a8w4，容量 8192：8639 条）。
- `store` 版把 64 处 `global_atomic_pk_add_bf16` 一对一换成 `global_store_dword … sc0 sc1 nt`，多出约 100 条指令（发送端查落点）。
- `sdma` 版再多约 1300 条（发货逻辑和内联进来的 MORI put）。
- 全部 45 个变体里，MFMA 数量都没变；寄存器溢出的读写没有一处落在乘加循环里；没有任何 barrier 落在按 lane 分叉的分支里。

**另请一个独立的复核过了一遍代码和这份文档（MI300X 实测之前的版本）。** 它没有发现会算错或卡死的问题，并用一个 CPU 模型验证了 4.1 的连续性和分段、发货单元、尾部的逻辑（3456 种情形）。它指出的测试盲区、报错路径和文档错误已经改掉。

**没有验证的：**

- MI325X 和 MI308X（4 个 XCD）：一次也没跑过。
- sglang 端到端，以及带真实路由倾斜的 trace（bench 的 `--trace`）：DeepSeek-V4.1-Flash 还不能在 sglang 里用 megamoe 跑（第 13 节第三步），目前也只关注 kernel 本身的性能，框架里的集成测试先不做。实测只有均匀路由和“全部压到 rank 0”两种合成路由。
- 别的软件版本：只测了 ROCm 7.2.0 加 amd_mori 1.2.5。
- 有 2.5 第 3 条那个内核问题的机器。这条路径的数据不在 CCO 窗口里，按源码不受影响，但没有在那样的机器上跑过。
- 长时间运行：每次测试只有几分钟、几千次调用。

## 15. 已知限制和风险

- **在 MI300X 上没有收益。** sglang 用的容量（8192）以内，a8w4 的 `sdma` 比 `atomic` 慢 2% 到 5%，`store` 慢 1% 到 2%；每 rank 16384 行时 `sdma` 比 `atomic` 快 1% 左右。a8w8 上 `sdma` 在 8192 行时快 1% 左右，到 16384 行又不快了。数字在本节后半。
- **`sdma` 调用会拖慢紧跟着的下一次调用。** 每 rank 8192 行时，跟在一次 `sdma` 调用后面的 `atomic` 调用慢 2% 左右，原因没有查（本节后半）。实际使用时每一层用的都是同一种方式，所以把三种方式轮换着量可能低估 `sdma` 的代价：a8w4、8192 行时，轮换量到的是 +2.6%，让 `sdma` 单独跑是 +4.6%。
- **只有实例级的开关。** 一个实例的所有 large_M 调用用同一种方式（或由调用方显式切换）。没有“按这次调用的规模自动选”，因为选择必须所有 rank 一致，而各 rank 的行数不同。`TAIL_BLOCKS` 让小调用自动不用 SDMA，但规划和求和的开销还在。
- **多占内存**，见第 12 节。`sdma` 最大的一项不是缓冲区，而是 MORI 的 SDMA 队列：默认设置下每张卡 2.8 GiB。
- **SDMA 队列建好后不释放。** MORI 的硬件队列要到进程退出才回收。`SdmaQueues.close()` 只释放 communicator 和信号槽，而且没有接到 `MegaMoEGfx942` 上。
- **队列建不起来时可能直接退出进程**，见第 13 节的前提。
- **依赖 torch.distributed 的 world 等于 EP 的 rank 集合**，用来广播 communicator 的 id。不满足时构造会报错。
- **收尾的行是一个 dword 一个 dword 写的**，沿用了原子加的排布（每条指令两行 × 128 字节）。写本机内存其实可以用更宽的指令，没有做。

### MI300X 上的实测数字

环境：8 × MI300X（gfx942，每张卡的功耗上限 750 W），主机 Linux 6.8，ROCm 7.2.0，torch 2.9.1，amd_mori 1.2.5，FlyDSL 0.5.3。除了注明的以外，测试进程都按第 13 节的前提避开了 NUMA balancing，bench 和分阶段计时全程驱逐时间为 0。没有另外说明时，层是 DeepSeek-V4.1-Flash，a8w4，均匀路由，参数取默认值；时间的单位是微秒，百分比相对同一次运行里的 `atomic`。

**bench 脚本**，也就是第 13 节第二步的命令：每次调用单独计时，调用前把缓存冲掉，权重在 8 份之间轮换，取最慢的 rank、三轮的中位数，每档 43 次调用。容量 8192，三次运行的平均（单次运行和平均值最多差 1.0%）：

| 每 rank 行数 | `atomic` | `store` | `sdma` | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 1706 | 1736（+1.7%） | 1765（+3.4%） | 1706（+0.0%） |
| 4096 | 2969 | 3027（+2.0%） | 3023（+1.8%） | 2984（+0.5%） |
| 8192 | 5186 | 5254（+1.3%） | 5320（+2.6%） | 5258（+1.4%） |

容量 16384（宽地址的 kernel），三次运行的平均（单次运行和平均值最多差 0.7%）：

| 每 rank 行数 | `atomic` | `store` | `sdma` | `atomic` 再测一次 |
|---|---|---|---|---|
| 8192 | 5067 | 5147（+1.6%） | 5178（+2.2%） | 5138（+1.4%） |
| 16384 | 9924 | 9979（+0.6%） | 9824（−1.0%） | 9921（−0.0%） |

同样的两条命令在第 17 节那个实验里（缓冲区在对称堆的那几遍）又各跑了三遍和两遍。全部加起来，各遍的范围是：

| 每 rank 行数 | 遍数 | `store` | `sdma` | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 6 | +1.3% 到 +2.4% | +2.7% 到 +4.2% | −0.3% 到 +0.8% |
| 4096 | 6 | +1.8% 到 +2.5% | +1.7% 到 +2.4% | +0.1% 到 +1.1% |
| 8192 | 6 | +1.0% 到 +1.6% | +2.3% 到 +3.8% | +0.8% 到 +2.4% |
| 16384（容量 16384） | 5 | +0.4% 到 +0.9% | −1.1% 到 −0.7% | −0.3% 到 +0.4% |

容量 8192 以内，两种新方式在每一遍里都比 `atomic` 慢。16384 行时 `sdma` 在每一遍里都比 `atomic` 快，幅度是 1% 左右。

**前一次调用是哪种方式，会影响这一次。** 前两张表里，8192 行那一档 `atomic` 再测一次要慢 1.4%，别的几档都不超过 0.5%。两列是同一个实例、同一份代码，差别只在轮换里的位置：bench 每一轮按命令里的顺序或者反过来跑这四列，所以第一列的调用，前一次是 `atomic` 或者 `store`；最后一列的，前一次是 `atomic` 或者 `sdma`。为了分清，做了几组对照（都看 8192 行那一档）：

| 对照 | 结果 |
|---|---|
| 把 `store` 和 `sdma` 在命令里对调（三遍，其中一遍容量 16384）：这样第一列的前一次可能是 `sdma`，最后一列的可能是 `store` | 慢的换成了第一列，最后一列比它快 1.0% 到 1.4% |
| 只跑 `atomic`、`atomic`、`sdma` 三列（两遍）：第一列的前一次总是 `atomic`，第二列有一半是 `sdma` | 第二列慢 0.7% 和 1.3% |
| 只跑 `atomic`、`atomic`、`store` 三列（两遍） | 第二列快 0.4% 和 0.8%；这两遍里 `store` 和 `atomic` 一样快（−0.3% 和 −0.1%） |
| 只跑 `atomic` 两列（第四步的探针，两遍） | 两列相差不超过 0.4% |

也就是说，每 rank 8192 行时，紧跟在一次 `sdma` 调用后面的 `atomic` 调用要慢 2% 左右（一列里只有一半的调用是这种情形，所以整列慢 1%）；跟在 `store` 后面的略快一点。2048 和 4096 行时这个效应不到 1%。原因没有查。两次调用之间隔着冲缓存和对齐各 rank 的步骤，而且一次 `sdma` 调用返回时它的搬运已经全部落地（第 7 节），所以不是上一次的搬运还没结束。

这件事对读数有两点影响。第一，8192 行那一档里 1% 上下的差别不能细读，`store` 的 +1.3% 就和 `atomic` 自己两列之间的差一样大。第二，轮换量到的 `sdma` 偏乐观：轮换里它总是跟在别的方式后面，而实际使用时每一层都是同一种方式。所以又让三种方式各占一个进程单独跑，这样每次调用的前一次都是同一种方式。容量 8192 各两遍取平均，容量 16384 各一遍：

| 每 rank 行数 | `atomic` | `store` | `sdma` |
|---|---|---|---|
| 2048 | 1699 | 1732（+1.9%） | 1756（+3.4%） |
| 4096 | 2949 | 3004（+1.9%） | 3015（+2.2%） |
| 8192 | 5131 | 5163（+0.6%） | 5369（+4.6%） |
| 8192（容量 16384） | 5054 | 5094（+0.8%） | 5275（+4.4%） |
| 16384（容量 16384） | 9838 | 9852（+0.1%） | 9755（−0.8%） |

这种跑法没有轮换来抵消进程之间的漂移：8192 行上 `atomic` 的两遍相差 1.7%，`store` 的两遍相差 1.5%，所以同样只能读到 1% 左右。两种跑法合起来：每 rank 8192 行以内，`sdma` 比 `atomic` 慢 2% 到 5%，`store` 慢 1% 到 2%（8192 行那一档 `store` 和 `atomic` 分不开）；16384 行时 `sdma` 快 1% 左右，`store` 慢不到 1%。

**a8w8**（容量 8192，三次运行的平均；单次运行和平均值最多差 0.5%）：

| 每 rank 行数 | `atomic` | `store` | `sdma` | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 1785 | 1823（+2.1%） | 1836（+2.8%） | 1805（+1.1%） |
| 4096 | 3203 | 3221（+0.6%） | 3264（+1.9%） | 3190（−0.4%） |
| 8192 | 6160 | 6249（+1.4%） | 6109（−0.8%） | 6161（+0.0%） |

a8w8 和 a8w4 在大批量上不一样。8192 行时 `sdma` 在三遍里是 −0.7% 到 −1.1%，每一遍都比 `atomic` 快，而 `atomic` 的两列只差 0.1%；三种方式各占一个进程单独跑（各两遍）也是 −0.8%，`store` 是 +0.5%。但这点优势没有随规模扩大：容量 16384 的两遍里，8192 行是 −0.2% 和 +0.1%，16384 行是 +0.9% 和 +1.1%（这一档 `store` 是 +2.4%，`atomic` 再测一次也慢 1.5%）。2048 和 4096 行时和 a8w4 一样更慢，单独跑时 `sdma` 是 +3.4% 和 +2.6%。两种跑法在这里也有对不上的格子：4096 行的 `store` 在轮换里是 +0.6%，单独跑是 +3.8%。所以 a8w8 上 `sdma` 在大批量时和 `atomic` 相差正负 1% 左右，同样没有可以依靠的收益。

**H = 4096 的层**（`--model DeepSeek-V4-Flash`；同一版代码，容量 8192，一次运行）：

| 每 rank 行数 | `atomic` | `store` | `sdma` | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 1151 | 1169（+1.5%） | 1216（+5.6%） | 1152（+0.1%） |
| 4096 | 2066 | 2124（+2.8%） | 2182（+5.6%） | 2081（+0.7%） |
| 8192 | 3756 | 3829（+1.9%） | 3811（+1.5%） | 3765（+0.3%） |

和上一版代码在这台机器上三遍的平均（`atomic` 是 1152、2088、3769 微秒，`sdma` 是 +5.3%、+4.9%、+1.8%）一致，说明两版代码之间这条路径的性能没有变。和默认的层比：窄的层上小批量时 `sdma` 的劣势更大（2048 行是 +5.6%，默认的层是 +3.4%），8192 行时两者都在 2% 上下。

**时间花在哪。** 用一个不在分支里的脚本，在 `LargeMRuntime._run` 发起的每个 kernel 之后记一个 CUDA event，计时条件和 bench 相同，三种方式同样轮换着跑。表里是 8 个 rank、20 次调用的平均。一个 kernel 等对端的时间算在它自己头上，所以“收尾”一栏含有等最慢的 rank 算完的时间。各栏分别取三轮的中位数，加起来比最后一栏略小；这个脚本量出的整次调用和 bench 相差 2% 以内：

| 每 rank 行数 | 方式 | 量化输入 | 清零和 `ep_prep` | `ep_plan` | `landing_plan` | `ep_mega` | 收尾 | `landing_reduce` | 整次调用 |
|---|---|---|---|---|---|---|---|---|---|
| 2048 | `atomic` | 21 | 33 | 11 | – | 1564 | 89 | – | 1734 |
| | `store` | 21 | 32 | 10 | 10 | 1553 | 102 | 42 | 1772 |
| | `sdma` | 21 | 27 | 10 | 10 | 1564 | 136 | 42 | 1820 |
| 4096 | `atomic` | 30 | 45 | 11 | – | 2738 | 116 | – | 2938 |
| | `store` | 30 | 37 | 11 | 10 | 2680 | 112 | 79 | 2975 |
| | `sdma` | 31 | 40 | 11 | 10 | 2698 | 135 | 79 | 3026 |
| 8192 | `atomic` | 45 | 65 | 13 | – | 4760 | 196 | – | 5128 |
| | `store` | 46 | 49 | 13 | 10 | 4637 | 207 | 157 | 5149 |
| | `sdma` | 46 | 48 | 13 | 11 | 4634 | 244 | 163 | 5209 |
| 16384（容量 16384） | `atomic` | 81 | 154 | 17 | – | 9313 | 264 | – | 9860 |
| | `store` | 80 | 76 | 17 | 10 | 9123 | 226 | 331 | 9869 |
| | `sdma` | 80 | 81 | 17 | 10 | 8935 | 219 | 334 | 9680 |

各栏在不同遍之间也有出入。同样的设置另有两遍（下面不留尾部那一遍里的 `atomic` 和 `store`，以及第 17 节那个实验里对称堆的一遍）：8192 行 `atomic` 的 mega kernel 是 4707 和 4682（上表 4760），收尾是 175 和 172（上表 196）；`store` 的 mega kernel 是 4651 和 4619（上表 4637）；2048 行 `sdma` 的收尾在另一遍里是 99（上表 136）。所以几十微秒的差别不能细读。

从这张表能读出：

- **求和**（`landing_reduce`）是 42 到 334 微秒，和行数成正比，相当于每秒读 3 TB 左右。
- **把原子加换成写**，mega kernel 快 0.7% 到 2.6%（11 到 190 微秒；8192 行在三遍里是 56 到 123 微秒）。省掉给 `out` 清零，16384 行时省 78 微秒，其余几档不到 20 微秒。两项加起来在 8192 行以内抵不上求和，16384 行时大致相抵。
- **默认设置下 `sdma` 和 `store` 的差别。** 8192 行以内，两者的 mega kernel 一样快（相差 −3 到 +18 微秒），`sdma` 的收尾多等 23 到 37 微秒，它比 `store` 慢的就是这一段。16384 行时 `sdma` 的 mega kernel 比 `store` 的快 188 微秒（2%），收尾也不再更长，整次调用才比 `atomic` 快。

**不留尾部时时间去了哪**（`TAIL_BLOCKS=0` 的分阶段计时）：2048 行时 `sdma` 的 mega kernel 是 1552 微秒，和 `atomic`（1555）、`store`（1543）没有差别；8192 行时是 4529 微秒，比 `store`（4651）快 122 微秒，比 `atomic`（4707）快 178 微秒。但收尾从 104 涨到 214 微秒、从 173 涨到 348 微秒，是在等最后一批搬运落地。整次调用是 1884 和 5179 微秒，比 `atomic` 慢 8.7% 和 2.8%。也就是说，计算单元完全不写对端能省下的最多是 mega kernel 的 4%，不够付求和再加上最后这段等待。多等的 0.11 到 0.18 毫秒和带宽对得上：8 个任务队列差不多同时发最后一个单元，每条链路上一下子有 5 MiB，按 2.4 节量到的速度（0.5 到 1 MiB 的 put 每条链路 33 到 39 GB/s）要 0.14 到 0.16 毫秒才搬完。

**参数的影响**（bench 脚本，容量 8192；除了默认的一行，每种设置一次运行；三个数依次是 2048、4096、8192 行）：

| 设置（其余取默认） | `sdma` | 同一遍里的 `store` |
|---|---|---|
| 默认：`TAIL_BLOCKS=4`，`SHIP_BLOCKS=2`，`QUEUES=2`（三遍的平均） | +3.4% / +1.8% / +2.6% | +1.7% / +2.0% / +1.3% |
| `TAIL_BLOCKS=0`（全部走 SDMA） | +9.3% / +5.0% / +2.4% | +1.2% / +0.5% / +1.9% |
| `TAIL_BLOCKS=2` | +5.7% / +1.9% / +1.9% | +1.2% / +1.4% / +2.5% |
| `TAIL_BLOCKS=8` | +2.1% / +1.1% / +2.9% | +1.3% / +1.1% / +1.2% |
| `TAIL_BLOCKS=16` | +2.0% / +2.1% / +1.2% | +1.6% / +2.0% / +0.5% |
| `TAIL_BLOCKS=1024`（全部直接写，一个 put 也不发） | +1.7% / +0.8% / −0.2% | +1.6% / +0.8% / −0.3% |
| `SHIP_BLOCKS=4` | +3.4% / +2.9% / +1.6% | +1.9% / +2.1% / +0.2% |
| `SHIP_BLOCKS=8` | +1.5% / +1.9% / +4.6% | +0.8% / +1.6% / +2.0% |
| `QUEUES=1` | +3.1% / +2.0% / +2.3% | +1.8% / +1.1% / +0.9% |
| `QUEUES=4` | +3.1% / +2.1% / +3.7% | +1.6% / +1.7% / +2.8% |
| `QUEUES=8` | +3.7% / +1.4% / +2.8% | +2.8% / +1.3% / +1.7% |

- **2048 行时，尾部留得越多越快**：+9.3%、+5.7%、+3.4%、+2.1%，再往上不再变。这个规模每个任务队列只有 9 到 10 块（由测试里 put 的个数反推），尾部留到 8 块时交给拷贝引擎的已经所剩无几。一个 put 也不发时 `sdma` 和 `store` 一样（三档相差不超过 0.1 个百分点），说明 `sdma` 的握手本身不花时间，慢在搬运上：在这个规模上，拷贝引擎搬的每一块都是净亏的。
- **4096 行时**从尾部留 2 块起 `sdma` 就和 `store` 分不开。**8192 行时**各种尾部设置下 `sdma` 和同一遍里的 `store` 相差 −0.6 到 +1.7 个百分点，看不出随尾部变化的趋势，在这一档的噪声以内。
- **发货单元加大没有好处。** 4 块的单元和默认没有差别。8 块的单元在 2048 行时看起来好，按块数推算是因为队列里唯一一个满的单元碰到了尾部，基本上一个 put 也没发；8192 行时是 +4.6%，这一遍里 `atomic` 再测一次也慢了 1.7%。
- **SDMA 队列数没有影响**，每个对端 1 到 8 个之间的差别在测量噪声以内。每个队列还要占显存（第 12 节），没有理由多建。

容量 16384、每 rank 16384 行时把尾部加到 8 块，`sdma` 是 −1.2%（默认是 −1.0%），没有差别。

**热权重的计时。** 测试脚本自带的计时是另一种条件：同一份权重，每条路径连续调用 20 次取平均，调用之间不冲缓存，三种方式依次测而不交替。这种条件下 mega kernel 本身快 10% 到 12%（`atomic` 在 8192 行是 4.6 毫秒，和 PR #8530 说明里的数字一致），求和却没有变快，所以 16384 行时 `sdma` 也不再占优：

| 每 rank 行数 | `atomic` | `store` | `sdma` |
|---|---|---|---|
| 8192 | 4576 | 4692（+2.5%） | 4651（+1.6%） |
| 16384（容量 16384） | 8628 | 8732（+1.2%） | 8840（+2.5%） |

这种计时每一档只是 20 次的平均，各次运行之间有出入。8192 行另外三遍（分别设了 `TAIL_BLOCKS=8`、`SHIP_BLOCKS=16`、8 个生产者）里 `store` 是 +0.6% 到 +1.5%，`sdma` 是 +0.1% 到 +1.9%；16384 行另一遍（环境里设了 `MORI_ENABLE_SDMA=1` 的那一次）是 +1.3% 和 +1.2%。2048 行一档更不稳：默认参数的两遍里 `store` 是 +3.5% 和 −3.6%，`sdma` 是 +4.9% 和 −1.8%。其余的层（DeepSeek-V4-Flash、MiMo-V2.6-Flash、a8w8）和 EP4 上，这种计时下 16384 行时 `sdma` 是 +2% 到 +7%，`store` 是 +1% 到 +3%。EP8、全部路由压到 rank 0 时，`store` 和 `atomic` 相差不到 2.5%，`sdma` 是 −1% 到 +2%。出入的一个来源后来查到了（17.7）：eager 方式下任何一个 rank 的主机线程停一下，比如一次两毫秒多的 Python 垃圾回收，都会算进这 20 次的平均值里。

用分阶段计时的脚本按相近的条件量（同一份权重连续调用，不冲缓存、不对齐各 rank，三种方式仍然交替），8192 行时是 `atomic` 4601、`store` 4711、`sdma` 4675 微秒，16384 行时是 8682、8888、8877 微秒。和冷权重比，16384 行时 `sdma` 的 mega kernel 只比 `store` 的快 14 微秒（冷权重时是 188），求和要 384 微秒（冷权重时是 334）。

**生产者个数的探针**（第 13 节第四步的命令，2.6 用；`atomic`，三种个数各占一个进程，交替着各跑两遍取平均，括号里是相对 16 个）：

| 每 rank 行数 | 8 个 | 16 个（默认） | 32 个 |
|---|---|---|---|
| 512 | 912（+1.4%） | 899 | 903（+0.4%） |
| 1024 | 1119（+1.1%） | 1107 | 1119（+1.1%） |
| 2048 | 1713（+0.7%） | 1701 | 1786（+5.0%） |
| 8192 | 5207（+1.1%） | 5151 | 5196（+0.9%） |

两遍之间最多差 2.3%（32 个、2048 行那一格，两遍是 1806 和 1766），其余的格子不超过 1%。

同一个探针换成 H = 4096 的层（`--model DeepSeek-V4-Flash`，上游代码注释里那条测量用的层），各一遍：

| 每 rank 行数 | 8 个 | 16 个（默认） | 32 个 |
|---|---|---|---|
| 512 | 545（−1.6%） | 554 | 537（−3.0%） |
| 1024 | 708（+3.3%） | 685 | 698（+1.9%） |
| 2048 | 1150（−0.3%） | 1154 | 1150（−0.4%） |
| 8192 | 3708（−0.6%） | 3730 | 3745（+0.4%） |

读法在 2.6 末尾。

**NUMA balancing 开着时**（不做第 13 节前提里的处理）：bench 的结果大体没有变，一次运行里 `store` 是 +2.4%、+1.5%、+2.0%，`sdma` 是 +3.5%、+1.8%、+2.9%，但 `atomic` 再测一次在 2048 行那一档慢了 7.0%。bench 对每次调用取三轮的中位数，躲得开大部分约 8 毫秒的停顿；这次运行里每个进程被驱逐了 144 到 521 毫秒。测试脚本自带的 20 次平均躲不开：同样的代码，16384 行一档量到过 `atomic` 12805 微秒，排除影响后是 8628。

## 16. 后续可以做的

MI300X 上测完之后的判断（DeepSeek-V4.1-Flash）：按现在的数字，这条路径在 MI300X 上不该打开。a8w4 时，sglang 用的容量以内它更慢；每 rank 16384 行时只快 1% 左右，代价是每张卡多占约 5.6 GiB 显存（SDMA 队列 2.8 GiB，两块缓冲区 2.8 GiB）。a8w8 时它在 8192 行上快 1% 左右，到 16384 行又不快了，更小的批量同样更慢。能省的时间也不多：按第 15 节的分阶段计时，即使求和一点时间都不花，`store` 在 2048 行时和 `atomic` 持平，4096 到 16384 行时快 1% 到 3%；`sdma` 在 4096 行以内仍然不快，8192 行时快 1% 到 2%，只有每 rank 16384 行时能快 5%。

如果还要做，第一件是把一个没查清的现象查清，后面几条沿用原来的单子，加上 MI300X 上量到的情况：

1. 查清每 rank 8192 行时 `sdma` 调用为什么会拖慢紧跟着的下一次调用（第 15 节）。它决定了 `sdma` 在实际模型里的代价是轮换量到的 +2.6%，还是单独跑量到的 +4.6%。
2. 求和并进下一步。求和 kernel 单独读一遍落地缓冲区；如果下游本来就要读 `out`（比如残差相加），可以合成一遍。上面那几个百分点只有这样才拿得到。
3. 收尾改用 16 字节的写，减少指令数。收益没有估计；按第 15 节，把原子加换成写本身只让 mega kernel 快 1% 到 3%。
4. 按调用规模自动选方式：所有 rank 在 `ep_prep` 之后都知道完整的计数矩阵，可以在显存里做一个一致的决定，让不该跑的那个 kernel 空转退出。按实测，没有第 2 项时，a8w4 上只有每 rank 16384 行附近该选 `sdma`，而 sglang 的容量是 8192。
5. FP8 回传：字节减半，对 `sdma` 和 `store` 都有效。这次按要求没做。
6. 分发那一半的 SDMA：针对的是中小批量，和上面几条不重叠。MI300X 上按 2.6 末尾的办法量过：DeepSeek-V4.1-Flash 的层上总时间对分发速度不敏感，DeepSeek-V4-Flash 的层上只有每 rank 512 行那一档敏感。按这个结果不值得做；MI308X 上可能不同（2.6）。

换一种机器（MI325X、MI308X）结论可能不同，按第 13 节重测一遍只要几分钟。

不在这个单子上的：把缓冲区搬进 CCO 窗口（理由在 2.5，MI300X 上的对比实验在第 17 节），以及改用引擎侧等待（2.4 末尾）。

## 17. 附录：把缓冲区搬进 CCO 窗口的实验

2.5 列了不把数据搬进 CCO 窗口的理由。做实测的这台 MI300X 能跑 CCO 窗口（2.4 末尾），所以实际搬了一次：主路径、small_M、large_M 的对称缓冲区全部放进 CCO 窗口，和放在对称堆里对比。这一节是这个实验的全部材料：补丁（17.1）、跑法（17.2）、正确性（17.3）、速度（17.4）、显存（17.5），以及之后的一轮复测（17.7：窗口在这台机器上是哪种显存，速度和它有没有关系）。

先说结论：**能跑，结果正确，速度和对称堆一样，显存没有省。** 在这台机器上换成 CCO 窗口没有收益，所以分支保持对称堆不变，补丁不合入（17.6）。

环境同第 15 节：8 × MI300X，主机 Linux 6.8，ROCm 7.2.0，torch 2.9.1，amd_mori 1.2.5，FlyDSL 0.5.3。层是 DeepSeek-V4.1-Flash，测试进程都避开了 NUMA balancing（第 13 节的前提）。

本文里和 CCO 窗口有关的实验一共五个，后两个在这一节：

| 实验 | 代码 | 结果 |
|---|---|---|
| CCO 怎么预留地址、什么时候占显存、关掉之后还不还 | 2.3 里的脚本（全文） | 2.3 |
| SDMA 的带宽和两端是哪种内存有没有关系 | 分支里的 `op_tests/multigpu_tests/bench_sdma_backends.py` | 2.4 |
| 这台机器上 CCO 窗口会不会落到主机内存里 | 上一行的脚本，MORI 的 `vmm_peer_probe.cpp`，和一个各建一块窗口再看显存和主机内存的小脚本（没有附） | 2.4 末尾 |
| MegaMoE 的缓冲区整个搬进 CCO 窗口 | 17.1 的补丁 | 17.3 到 17.5 |
| 对称堆和 CCO 窗口各是哪种显存（经缓存还是不经缓存），MegaMoE 的速度和它有没有关系 | 17.7 里的脚本（全文），17.1 的补丁加 MORI 的两个环境变量 | 17.7 |

### 17.1 补丁

实验用的代码改动全部在下面，对着分支的 `963eeaaff`。只改 `aiter/ops/flydsl/kernels/mega_moe_gfx942/host.py` 一个文件，加 124 行、删 2 行。它不在分支里。

```diff
--- a/aiter/ops/flydsl/kernels/mega_moe_gfx942/host.py
+++ b/aiter/ops/flydsl/kernels/mega_moe_gfx942/host.py
@@ -4,14 +4,23 @@
 compile-time key), launched on the current stream through ``tensor_shim._run_compiled``.

 Every launcher takes raw i64 addresses (``fx.Int64``), i32 / f32 scalars and the
-stream, so its compiled form depends on the device and the compile-time key only."""
+stream, so its compiled form depends on the device and the compile-time key only.
+
+Experiment (not for merging): ``AITER_MEGA_GFX942_MEM=cco`` takes the symmetric buffers of
+the three paths from one MORI CCO window (HIP VMM memory, ``CcoHeap``) instead of the MORI
+symmetric heap. The kernels are the same: they only ever see addresses."""

 import functools
+import logging
+import os

 import torch

 from ..tensor_shim import _run_compiled, current_stream_arg

+_MEM_BACKENDS = ("shmem", "cco")
+_SIZE_UNITS = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}
+

 @functools.cache
 def launcher(builder, device, **key):
@@ -28,9 +37,115 @@
     _run_compiled(fn, *raw, current_stream_arg())


+def mem_backend():
+    """Where the symmetric buffers live: "shmem" (the MORI symmetric heap) or "cco"."""
+    name = os.environ.get("AITER_MEGA_GFX942_MEM", "shmem")
+    if name not in _MEM_BACKENDS:
+        raise ValueError(
+            f"AITER_MEGA_GFX942_MEM={name!r}: expected one of {_MEM_BACKENDS}"
+        )
+    return name
+
+
+def _size(text):
+    """Bytes of a size as MORI_SHMEM_HEAP_SIZE writes it: "8G", "512M", or plain bytes."""
+    text = text.strip().upper().removesuffix("B").removesuffix("I")
+    unit = _SIZE_UNITS.get(text[-1:], 1)
+    return int(float(text[:-1] if unit > 1 else text) * unit)
+
+
+class CcoHeap:
+    """One MORI CCO window per rank, cut up as the symmetric heap is: the same blocks in
+    the same order on every rank, never freed. One window, because on ROCm 7.0 - 7.2.x
+    hipMemSetAccess fails on a second block of another size in the same reservation
+    (MORI's known issues; reproduced on ROCm 7.2.0), and of the heap's size
+    (AITER_MEGA_GFX942_CCO_HEAP, else MORI_SHMEM_HEAP_SIZE, else MORI's 4 GiB), so that it
+    holds what the heap would.
+
+    A peer's address of a block is this rank's address plus (peer - rank) x ``stride``:
+    every rank's window sits at the same offset of its slot of the reservation."""
+
+    _heap = None
+    ALIGN = 4096
+
+    @classmethod
+    def get(cls):
+        """Collective: every rank asks at the same point (its first symmetric buffer)."""
+        if cls._heap is None:
+            cls._heap = cls()
+        return cls._heap
+
+    def __init__(self):
+        import torch.distributed as dist
+        from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements, Communicator
+
+        if not dist.is_initialized():
+            raise RuntimeError(
+                "AITER_MEGA_GFX942_MEM=cco takes the EP ranks to be torch.distributed's world"
+            )
+        rank, world = dist.get_rank(), dist.get_world_size()
+        size = _size(
+            os.environ.get("AITER_MEGA_GFX942_CCO_HEAP")
+            or os.environ.get("MORI_SHMEM_HEAP_SIZE")
+            or "4G"
+        )
+        uid = [Communicator.get_unique_id() if rank == 0 else None]
+        dist.broadcast_object_list(uid, src=0)
+        # per_rank_vmm reserves addresses only (MORI rounds it up to 4 GiB); alloc_mem takes the device memory.
+        self.comm = Communicator.init(world, rank, uid[0], per_rank_vmm=size)
+        self.mem = self.comm.alloc_mem(size)
+        self.window = self.comm.register_window(self.mem.ptr, self.mem.size)
+        reqs = CCODevCommRequirements()
+        reqs.gda_connection_type = GDA_CONNECTION_NONE
+        reqs.gda_signal_count = 0
+        reqs.gda_counter_count = 0
+        reqs.sdma_queue_count = 0
+        self.dev_comm = self.comm.create_dev_comm(reqs)
+        self.rank = int(self.dev_comm.lsa_rank)
+        self.stride = int(self.dev_comm.per_rank_size)
+        self.base, self.size, self.used = int(self.mem.ptr), int(self.mem.size), 0
+        self.device = torch.device("cuda", torch.cuda.current_device())
+        if self.rank != rank or int(self.dev_comm.lsa_size) != world:
+            raise RuntimeError(
+                f"AITER_MEGA_GFX942_MEM=cco: MORI sees rank {self.rank} of {self.dev_comm.lsa_size} "
+                f"on this node, torch.distributed rank {rank} of {world}"
+            )
+        logging.getLogger("aiter").info(
+            "mega_moe_gfx942: symmetric buffers in a CCO window of %d MiB (AITER_MEGA_GFX942_MEM=cco), "
+            "%d GiB of addresses per rank",
+            self.size >> 20,
+            self.stride >> 30,
+        )
+
+    def alloc(self, nbytes):
+        """-> the address of ``nbytes`` of the window (the next ones)."""
+        start = -(-self.used // self.ALIGN) * self.ALIGN
+        if start + nbytes > self.size:
+            raise RuntimeError(
+                f"AITER_MEGA_GFX942_MEM=cco: the window of {self.size >> 20} MiB is full "
+                f"({start >> 20} MiB used, {nbytes >> 20} MiB asked): raise "
+                "AITER_MEGA_GFX942_CCO_HEAP (or MORI_SHMEM_HEAP_SIZE)"
+            )
+        self.used = start + nbytes
+        return self.base + start
+
+    def owns(self, ptr):
+        return self.base <= ptr < self.base + self.size
+
+
 def symmetric(shape, dtype):
     """A zeroed tensor in the MORI symmetric heap (collective: every rank allocates the
-    same tensors in the same order)."""
+    same tensors in the same order); in the CCO window with AITER_MEGA_GFX942_MEM=cco."""
+    if mem_backend() == "cco":
+        from mori.tensor_utils import from_gpu_ptr
+
+        heap = CcoHeap.get()
+        shape = tuple(shape)
+        nbytes = torch.Size(shape).numel() * dtype.itemsize
+        with torch.cuda.device(heap.device):
+            t = from_gpu_ptr(heap.alloc(nbytes), shape, dtype)
+        t.zero_()
+        return t
     from mori.shmem import mori_shmem_create_tensor

     t = mori_shmem_create_tensor(shape, dtype)
@@ -40,6 +155,13 @@

 def peer_table(t, rank, world_size):
     """int64 [world_size]: every rank's address of the symmetric tensor ``t``."""
+    heap = CcoHeap._heap
+    if heap is not None and heap.owns(t.data_ptr()):
+        return torch.tensor(
+            [t.data_ptr() + (p - rank) * heap.stride for p in range(world_size)],
+            dtype=torch.int64,
+            device=t.device,
+        )
     import mori.shmem as ms

     return torch.tensor(
```

这个补丁做的事：

- **开关。** 环境变量 `AITER_MEGA_GFX942_MEM`：`shmem`（默认）是原来的行为，`cco` 把对称缓冲区放进 CCO 窗口。不设时走的代码和分支相同。
- **`CcoHeap`：每个 rank 一块窗口**，在分配第一个对称缓冲区时建。走的是 2.3 的前三步：rank 0 取一个 id 广播出去，`Communicator.init` 预留地址，`alloc_mem` 占显存，`register_window` 让各 rank 互相映射。之后的 `create_dev_comm` 只是为了取每格地址的步长（`per_rank_size`）。GDA、信号槽、SDMA 队列都不要，窗口建好后不释放。
- **`symmetric()`：从窗口里依次切。** 每个缓冲区按 4096 字节对齐，接在上一个后面，不释放。各 rank 按同样的顺序要同样大小的缓冲区（对称堆本来就是这个约定），所以同一个缓冲区在各 rank 的窗口里偏移相同。切出来的地址用 `mori.tensor_utils.from_gpu_ptr` 包成 torch 张量，再清零。
- **`peer_table()`：对端的地址自己算。** 窗口里的缓冲区，rank p 的地址是“自己的地址加（p − 自己的号）× 步长”（2.3 的第 4 步）。不在窗口里的仍然问 `shmem_ptr_p2p`。
- **窗口的大小**取 `AITER_MEGA_GFX942_CCO_HEAP`，没设就取 `MORI_SHMEM_HEAP_SIZE`，再没有就是 4G。也就是默认和它替换的堆一样大，原来够用的设置换过来也够用；放不下时报错，提示调这两个变量。

只建一整块窗口、而不是每个缓冲区一块，是因为这台机器的 ROCm 7.2.0 上，同一个 communicator 里第二块大小不同的显存申请不下来（2.3 的实测，2.5 第 3 条），而 MegaMoE 的缓冲区大小各不相同。

没有动的：

- **kernel。** 它们只拿地址（2.5 第 1 条）。
- **三处 `shmem_barrier_all()`。** 仍然走 `mori.shmem`，所以对称堆照常初始化，只是里面不再放缓冲区。
- **`sdma` 方式的 SDMA 队列。** 仍然来自 `SdmaQueues` 那个不建窗口的 communicator。打开 `cco` 之后，一个进程里有两个 CCO communicator：一个只有队列，一个只有窗口。拷贝引擎写入的落地缓冲区这时在窗口里，也就是 2.4 那张表里“普通显存到 CCO 窗口”的组合。
- **测试脚本和 bench 脚本。**

和跑出下面数字的代码相比，这份补丁只有两处出入，都不影响行为：打日志的那一句是第一遍测试之后加的；`CcoHeap` 注释里有一处措辞是全部跑完之后改的。

### 17.2 怎么跑

把上面的 diff 存成一个文件（下面叫 `cco_window.patch`），打在 Python 实际 import 的那份 aiter 源码上，设一个环境变量。其余和第 13 节的第一步、第二步完全一样：

```bash
git apply cco_window.patch
export AITER_MEGA_GFX942_MEM=cco

python3 op_tests/multigpu_tests/test_mega_moe_gfx942.py --combine store sdma
python3 op_tests/multigpu_tests/bench_mega_moe_gfx942.py \
    --configs sglang sglang+store sglang+sdma sglang#2 \
    --cases extend:2048 extend:4096 extend:8192 --mtpr 8192

unset AITER_MEGA_GFX942_MEM
git apply -R cco_window.patch
```

窗口确实用上了的标志有两个。一是 rank 0 在建窗口时打一行日志（bench 脚本把 `MORI_SHMEM_HEAP_SIZE` 设成 8G，所以是 8192 MiB；测试脚本设的是 16G）：

```text
[aiter] mega_moe_gfx942: symmetric buffers in a CCO window of 8192 MiB (AITER_MEGA_GFX942_MEM=cco), 8 GiB of addresses per rank
```

二是每张卡的显存多出窗口的大小（17.5）。

对比的跑法：两种内存用的是同一份打了补丁的代码，只差这个环境变量取 `shmem` 还是 `cco`。每一遍是一个新进程，两种内存一遍隔一遍地交替着跑，这样机器状态的慢漂移对两边是一样的。

跑了这些：

| 测量 | 命令 | 遍数 |
|---|---|---|
| 正确性（17.3） | 第 13 节第一步的测试，6 组配置 | CCO 窗口各一遍；对称堆上同样的 6 组在第 14 节 |
| 三种合并方式，容量 8192（17.4） | 第 13 节第二步的命令 | 两种内存各三遍 |
| 三种合并方式，容量 16384（17.4） | 同一条命令，换成 `--cases extend:8192 extend:16384 --mtpr 16384` | 各两遍 |
| 三条路径上的小调用（17.4） | bench 脚本不带参数 | 各两遍 |
| 一次调用的各个阶段（17.4） | 第 15 节“时间花在哪”用的脚本，每 rank 2048 和 8192 行 | 各一遍 |
| 显存（17.5） | bench 脚本建一个实例，同时采样每张卡的显存 | 四种设置各一遍 |

另外不经过 MegaMoE、单独验证过 `CcoHeap`：8 个 rank 各建一块 4 GiB 的窗口，各切三块大小不同的缓冲区，每个 rank 按 `peer_table()` 算出的地址往每个 rank 的每一块里写一个值。每张卡的显存正好多 4096 MiB；8 个 rank 都读到了全部 8 个 rank 写进来的值，其余位置仍然是零。

### 17.3 正确性

第 13 节第一步的测试（`--combine store sdma`），设了 `AITER_MEGA_GFX942_MEM=cco`，6 组配置各一遍。测试脚本默认把 `MORI_SHMEM_HEAP_SIZE` 设成 16G，所以窗口是 16 GiB。最后一列是每组逐位对比的用例里，一个 rank 在两次调用里发出的 put 的最大个数：

| 配置 | 检查项 | 逐位对比的用例 | put 的个数 |
|---|---|---|---|
| DeepSeek-V4.1-Flash，a8w4，其余默认 | 147 项通过 | 6 | 186、264、266、740、2642、6106 |
| 同上，容量 8192（`--mtpr 8192`） | 129 项通过 | 4 | 186、264、1288、3036 |
| 同上，a8w8（`--quant a8w8`） | 147 项通过 | 6 | 186、264、266、740、2642、6106 |
| 同上，EP4（`--world 4`） | 147 项通过 | 6 | 166、288、192、416、1200、3104 |
| DeepSeek-V4-Flash，a8w4 | 147 项通过 | 6 | 136、184、224、728、2576、6088 |
| MiMo-V2.6-Flash，a8w4 | 147 项通过 | 6 | 144、190、336、988、3472、8144 |

合计 864 项检查、34 个逐位对比的用例，全部通过，没有一次报错或卡住。和对称堆上同样的 6 组（第 14 节）对照：

- **通过的项数相同，put 的个数逐个相同。** 上表最后一列的每一个数都和对称堆的那一遍一样：`sdma` 走的是同一条发货路径，只是目的地址换成了窗口里的。
- **和 fp32 参考值的偏差相同。** 最大偏差是主路径 0.29，large_M 的 `atomic`、`store`、`sdma` 都是 0.29，small_M 0.25；落地合并和 `atomic` 在同一个用例里最多差 0.011。对称堆上是同样的四个数。
- **逐位对比的结论相同。** `sdma` 和 `store` 的输出逐位相同；每行只有一个非零权重时三种方式逐位相同。

测试脚本原有的情形都跑到了：三条路径，CUDA graph 的捕获和回放，容量 1000 到 16384（最后一个是宽地址 kernel），全部路由压到 rank 0，有空 rank 和 padding 行的调用。

有一项检查在 CCO 窗口下是空转的。`test_capacity_checked_before_allocation` 靠拦截 `mori_shmem_create_tensor` 来确认“容量超限的实例在被拒绝之前没有分配对称缓冲区”；缓冲区从窗口里切时它拦不到。“容量超限会被拒绝”那一半仍然有效。

### 17.4 速度

**三种合并方式。** 第 13 节第二步的 bench（a8w4，冷权重，单位是微秒）。每一行先列各遍的数，再列平均；最后一列是 CCO 窗口的平均相对对称堆的平均。容量 8192，两种内存各三遍：

| 每 rank 行数 | 方式 | 对称堆：各遍 | 对称堆：平均 | CCO 窗口：各遍 | CCO 窗口：平均 | CCO 窗口相对对称堆 |
|---|---|---|---|---|---|---|
| 2048 | `atomic` | 1717、1699、1701 | 1706 | 1694、1710、1709 | 1704 | −0.1% |
| 2048 | `store` | 1743、1724、1741 | 1736 | 1727、1739、1749 | 1738 | +0.1% |
| 2048 | `sdma` | 1766、1769、1767 | 1767 | 1763、1761、1758 | 1761 | −0.4% |
| 2048 | `atomic` 再测一次 | 1712、1709、1714 | 1712 | 1705、1711、1711 | 1709 | −0.2% |
| 4096 | `atomic` | 2960、2948、2981 | 2963 | 2985、2988、2974 | 2982 | +0.7% |
| 4096 | `store` | 3036、3019、3048 | 3034 | 3035、3033、3012 | 3026 | −0.3% |
| 4096 | `sdma` | 3014、3018、3051 | 3028 | 3022、3028、3035 | 3028 | +0.0% |
| 4096 | `atomic` 再测一次 | 2975、2961、2998 | 2978 | 2976、2994、2970 | 2980 | +0.1% |
| 8192 | `atomic` | 5210、5210、5185 | 5202 | 5193、5213、5229 | 5212 | +0.2% |
| 8192 | `store` | 5260、5295、5267 | 5274 | 5275、5284、5286 | 5282 | +0.1% |
| 8192 | `sdma` | 5348、5385、5385 | 5372 | 5355、5348、5366 | 5356 | −0.3% |
| 8192 | `atomic` 再测一次 | 5273、5289、5305 | 5289 | 5233、5269、5246 | 5249 | −0.7% |

容量 16384（宽地址的 kernel），各两遍：

| 每 rank 行数 | 方式 | 对称堆：各遍 | 对称堆：平均 | CCO 窗口：各遍 | CCO 窗口：平均 | CCO 窗口相对对称堆 |
|---|---|---|---|---|---|---|
| 8192（容量 16384） | `atomic` | 5081、5066 | 5074 | 5065、5103 | 5084 | +0.2% |
| 8192（容量 16384） | `store` | 5201、5152 | 5176 | 5175、5186 | 5181 | +0.1% |
| 8192（容量 16384） | `sdma` | 5182、5217 | 5200 | 5206、5195 | 5201 | +0.0% |
| 8192（容量 16384） | `atomic` 再测一次 | 5142、5162 | 5152 | 5155、5126 | 5140 | −0.2% |
| 16384（容量 16384） | `atomic` | 9924、9905 | 9914 | 9917、9912 | 9914 | +0.0% |
| 16384（容量 16384） | `store` | 9967、9994 | 9980 | 9990、9999 | 9995 | +0.1% |
| 16384（容量 16384） | `sdma` | 9812、9833 | 9823 | 9841、9825 | 9833 | +0.1% |
| 16384（容量 16384） | `atomic` 再测一次 | 9920、9944 | 9932 | 9944、9916 | 9930 | −0.0% |

两张表的 20 行里，CCO 窗口相对对称堆是 −0.7% 到 +0.7%：7 行快，9 行慢，4 行相同，平均相差不到 0.1%。同一种内存自己的几遍之间，一行里最多相差 1.2%（容量 8192）和 1.0%（容量 16384），比两种内存之间的差别还大。所以读出来的是没有差别。

三种方式之间的关系也没有变。下表是两种新方式相对同一种内存上的 `atomic`（各遍平均值之比）：

| 每 rank 行数 | 对称堆：`store` | 对称堆：`sdma` | CCO 窗口：`store` | CCO 窗口：`sdma` |
|---|---|---|---|---|
| 2048 | +1.8% | +3.6% | +2.0% | +3.3% |
| 4096 | +2.4% | +2.2% | +1.5% | +1.5% |
| 8192 | +1.4% | +3.3% | +1.3% | +2.8% |
| 8192（容量 16384） | +2.0% | +2.5% | +1.9% | +2.3% |
| 16384（容量 16384） | +0.7% | −0.9% | +0.8% | −0.8% |

两边都是：每 rank 8192 行以内两种新方式比 `atomic` 慢，16384 行时 `sdma` 快 1% 左右。落地缓冲区放进 CCO 窗口之后，拷贝引擎是往窗口里写，`sdma` 相对 `atomic` 并没有因此变好。这是 2.4 的结论（SDMA 的速度和内存来源无关）在整条路径上的对应。

**三条路径上的小调用。** bench 脚本不带参数时，跑的是 sglang 的步子组合（3 种 decode 步，3 种 extend 步）和 6 种配置。小调用里轮询标志占的比重大：2.5 第 3 条里“ROCm 7.2.x 上 CCO 窗口里的标志轮询起来更慢”如果在这台机器上成立，应该在这里显形。6 种配置在两种步子上各走哪条路径：

| 配置 | decode 步 | extend 步 |
|---|---|---|
| `sglang`、`sglang#2` | small_M | large_M |
| `main128+large` | 主路径（容量 128） | large_M |
| `small+main` | small_M | 主路径（容量 8192） |
| `main` | 主路径（容量 8192） | 主路径（容量 8192） |
| `large` | large_M | large_M |

两种内存各两遍取平均，每格是“对称堆 / CCO 窗口”，单位是微秒：

| 调用 | `sglang` | `main128+large` | `small+main` | `main` | `large` | `sglang#2` |
|---|---|---|---|---|---|---|
| decode，每 rank 4 个 token | 160 / 160 | 193 / 192 | 160 / 159 | 192 / 191 | 393 / 393 | 153 / 154 |
| decode，每 rank 16 个 token | 273 / 273 | 318 / 317 | 271 / 270 | 322 / 322 | 656 / 657 | 267 / 267 |
| decode，每 rank 24 个 token | 288 / 289 | 340 / 339 | 286 / 286 | 345 / 345 | 685 / 685 | 285 / 284 |
| extend，每 rank 512 行 | 903 / 902 | 901 / 901 | 672 / 674 | 672 / 674 | 902 / 901 | 903 / 902 |
| extend，每 rank 2048 行 | 1531 / 1535 | 1546 / 1552 | 1679 / 1681 | 1682 / 1682 | 1545 / 1547 | 1531 / 1536 |

（extend 2048 一行是两种步子的平均，其中一种有两个 rank 是空的，所以比上面 2048 行的数小。）30 个格子里最大的差别是 0.7%，绝对值不超过 6 微秒；decode 的 18 个格子相差不超过 2 微秒。MORI 在别的机器上量到的 10 到 15 微秒，这里没有出现；原因在 17.7。

**一次调用的各个阶段。** 第 15 节“时间花在哪”用的脚本，容量 8192，两种内存各一遍（8 个 rank、20 次调用的平均，单位是微秒）：

| 每 rank 行数 | 方式 | 内存 | 量化输入 | 清零和 `ep_prep` | `ep_plan` | `landing_plan` | `ep_mega` | 收尾 | `landing_reduce` | 整次调用 |
|---|---|---|---|---|---|---|---|---|---|---|
| 2048 | `atomic` | 对称堆 | 20 | 33 | 11 | – | 1551 | 89 | – | 1707 |
| | | CCO 窗口 | 20 | 38 | 11 | – | 1550 | 83 | – | 1726 |
| | `store` | 对称堆 | 20 | 28 | 10 | 10 | 1538 | 98 | 42 | 1759 |
| | | CCO 窗口 | 20 | 28 | 10 | 10 | 1553 | 92 | 42 | 1768 |
| | `sdma` | 对称堆 | 20 | 28 | 10 | 10 | 1550 | 99 | 42 | 1774 |
| | | CCO 窗口 | 20 | 27 | 10 | 10 | 1556 | 109 | 43 | 1779 |
| 8192 | `atomic` | 对称堆 | 45 | 56 | 13 | – | 4682 | 172 | – | 5006 |
| | | CCO 窗口 | 45 | 59 | 13 | – | 4768 | 187 | – | 5102 |
| | `store` | 对称堆 | 47 | 65 | 13 | 10 | 4619 | 197 | 155 | 5130 |
| | | CCO 窗口 | 46 | 61 | 13 | 11 | 4641 | 175 | 159 | 5140 |
| | `sdma` | 对称堆 | 46 | 44 | 13 | 11 | 4627 | 251 | 163 | 5206 |
| | | CCO 窗口 | 45 | 39 | 13 | 11 | 4670 | 192 | 163 | 5175 |

行数据的分发和回传都在 `ep_mega` 里。它在两种内存上相差 −0.1% 到 +1.8%，整次调用相差 −0.6% 到 +1.9%。这一组每种内存只有一遍，而同一种内存自己的几遍之间出入就有这么大：对称堆上 8192 行的 `atomic`，`ep_mega` 在三遍里是 4682、4707、4760，整次调用是 5006、5039、5128（第 15 节）。求和（`landing_reduce`，读的是落地缓冲区）相差不超过 4 微秒。

**测试脚本自带的计时。** 这是热权重的计时，每格只是 20 次连续调用的平均，每组配置每种内存只有一遍（第 15 节）。6 组配置里每 rank 8192 行以上的 36 个格子，CCO 窗口相对对称堆是 −0.7% 到 +0.8%。2048 行的格子出入大：EP8 的 24 个格子是 −3.9% 到 +2.8%，平均 0.0%；EP4 的 6 个格子都偏慢，其中均匀路由的三种方式慢 11% 到 13%（2212、2159、2157 微秒变成 2476、2392、2440），全部压到 rank 0 的慢 1% 到 4%。同一遍里同样规模的主路径只差 1.0%（1918 和 1938 微秒），它的缓冲区同样在窗口里。这种计时在 2048 行一档本来就不稳（第 15 节）：同样的代码、同样在对称堆上，EP8 的 `atomic` 这一格在 9 遍之间是 1663 到 1832 微秒，相差 10%。EP4 当时只有这一对运行，bench 脚本又只有 EP8，单凭这一对判断不了它是不是真的差别。之后专门复测了：同样的测试在几种内存上各跑了几轮，这个差别没有复现（17.7）。

### 17.5 显存

bench 脚本建一个实例（容量 8192，`atomic`，`--copies 2`）时采样每张卡的显存，取峰值。下表是 GPU 0 的数；每一行里 8 张卡相对第一行的变化量都相同：

| 设置 | 对称堆 | CCO 窗口 | 显存峰值 | 相对第一行 |
|---|---|---|---|---|
| 分支的默认（bench 脚本把 `MORI_SHMEM_HEAP_SIZE` 设成 8G） | 8 GiB | – | 51608 MiB | – |
| `AITER_MEGA_GFX942_MEM=cco`，其余不变 | 8 GiB | 8 GiB | 59799 MiB | +8.0 GiB |
| 同上，再设 `AITER_MEGA_GFX942_CCO_HEAP=3G` 和 `MORI_SHMEM_HEAP_SIZE=1G` | 1 GiB | 3 GiB | 47511 MiB | −4.0 GiB |
| 不用 CCO（没打补丁的代码），只设 `MORI_SHMEM_HEAP_SIZE=3G` | 3 GiB | – | 46489 MiB | −5.0 GiB |

四行各自减掉堆和窗口的大小，剩下的都在 43415 到 43417 MiB 之间。从这张表能读出：

- **窗口和堆一样，建的时候一次占满**，占的就是给它定的大小，和里面实际放了多少无关（这个实例实际用到 2.4 GiB：large_M 的 2.08 GiB 加 small_M 的 0.30 GiB，见第 12 节）。第二行多出来的 8 GiB 就是窗口；这时对称堆照常占着 8 GiB，只是空着。
- **省下来的显存来自把大小定小，而这件事对称堆自己就能做**（第四行），还少占 1 GiB：用 CCO 窗口时对称堆得留着（三处 `shmem_barrier_all()` 要它），实验里缩到 1 GiB。
- **“按每个缓冲区的大小占、用完就还”在这个 ROCm 版本上做不到**：几块大小不同的显存申请不下来，`close()` 之后驱动报的占用也不降（2.3）。

### 17.6 结论，以及没有覆盖的

在这台 MI300X 上（Linux 6.8，ROCm 7.2.0），把三条路径的缓冲区整个放进 CCO 窗口：

| 看的是什么 | 结果 |
|---|---|
| 功能 | 没有多出来的。kernel 不变；`sdma` 要的队列和信号槽本来就不需要窗口 |
| 正确性 | 864 项检查通过，和对称堆逐项一致 |
| 速度 | 一样。冷权重的 bench 一共 50 个格子，最大差 0.7%，小于同一种内存各遍之间的出入；`sdma` 相对 `atomic` 的位置没有变。之后把堆和窗口各换一种显存、凑成四种内存再比，结论相同（17.7） |
| 显存 | 没有省。窗口和堆一样先定大小、一次占满，另外还要留一个小的对称堆 |
| 代价 | 多出对内核、驱动、ROCm 版本的要求（2.5 第 3 条）：有没有内核问题要逐台查，ROCm 7.0 到 7.2.x 上只能用一整块窗口。三条路径在每种目标机器上都要重新验证 |

所以分支保持对称堆不变，这个补丁只作为实验记录留在这里。什么情况下值得重新考虑，见 2.5 末尾。

没有覆盖的：

- **别的机器和软件版本。** 只有这一台机器、这一个 ROCm 版本、这一个内核。有 2.5 第 3 条那个内核问题的机器上，按机理 CCO 窗口会慢得多，没有见过。
- **每个缓冲区一块窗口、按需占用的做法。** 这个 ROCm 版本上申请不下来（2.3），试不了；按 MORI 的 known-issues，要 ROCm 7.14 以上才有条件试。
- **bench 只比了 DeepSeek-V4.1-Flash 的 a8w4、EP8、均匀路由。** a8w8、EP4、另外两种层只有正确性测试和它自带的计时。其中 EP4 用自带的计时复测过几轮（17.7）。
- **sglang 里的端到端**：没有做，目前只看 kernel 本身的性能。
- **长时间运行**：每一遍只有几分钟。

### 17.7 复测：窗口是哪种显存，速度和它有没有关系

17.4 留下两件事没有查清：

- 测试脚本自带的计时里，EP4、每 rank 2048 行、均匀路由的三个 large_M 格子，CCO 窗口慢了 11% 到 13%，但只有一对运行。
- 2.5 第 3 条的第三个已知问题：ROCm 7.2.x 上 CCO 窗口拿不到“不经缓存”的显存，MORI 自己的 CCO 合并因此变慢。这台机器正是 ROCm 7.2.0。前面只量到小调用没有差别，没有查这个问题在这里成不成立，也没有查上一条是不是它造成的。

2026-12-03 把两件事都查了。先说结论：

| 问的是什么 | 结果 |
|---|---|
| 这台机器上 CCO 窗口是哪种显存 | 普通（经缓存）的显存，不管向 HIP 要的是哪一种；对称堆是不经缓存的。MORI 的这个已知问题在这里成立，所以前面比的“对称堆和 CCO 窗口”同时也是“不经缓存和经缓存” |
| MegaMoE 的 kernel 因此变慢吗 | 没有。同一份代码放在四种内存上，冷权重的 bench 有 60 个差值，在 −0.5% 到 +0.9% 之间，平均 +0.1%，小于同一种内存各遍之间的出入；4 到 24 个 token 的 decode 调用相差不超过 3 微秒 |
| EP4 那三个格子 | 没有复现。同样的测试在四种内存上重跑了十一遍，窗口不比堆慢；同一种内存自己的几遍之间就差到 10% |
| 自带的计时里还有没有别的差别 | 有一格在窗口里每一遍都慢 8%。原因是一个 rank 的 Python 垃圾回收正好落在这一格的 20 次计时调用里，和 kernel、和显存的种类都无关；关掉回收就没有了 |

**四种内存。** 都是打了 17.1 补丁的同一份代码，只差环境变量（后两个变量是 MORI 的）：

| 叫法 | 环境变量 | 向 HIP 要的是什么 |
|---|---|---|
| 对称堆 | 都不设，分支的默认 | 不经缓存的显存（`hipExtMallocWithFlags`，标志是 `hipDeviceMallocUncached`） |
| 对称堆，普通显存 | `MORI_SHMEM_HEAP_TYPE=normal` | 普通显存（`hipMalloc`） |
| CCO 窗口 | `AITER_MEGA_GFX942_MEM=cco` | HIP VMM，不经缓存（MORI 的默认） |
| CCO 窗口，要 pinned | 再加 `CCO_UNCACHED_WINDOW=0` | HIP VMM，pinned |

第四种是 known-issues 给的判别办法：设了 `CCO_UNCACHED_WINDOW=0` 如果什么都不变，说明窗口本来就没有拿到不经缓存的显存。

**探针：堆和窗口各是哪种显存。** kernel 问不出自己拿到的显存是哪一种，但能从行为上看出来。反复读同样的几 KiB：经缓存的映射由本 GPU 的缓存供数；不经缓存的每次都要真的去读显存，隔着一个 GPU 时就慢得多。下面的脚本只依赖 torch 和 MORI，两张卡就能跑。每个 rank 在对称堆和 CCO 窗口里各放一张 16 KiB 的表，rank 0 用 `torch.index_select` 从表里随机取 100 万个元素，先取自己的那一张，再按对端地址取 rank 1 的那一张。分支里没有这个文件，存成 `memory_kind_probe.py` 就能用：

```python
"""对称堆和 CCO 窗口各是哪种显存：从对端看，是经缓存的还是不经缓存的。

    torchrun --standalone --nproc_per_node=2 memory_kind_probe.py
    MORI_SHMEM_HEAP_TYPE=normal CCO_UNCACHED_WINDOW=0 \
        torchrun --standalone --nproc_per_node=2 memory_kind_probe.py

每个 rank 在对称堆和 CCO 窗口里各放一张 16 KiB 的表。rank 0 用 torch.index_select 从表里
随机取 100 万个元素：先取自己的那一张，再按对端地址取 rank 1 的那一张。读的始终是同样的
16 KiB：经缓存的映射由本 GPU 的缓存供数，和取自己的一样快；不经缓存的每次都要去读对端的显存。
"""

import os
import time

import torch
import torch.distributed as dist

TABLE, PICKS, MiB = 4096, 1 << 20, 1 << 20


def main():
    os.environ.setdefault("MORI_SHMEM_HEAP_SIZE", "1G")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    dist.init_process_group(backend="cpu:gloo")
    rank, world = dist.get_rank(), dist.get_world_size()

    import mori.shmem as ms
    from mori.cco import GDA_CONNECTION_NONE, CCODevCommRequirements, Communicator, UniqueId
    from mori.tensor_utils import from_gpu_ptr

    # 对称堆里的表。
    torch._C._distributed_c10d._register_process_group("default", dist.group.WORLD)
    ms.shmem_torch_process_group_init("default")
    heap = ms.mori_shmem_create_tensor((TABLE,), torch.float32)

    # CCO 窗口里的表（2.3 的第 1 到 3 步）。
    uid = [bytes(Communicator.get_unique_id()) if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = Communicator.init(world, rank, UniqueId.from_bytes(uid[0]), per_rank_vmm=4 << 30)
    block = comm.alloc_mem(64 * MiB)
    win = comm.register_window(block.ptr, block.size)
    reqs = CCODevCommRequirements()
    reqs.gda_connection_type = GDA_CONNECTION_NONE
    dc = comm.create_dev_comm(reqs)
    window = from_gpu_ptr(block.ptr, (TABLE,), torch.float32)

    heap.zero_()
    window.zero_()
    torch.cuda.synchronize()
    dist.barrier()

    if rank == 0:
        own = {"对称堆": heap, "CCO 窗口": window}
        # rank 1 的两张表在本进程里的地址：堆的问 MORI，窗口的自己算（2.3 的第 4 步）。
        peer = {
            "对称堆": ms.shmem_ptr_p2p(heap.data_ptr(), rank, 1),
            "CCO 窗口": block.ptr + (1 - dc.lsa_rank) * dc.per_rank_size,
        }
        peer = {name: from_gpu_ptr(address, (TABLE,), torch.float32) for name, address in peer.items()}
        picks = torch.randint(0, TABLE, (PICKS,), device="cuda", dtype=torch.int32)
        out = torch.empty(PICKS, device="cuda")

        def gather_ms(table, reps):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(reps):
                torch.index_select(table, 0, picks, out=out)
            torch.cuda.synchronize()
            return (time.perf_counter() - start) / reps * 1e3

        for name in own:  # 预热
            gather_ms(own[name], 3)
            gather_ms(peer[name], 3)
        print(
            f"MORI_SHMEM_HEAP_TYPE={os.environ.get('MORI_SHMEM_HEAP_TYPE', '（没设）')} "
            f"CCO_UNCACHED_WINDOW={os.environ.get('CCO_UNCACHED_WINDOW', '（没设）')}",
            flush=True,
        )
        for name in own:
            mine = min(gather_ms(own[name], 20) for _ in range(5))
            theirs = min(gather_ms(peer[name], 20) for _ in range(5))
            print(
                f"{name}：取自己的表 {mine * 1e3:.1f} 微秒，取 rank 1 的表 {theirs * 1e3:.1f} 微秒（{theirs / mine:.1f} 倍）",
                flush=True,
            )
        del own, peer, picks, out

    dist.barrier()
    del heap, window
    dc.close()
    win.close()
    block.close()
    comm.destroy()
    ms.shmem_finalize()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

**实测**（2 × MI300X，ROCm 7.2.0，amd_mori 1.2.5），先是默认设置，再是两个变量都设：

```text
MORI_SHMEM_HEAP_TYPE=（没设） CCO_UNCACHED_WINDOW=（没设）
对称堆：取自己的表 10.0 微秒，取 rank 1 的表 101.9 微秒（10.2 倍）
CCO 窗口：取自己的表 11.5 微秒，取 rank 1 的表 10.8 微秒（0.9 倍）
MORI_SHMEM_HEAP_TYPE=normal CCO_UNCACHED_WINDOW=0
对称堆：取自己的表 10.4 微秒，取 rank 1 的表 11.4 微秒（1.1 倍）
CCO 窗口：取自己的表 10.4 微秒，取 rank 1 的表 9.6 微秒（0.9 倍）
```

读法：

- **默认设置下（前三行），对称堆是不经缓存的，窗口不是。** 取 rank 1 的表，对称堆里的那一张要 102 微秒，是取自己那一张的 10 倍：每次都真的去读了对端的显存。窗口里的那一张和取自己的一样快（11 微秒）：对端的数据被本 GPU 缓存了。MORI 给窗口要的也是不经缓存，没有拿到。
- **窗口改成要 pinned（后三行），行为不变。** 这正是 known-issues 给的判别特征。同一遍里堆改成了普通显存，它就变得和窗口一样：四个数都在 10 微秒上下。
- 探针的另一个版本（没有附）还读了 `hipPointerGetAttributes` 报的分配标志：默认的对称堆是 0x3（`hipDeviceMallocUncached`），另外三种都是 0x0。同样的对比换成原子加（`index_add_`）、64 MiB 的顺序求和与填充，四种内存分不出差别；各 rank 读写自己那一份时，普通的 torch 张量、堆、窗口三者相差也只有几个百分点。

所以 17.3 到 17.5 里的“对称堆”是不经缓存的显存，“CCO 窗口”是普通显存。要把“窗口”和“显存的种类”分开，就得四种都比。

**bench：四种内存。** 命令和 17.4 相同（a8w4，冷权重，单位是微秒），四种内存一遍隔一遍地交替着跑。每格是各遍的平均，括号里是相对第一列。容量 8192，各三遍：

| 每 rank 行数 | 方式 | 对称堆 | 对称堆，普通显存 | CCO 窗口 | CCO 窗口，要 pinned |
|---|---|---|---|---|---|
| 2048 | `atomic` | 1703 | 1710（+0.4%） | 1706（+0.1%） | 1708（+0.3%） |
| 2048 | `store` | 1739 | 1735（−0.2%） | 1734（−0.3%） | 1743（+0.2%） |
| 2048 | `sdma` | 1766 | 1763（−0.2%） | 1759（−0.4%） | 1765（−0.1%） |
| 2048 | `atomic` 再测一次 | 1712 | 1711（−0.1%） | 1707（−0.3%） | 1705（−0.4%） |
| 4096 | `atomic` | 2960 | 2977（+0.6%） | 2983（+0.8%） | 2970（+0.3%） |
| 4096 | `store` | 3010 | 3018（+0.2%） | 3023（+0.4%） | 3025（+0.5%） |
| 4096 | `sdma` | 3022 | 3021（−0.0%） | 3029（+0.3%） | 3021（−0.0%） |
| 4096 | `atomic` 再测一次 | 2978 | 2976（−0.0%） | 2979（+0.0%） | 2978（−0.0%） |
| 8192 | `atomic` | 5179 | 5172（−0.1%） | 5181（+0.0%） | 5214（+0.7%） |
| 8192 | `store` | 5279 | 5269（−0.2%） | 5283（+0.1%） | 5305（+0.5%） |
| 8192 | `sdma` | 5345 | 5339（−0.1%） | 5352（+0.1%） | 5340（−0.1%） |
| 8192 | `atomic` 再测一次 | 5233 | 5271（+0.7%） | 5278（+0.9%） | 5263（+0.6%） |

容量 16384，各三遍（第三轮把四种内存的先后倒过来）：

| 每 rank 行数 | 方式 | 对称堆 | 对称堆，普通显存 | CCO 窗口 | CCO 窗口，要 pinned |
|---|---|---|---|---|---|
| 8192（容量 16384） | `atomic` | 5060 | 5037（−0.5%） | 5054（−0.1%） | 5057（−0.1%） |
| 8192（容量 16384） | `store` | 5156 | 5164（+0.2%） | 5176（+0.4%） | 5179（+0.5%） |
| 8192（容量 16384） | `sdma` | 5160 | 5191（+0.6%） | 5195（+0.7%） | 5175（+0.3%） |
| 8192（容量 16384） | `atomic` 再测一次 | 5130 | 5113（−0.3%） | 5105（−0.5%） | 5138（+0.2%） |
| 16384（容量 16384） | `atomic` | 9920 | 9912（−0.1%） | 9928（+0.1%） | 9916（−0.0%） |
| 16384（容量 16384） | `store` | 9991 | 9984（−0.1%） | 9981（−0.1%） | 9985（−0.1%） |
| 16384（容量 16384） | `sdma` | 9822 | 9827（+0.1%） | 9838（+0.2%） | 9829（+0.1%） |
| 16384（容量 16384） | `atomic` 再测一次 | 9920 | 9936（+0.2%） | 9927（+0.1%） | 9943（+0.2%） |

两张表一共 60 个差值（20 行，后三列各对第一列），在 −0.5% 到 +0.9% 之间，平均 +0.1%。同一种内存自己的几遍之间，一行里最多相差 2.3%（容量 8192）和 1.5%（容量 16384），比四种内存之间的差别大。经缓存的三种（后三列）和不经缓存的一种（第一列）之间没有系统的差别；窗口从要不经缓存改成要 pinned 也没有差别，它们本来就是同一种显存。

有一行要单独说：容量 16384、每 rank 8192 行的 `sdma`。各遍的数：对称堆 5151、5134、5195；普通显存的堆 5186、5198、5188；窗口 5187、5215、5184；要 pinned 的窗口 5189、5201、5135。前两轮按表头的先后跑，第三轮倒过来。每一轮里最先跑的那一种都低 1% 左右：前两轮是对称堆的 5151 和 5134，第三轮是要 pinned 的窗口的 5135；其余九个数都在 5184 到 5215 之间。这 1% 跟着一轮里的先后走，不跟着内存走。只有前两轮的时候，它看上去像是对称堆快 1%。每一轮最先跑的那一遍为什么在这一行上快，没有查。

小调用（bench 脚本不带参数，各两遍）。每格是“对称堆 / 对称堆，普通显存 / CCO 窗口 / CCO 窗口，要 pinned”，三列是 17.4 那张表里的三种配置：decode 步分别走 small_M、主路径、large_M。

| 调用 | `sglang` | `main` | `large` |
|---|---|---|---|
| decode，每 rank 4 个 token | 160 / 160 / 160 / 160 | 192 / 191 / 191 / 191 | 393 / 393 / 393 / 393 |
| decode，每 rank 16 个 token | 273 / 273 / 272 / 272 | 322 / 322 / 323 / 322 | 656 / 657 / 656 / 656 |
| decode，每 rank 24 个 token | 288 / 288 / 288 / 289 | 345 / 345 / 344 / 345 | 684 / 684 / 687 / 683 |
| extend，每 rank 512 行 | 902 / 903 / 903 / 901 | 673 / 672 / 673 / 673 | 900 / 902 / 899 / 900 |
| extend，每 rank 2048 行 | 1532 / 1536 / 1533 / 1537 | 1683 / 1678 / 1678 / 1682 | 1549 / 1546 / 1547 / 1548 |

六种配置都跑了，表里列其中三种。全部 90 个差值（5 种调用，6 种配置，后三种内存各对对称堆）在 −0.6% 到 +0.5% 之间，绝对值不超过 10 微秒；decode 的 54 个差值不超过 3 微秒。MORI 在它自己的合并 kernel 上量到的 10 到 15 微秒，在这里的四种内存之间没有出现。

**为什么这些 kernel 不受影响。** 上游的 kernel 没有假设对称缓冲区是不经缓存的显存，跨 GPU 的访问都自己写明了缓存策略（**源码事实**，`hw.py`、`large_m/util.py`、`large_m/comm.py`、`large_m/mega.py`）：

- **等别的 GPU 写进来的标志和到达计数**：用带 scope 的原子读（acquire）轮询，读到之后再作废 L1（`buffer_inv sc0`）。`spin_wait_ge` 的注释写明，它就是按“这一行可能在本 GPU 的缓存里”设计的。
- **写对端的显存**：system scope 加 nontemporal（`P2P_AUX`），直接写穿，不留在本 GPU 的缓存里。
- **读别的 GPU 写进自己显存的数据**（`landing_reduce` 读落地缓冲区）：system scope 的读，绕过缓存。

显存本身经不经缓存，这些访问走的是同一条路。MORI 量到变慢的是它自己的合并 kernel（known-issues 的说法是轮询标志时撞上缓存里的脏行），这里没有跑它。

**测试脚本自带的计时：EP4 复测。** 17.4 末尾那一对运行用的测试（EP4，a8w4，`--combine store sdma`），在四种内存上交替着重跑：前三种各三遍，第四种两遍，一共十一遍，都用打了补丁的同一份代码。每格列各遍的数，单位是微秒；最后一列是 2026-12-02 的那一对（对称堆 → CCO 窗口）。每 rank 2048 行的用例：

| 路由 | 路径 | 对称堆 | 对称堆，普通显存 | CCO 窗口 | CCO 窗口，要 pinned | 2026-12-02 的那一对 |
|---|---|---|---|---|---|---|
| 均匀路由 | 主路径 | 1918、1905、1898 | 1896、1902、1918 | 1895、1903、1907 | 1903、1891 | 1918 → 1938 |
| 均匀路由 | large_M，`atomic` | 2252、2203、2277 | 2169、2248、2382 | 2173、2200、2248 | 2277、2128 | 2212 → 2476 |
| 均匀路由 | large_M，`store` | 2139、2211、2161 | 2252、2129、2198 | 2156、2141、2172 | 2178、2216 | 2159 → 2392 |
| 均匀路由 | large_M，`sdma` | 2172、2256、2205 | 2302、2274、2200 | 2191、2196、2175 | 2144、2191 | 2157 → 2440 |
| 全部压到 rank 0 | 主路径 | 5697、5719、5730 | 5663、5684、5684 | 5687、5674、5703 | 5710、5676 | 5693 → 5793 |
| 全部压到 rank 0 | large_M，`atomic` | 5004、4952、4993 | 4988、5009、5010 | 4971、4981、4977 | 5044、4978 | 5050 → 5103 |
| 全部压到 rank 0 | large_M，`store` | 4781、4768、4851 | 4758、4772、4763 | 4781、4761、4747 | 4769、4760 | 4779 → 4922 |
| 全部压到 rank 0 | large_M，`sdma` | 4903、4935、4889 | 4921、4935、4899 | 4914、4897、4908 | 4911、4912 | 4917 → 5122 |

那一对里的差别没有复现。均匀路由的三种方式，CCO 窗口三遍的平均比对称堆低 1.6%、0.7%、1.1%，普通显存的堆高 1.0%、1.0%、2.2%。同一种内存自己的几遍之间就差到 10%（普通显存的堆，`atomic`：2169 到 2382）。今天窗口的五遍（两种要法）在这三行里都在 2128 到 2277 之间，堆的六遍在 2129 到 2382 之间。12-02 那一遍窗口的三个数（2476、2392、2440）比今天十一遍里的任何一个都高，是那一遍自己的出入；那一遍没有逐次调用的记录，原因查不了了。

同一份测试里各 rank 行数不等的用例（四个 rank 是 300、999、0、700 行）：

| 调用方式 | 路径 | 对称堆 | 对称堆，普通显存 | CCO 窗口 | CCO 窗口，要 pinned | 2026-12-02 的那一对 |
|---|---|---|---|---|---|---|
| 逐个调用 | 主路径 | 940、968、950 | 940、954、969 | 960、963、956 | 948、963 | 949 → 956 |
| 逐个调用 | large_M，`atomic` | 1607、1599、1606 | 1583、1758、1604 | 1726、1605、1593 | 1605、1598 | 1605 → 1608 |
| 逐个调用 | large_M，`store` | 1614、1612、1617 | 1622、1619、1647 | 1617、1621、1654 | 1627、1648 | 1625 → 1632 |
| 逐个调用 | large_M，`sdma` | 1670、1673、1674 | 1670、1687、1684 | 1816、1808、1814 | 1830、1832 | 1684 → 1816 |
| CUDA graph 回放 | 主路径 | 919、928、921 | 905、930、918 | 908、914、919 | 914、914 | 913 → 922 |
| CUDA graph 回放 | large_M，`atomic` | 1477、1469、1480 | 1467、1475、1473 | 1475、1479、1473 | 1477、1485 | 1485 → 1477 |
| CUDA graph 回放 | large_M，`store` | 1483、1485、1484 | 1494、1481、1484 | 1483、1484、1490 | 1474、1485 | 1482 → 1481 |
| CUDA graph 回放 | large_M，`sdma` | 1588、1597、1601 | 1600、1610、1580 | 1585、1594、1576 | 1584、1601 | 1595 → 1597 |

8 行里有 7 行，四种内存之间没有成系统的差别。**只有一行每一遍都不同**：逐个调用（eager）的 `sdma`，窗口的六遍（含 12-02 那一遍）是 1808 到 1832，堆的七遍是 1670 到 1687，慢 8% 左右。它不跟着显存的种类走：普通显存的堆不慢，要 pinned 的窗口照样慢。同一个用例用 CUDA graph 回放时四种内存一样（`sdma` 一行是 1576 到 1610）。只测一种合并方式（`--combine sdma`）时，同样的路径、同样在窗口里，这一格是 1688。

**原因是 Python 的垃圾回收，不是 kernel，也不是显存。** 给测试脚本包一层，脚本本身不改：把 `torch.cuda.Event` 的 `record` 和 `elapsed_time` 换成先记时间再调原函数的版本，每一次计时调用就留下三样东西：测到的时间，主机线程发射这次调用用了多久（墙上时间和线程的 CPU 时间），线程累计的缺页和切换次数；再用 `gc.callbacks` 记下每一次垃圾回收的起止和代数。数据都写进事先分配好的数组，测试跑完才打印。这一格的 20 次调用（rank 0 测到的，微秒）在三遍里是：

```text
CCO 窗口：平均 1813，中位数 1672
    1936 1757 1701 1673 1662 1662 1647 1637 1670 1677 4041 1843 1709 1670 1691 1644 1652 1687 1636 1667
对称堆：平均 1679，中位数 1665
    1807 1680 1666 1695 1636 1652 1665 1660 1646 1648 1647 1641 1674 1648 1786 1665 1779 1679 1640 1674
CCO 窗口，关掉垃圾回收：平均 1697，中位数 1670
    1798 2053 1693 1688 1686 1651 1695 1661 1655 1678 1658 1671 1681 1665 1661 1662 1704 1669 1668 1649
```

CCO 窗口上 20 次里只有第 11 次不一样：4041 微秒，多出 2.4 毫秒（带逐次记录的另一遍也是第 11 次，4042 微秒）。去掉它，这一格和对称堆相同（中位数 1672 对 1665）。这一次调用在四个 rank 上的情况（微秒）：

| rank | 测到的时间 | 主机线程发射这次调用用的时间（括号里是这一格 20 次的中位数） | 其中线程的 CPU 时间 | 发射完之后等 GPU | 这次调用期间的垃圾回收 |
|---|---|---|---|---|---|
| 0 | 4041 | 233（236） | 233 | 3806 | 没有 |
| 1 | 4038 | 245（245） | 245 | 3793 | 没有 |
| 2 | 4038 | 157（158） | 157 | 3881 | 没有 |
| 3 | 4040 | 2605（255） | 2607 | 1386 | 第 1 代，2283 微秒 |

读法：

- **停的是 rank 3 的主机线程。** 它发射这次调用用了 2605 微秒，平时是 255 微秒；多出来的全是 CPU 时间，期间没有缺页，也没有线程切换，而这次调用里正好有一次第 1 代回收，长 2283 微秒。
- **四个 rank 测到的都是 4040 微秒左右，是因为它们互相等。** eager 方式下，一次调用的 kernel 由主机线程一个一个发射。rank 3 的 kernel 晚到 2.3 毫秒，另外三个 rank 的 kernel 在 GPU 上等它：这三个 rank 的主机线程发射得和平时一样快，多出来的时间都在等 GPU 那一列。
- **2.4 毫秒摊到 20 次里是每次 118 微秒**，这一格比对称堆多出来的 130 多微秒主要就是它。
- **为什么偏偏是这一格，而且每一遍都是。** CPython 按容器对象的分配次数触发回收，同一份程序每一遍触发的位置几乎相同。一遍测试里，每个 rank 有 170 多次第 0 代回收（每次不超过 420 微秒）和 16 到 17 次第 1 代回收，没有第 2 代回收；第 1 代里有 2 到 3 次长 2000 到 2700 微秒，其余不超过 1400 微秒。对称堆上，这几次长的回收全都落在计时之外（两格之间的准备阶段）：rank 3 的第 14 次第 1 代回收落在这一格的 20 次调用结束之后、下一格开始计时之前。CCO 窗口上，同一次回收提前到了这一格的第 11 次调用里；另外三个 rank 的那一次，位置和对称堆上相同，都在计时之外。两种内存走的 Python 代码只在建缓冲区的地方不同，分配次数差了一点，rank 3 的这次回收又正好在这一格的边上，就挪进去了（**推断**：差了多少个对象没有去数）。
- **验证。** 在每个 rank 的进程开头关掉回收（一个只有 `import gc` 和 `gc.disable()` 两行的 `sitecustomize.py`，用 `PYTHONPATH` 带进去），其余不变：CCO 窗口上这一格是 1697（上面那段数据的第三组），全程 1180 次计时调用里没有一次比所在格子的中位数高出 1 毫秒。不带逐次记录、只关回收的原样测试，这一格是 1708。

表里 `atomic` 那一行还有两个孤立的高值（普通显存的堆 1758，CCO 窗口 1726），各只出现在一遍里，两种内存都有。带逐次记录的几遍里见到一次这样的情况（CCO 窗口那一遍的 `store`，1803）：四个 rank 的主机线程从同一次调用起一齐变慢，发射一次调用从 230 微秒左右变成 800 微秒左右，之后逐次回落，十来次调用后还略高；期间没有垃圾回收、缺页或线程切换。它出现的位置不固定，原因没有查。

这种计时怎么读，由此也清楚了：它是 20 次连续调用的平均值，任何一个 rank 的主机线程停一下都算进去，而且所有 rank 的数一起变。回收落在哪一格由 Python 对象的分配次数决定，换一种内存、换一组开关都可能把它挪进或挪出某一格。所以比较两种内存靠的是 bench（冷权重，多遍，交替着跑），这种计时只用来看量级。测试脚本没有改；要让它不受回收影响，可以在计时的 20 次调用前后关掉回收，或者报中位数。

**正确性。** 新加的两种内存（普通显存的堆、要 pinned 的窗口）各跑了一遍 EP8 的测试（`--combine store sdma`），都是 147 项检查通过。上面 EP4 的十一遍也都是 147 项通过。SDMA 的 put 次数和 17.3 的表逐项相同，和内存无关。

**小结。** 17.6 的结论不变，并且多了两层依据。第一，这台机器上窗口和堆本来就是两种显存（MORI 的已知问题在这里成立），MegaMoE 的 kernel 对此不敏感：四种内存，速度分不出差别。第二，自带计时里窗口慢过的地方都有了下落：12-02 的 EP4 那三格没有复现；每一遍都慢 8% 的那一格是 Python 的垃圾回收落进了计时，关掉回收就和对称堆一样。ROCm 7.14 以上窗口能拿到不经缓存的显存，那时它和现在的对称堆是同一种；按四种内存的结果，换过去速度也不会不同。最后这一句是推断，这台机器上试不了。
