# MegaMoEGfx942 large_M：合并回传改用 SDMA（实验）

设计文档。对应分支 `gfx942_megamoe_cco`：在 aiter main 上先 cherry-pick 了 PR #8530 的 30 个提交，再加上本文描述的改动。

**状态（2026-12-01）**：功能在一台 8 × MI355X（gfx950）的机器上验证过，方法是把架构探测伪装成 gfx942；全部新 kernel 按 gfx942 目标编译通过。**没有在任何 gfx942 机器上运行过，没有任何 gfx942 上的性能数据。** 默认行为不变，新路径要显式打开。第 14 节逐条列出验证了什么、没验证什么。

## 1. 做了什么，没做什么

large_M（大批量路径）现在的合并是：gemm2 的收尾把每条路由的结果用 BF16 原子加直接加进源 rank 的输出。这份改动给它加了两种可选的合并方式，统称“落地合并”：

- `store`：gemm2 把每条路由的结果行**写**（不是加）到源 rank 的一块“落地缓冲区”里，所有行到齐后，源 rank 把每个 token 的几行加起来。传输仍然是 kernel 自己对对端显存做写。它是对照组：只把“加”换成“写再求和”，不换搬运方式。
- `sdma`：gemm2 把结果行写进**本机**的发送缓冲区，按“回到哪个 rank”排好；每算完一批，由 SDMA 拷贝引擎搬到源 rank 的落地缓冲区；到齐后同样由源 rank 求和。

没做的：

- **FP8 回传**：按要求不做，回传的仍是 BF16。
- **把缓冲区搬进 CCO 窗口**：没做，理由见 2.3。本文说的“用 CCO”只指向 MORI 的 CCO communicator 借 SDMA 队列和信号槽。
- **分发（dispatch）那一半**：不动，仍是生产者 workgroup 直接写对端。
- **主路径和 small_M**：不动。

名词：一条**路由**是（token，槽位）到一个专家的一次计算；**源 rank** 是这个 token 所在的 rank；**目的 rank** 是专家所在的 rank。合并就是把目的 rank 算出的结果行送回源 rank 并按 token 求和。

## 2. 为什么是这个方案

### 2.1 SDMA 换掉的是什么

现在的做法里，Down（gemm2）任务的收尾对每一行发 BF16 原子加，目标是源 rank 的 `out`。发起这些原子加的 wave 要不要等链路、等多久，PR 没有给数据。gfx950 上有人量过类似结构：aiter #7196 的说明里说，MegaMoEV2 第二阶段里“写对端”约占四分之一，而且因为是从 gemm2 收尾里发出的，没法和计算叠起来。

SDMA 的思路是让计算单元只写本机显存，跨 GPU 的搬运交给拷贝引擎，计算单元接着算下一块。

### 2.2 代价和收益的账

同样的字节、同样的链路，SDMA 不会让链路变快。它改变的是谁在等。按 DeepSeek-V4-Flash 的层（H = 4096，top-6，EP8）、每 rank 8192 个 token、均匀路由来算：

| 项目 | 原子加（现在） | `sdma` |
|---|---|---|
| 每个 rank 要送回的结果行 | 49152 行 × 8 KiB = 384 MiB，其中 336 MiB 去别的 rank | 相同 |
| 每条链路每个方向 | 48 MiB | 相同 |
| 计算单元写的内存 | 对端显存，原子加（读改写） | 大部分写本机发送缓冲区，其余直接写落地缓冲区 |
| 额外的内存流量 | 无 | 拷贝引擎读一遍发送缓冲区；源 rank 求和时读 384 MiB、写 64 MiB |
| kernel 发起次数 | – | 净增一次：多了规划和求和；收尾等待替换了原来的 `ep_finish`；调用开头给 `out` 清零的那一次省掉了 |

所以 `sdma` 要赚回来的是：求和这一遍，多出来的一次 kernel 启动，以及最后一批行的搬运时间。

**解读（我的估计，没有实测）**：求和读 384 MiB、写 64 MiB，按每张卡 1 到 2 TB/s 算是 0.2 到 0.4 毫秒。PR #8530 的说明里报告的 large_M 在这个规模是 3.2 毫秒（MI300X，热权重）。也就是说，`sdma` 至少要从“计算单元不等链路”里省出 6% 到 12% 才打平。能不能省出来，只有在 gfx942 上测了才知道。`store` 这个对照组就是为了把“求和的代价”和“SDMA 的收益”分开看。

### 2.3 为什么数据不放进 CCO 窗口

MORI 的 known-issues 文档记着：内核没开 `CONFIG_DMABUF_MOVE_NOTIFY` 时，VMM 方式授权的缓冲区（CCO 窗口就是）会被钉进主机内存，对端流量掉到 PCIe 的速度。对称堆（hipIpc）不受影响。目标机器是不是这种内核还不知道。

所以这里只向 CCO communicator 要两样东西：SDMA 队列，和信号槽。数据全部留在原处：

- 落地缓冲区在 MORI 对称堆里（和 `recv_a`、`out` 一样用 `mori_shmem_create_tensor` 分配）；
- 发送缓冲区是普通显存，只有本机读写。

aiter 给 TP 版 MegaMoE 写的 `SdmaComm` 是同样的组合（它的数据放在自己的 hipIpc arena 里）。这里没有复用 `SdmaComm` 的 arena，因为对称堆在目标机器上已经是跑通的路径。

**源码事实**：MORI 的 SDMA 信号槽本身是用 `hipMalloc` 加 hipIpc 共享的，不是 VMM 窗口。按这里的参数建 communicator 时，MORI 只预留一段地址空间，不建窗口（它只在需要 GDA 信号、计数器或 barrier 时才建）。

MORI 里有三种“让别的 GPU 能直接读写的显存”，名字容易混，这里用到的是第一种：

| | `mori.shmem` 对称堆 | CCO 窗口 | torch 对称内存的 MORI 后端 |
|---|---|---|---|
| 怎么用 | `mori_shmem_create_tensor` | `Communicator.alloc_mem` 加 `register_window` | `symm_mem.set_backend("MORI")` 后 `symm_mem.empty`、`rendezvous` |
| 显存怎么分配 | 初始化时每个 rank 申请一整块堆（默认模式），缓冲区从里面切 | HIP VMM | HIP VMM，由 torch 持有 |
| 对端怎么映射 | hipIpc 句柄 | 映射进 CCO 的统一地址空间 | `rendezvous` 时注册成 CCO 窗口，所以底下就是第二种 |
| 对端地址怎么来 | `shmem_ptr_p2p` | 窗口基址加 rank 号乘固定步长 | `buffer_ptrs`，就是 CCO 算出的地址 |
| 受 2.3 开头那个内核问题影响 | 否 | 是 | 是 |
| 谁在用 | 上游的 gfx942 MegaMoE，这个分支 | MORI 的 SDMA 示例（教程例 7、10 到 12），aiter 的跨节点 MegaMoE | 教程例 9；需要 torch 2.9 以上 |

教程例 8 是另一种组合：用 torch 默认选用的对称内存后端分配，再用 `register_external_window` 注册成 CCO 窗口。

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

表里的数字是单条链路的（一个 rank 到一个对端），是在 56 条链路同时满载时量的；一个 rank 的总发送量是它的 7 倍。“对称堆到对称堆”只是对照，上游和这个分支都不是这样搬的。要放进对称堆的只有别的 GPU 要写进来的缓冲区；搬运的源头只有本机读，用普通显存就行。上游的分发本来就是“普通显存到对称堆”：量化后的输入是普通的 torch 张量，由计算单元写进对端对称堆里的 `recv_a`。这个分支的发送缓冲区同理。把它也放进对称堆没有好处，还要占那块固定大小的堆（默认 4 GiB；容量 16384 时 large_M 原有的缓冲区加上落地缓冲区已经是 4.0 GiB）。

四种组合在每个尺寸上最多相差 1.5%，重复一遍的结果和上表相差不超过 0.2。torch 对称内存的 MORI 后端没有测：测试环境里没有编出它的扩展。按 MORI 自己的说明，它底下就是 CCO 窗口。

所以“数据放在哪种内存里”对 SDMA 的速度没有影响。换成 CCO 窗口只会多出 2.3 说的风险，这是没有做“整个 MegaMoE 搬进 CCO”这个对比的原因。如果以后因为别的理由要换（比如跨节点，或者和 torch 对称内存互通），改动只在主机端：这个包里接触 `mori.shmem` 的只有 `host.py` 的 `symmetric()`、`peer_table()` 两个函数和三处 `shmem_barrier_all()`，kernel 拿到的都是地址，不用动。

CCO 的 SDMA 接口里还有几样这个分支没用的东西，它们也改变不了量级：

- **引擎侧等待**（`post_wait_mem_put_ptr`，教程例 12）：把“等一个标志再搬”交给拷贝引擎。MORI 在 gfx950 上量到的差别是每次固定 1.5 到 3 微秒，它自己的结论是“真正的好处是没有计算单元在等”。这条路径里本来就没有计算单元在等，发 put 的是刚算完那个单元的 workgroup。能省的只有它发货的那几微秒，代价是标志要放进 CCO 窗口，put 的地址和长度也要提前在规划时算好。
- **攒一批再敲门铃**（Aggregate 加 commit）：同一个队列连发多个 put 时才有用。这里每个单元对每个对端只发一个。
- **一个命令两个目的地**（`put_broadcast`）：MORI 量到目的地在对端时反而更慢。

在 MI300X 上想亲自确认这一节，直接跑上面那个脚本。它顺带能查 2.3 说的内核问题：按 known-issues 讲的机理，有问题的机器上目的地在 CCO 窗口里的两列应当掉到 PCIe 的水平，对称堆那两列不受影响。这一点我没有见过实际的样子：做测量的这台机器是 6.8 内核，两种内存的数字一样，应当没有这个问题（容器里看不到内核的配置文件）。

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
| `op_tests/multigpu_tests/test_mega_moe_gfx942.py` | `--combine store sdma`：新方式作为额外路径参加现有全部用例，并新增逐位对比 |
| `op_tests/multigpu_tests/bench_mega_moe_gfx942.py` | 新配置 `sglang+store`、`sglang+sdma`，`--mtpr` |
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
| `AITER_MEGA_GFX942_SDMA_SHIP_BLOCKS` | 2 | 每个发货单元的块数（2 的幂，至少 2）。均匀路由、EP8、H = 4096 时每块约 256 KiB 每对端，2 就是每次 put 约 0.5 MiB |
| `AITER_MEGA_GFX942_SDMA_TAIL_BLOCKS` | 4 | 每个队列最后几个块直接写对端（碰到它们的单元整个直接写）。0 是全部走 SDMA |
| `AITER_MEGA_GFX942_SDMA_SEND_SLACK` | 2 | 发送缓冲区行数，以 Tcap × topk 为单位 |
| `AITER_MEGA_GFX942_SDMA_QUEUES` | 2 | 每个对端的 SDMA 队列数（1、2、4、8）。2 是 MORI 自己的默认值；mega kernel 的 8 个任务队列共用它们，任务队列 q 发在第 q mod 队列数 个上 |

这几个环境变量是为了做实验方便。PR #8530 里原有的两个 MegaMoE 环境变量开关已经随主干一起去掉了，如果这条路径要进主干，应当改成显式参数。

## 12. 内存开销

在原有缓冲区之上（EP8，H = 4096，top-6）：

| max_tok_per_rank | 落地缓冲区（对称堆） | 发送缓冲区（默认 2 倍） | 发送缓冲区（最坏情况，7 倍） |
|---|---|---|---|
| 2048 | 0.09 GiB | 0.19 GiB | 0.66 GiB |
| 4096 | 0.19 GiB | 0.38 GiB | 1.31 GiB |
| 8192 | 0.38 GiB | 0.75 GiB | 2.63 GiB |
| 16384 | 0.75 GiB | 1.50 GiB | 5.25 GiB |

top-8 是上表的 4/3，DeepSeek-V4.1-Flash（H = 5120）是 5/4。落地缓冲区占对称堆，**`MORI_SHMEM_HEAP_SIZE` 要相应加大**。`store` 只要落地缓冲区。

## 13. 在 MI300X / MI325X 上怎么测

前提：

- MORI 带 SDMA（`BUILD_CCO_SDMA=ON`）。可以先跑 `python3 op_tests/multigpu_tests/test_mori_smoke.py`，其中 `cco_sdma` 一项按这里的方式建 communicator。它只说明 communicator 建得起来，不检查队列数，也不发任何搬运。
- 队列实际建了几个由 `SdmaQueues` 检查：MORI 建少了（没有 SDMA 时是 0）会在所有 rank 上报 RuntimeError。但如果 MORI 在创建硬件队列时失败，它会直接退出进程，没有 Python 异常。默认的 2 个是 MORI 自己的默认值；如果还是这样退出，把 `AITER_MEGA_GFX942_SDMA_QUEUES` 设成 1 再试。
- EP 的各个 rank 就是 torch.distributed 的 world（sglang 和测试脚本都是这样）。
- `MORI_SHMEM_HEAP_SIZE` 够大（见上表；测试脚本默认设 16G）。

可以先花一分钟看这台机器上 SDMA 本身的带宽，以及 CCO 窗口有没有 2.3 说的内核问题（不需要 gfx942 的 kernel，任何 8 卡机器都能跑）：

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

`sglang` 是现在的原子加，`sglang#2` 是它的重复，用来看测量噪声。有录制的 trace 时加 `--trace`，能带上真实的路由倾斜。

建议扫的参数（都加 `AITER_MEGA_GFX942_SDMA_` 前缀）：`SHIP_BLOCKS` 取 2、4、8；`TAIL_BLOCKS` 取 0、2、4、8；`QUEUES` 取 1、2、4、8；容量 16384 也跑一次。

怎么读结果：

- `store` 比 `atomic` 慢多少，就是“先收后加”的净代价。
- `sdma` 比 `store` 快多少，就是拷贝引擎带来的收益。`sdma` 要比 `atomic` 快，后者必须大于前者。
- `TAIL_BLOCKS=0` 明显变慢是正常的，那是 kernel 结束后等最后一批搬运的时间。

第三步，sglang 里试。所有 rank 的进程设 `AITER_MEGA_GFX942_COMBINE=sdma` 即可。**同时要设 `SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR`**，否则 decode 也走 large_M，每步只有几个 token 也要付规划和求和的固定开销。即使设了，混合步里 token 很少的调用仍然走 large_M，这时由于块少，行基本都走直接写，但规划和求和两个 kernel 的开销还在。

## 14. 验证了什么，没验证什么

**在 8 × MI355X 上验证过（架构探测伪装成 gfx942）。** 这台机器上 FP8 的 MFMA 按 OCP 格式读操作数，和 gfx942 的 FNUZ 不同，所以输出和 fp32 参考值对不上，只能做方式之间的对比。验证的内容：

- `sdma` 和 `store` 的输出在所有用例里逐位相同。
- 每行只有一个非零权重时，`atomic`、`store`、`sdma` 逐位相同。
- 普通权重下，新方式和 `atomic` 只差舍入（最大偏差是行均方根的 7%，`atomic` 自己两次运行之间能差到 19%）；新方式两次运行逐位相同；没有路由的行输出全零。
- 覆盖的情形：三个模型的层（DeepSeek-V4-Flash、DeepSeek-V4.1-Flash、MiMo-V2.6-Flash 的 top-8）；EP8 和 EP4；a8w4 和 a8w8；各 rank 行数不等、有空 rank、有 padding 行；全部路由压到 rank 0（触发发送缓冲区回退）；容量 1000 到 16384（后者是宽地址 kernel）；`SHIP_BLOCKS` 2 到 16、`TAIL_BLOCKS` 0 到 8、`QUEUES` 1 到 8、`SEND_SLACK` 0.25 和 7；两个实例共用 SDMA 队列；连续多次调用。每种参数组合都在“全部走 SDMA”和默认尾部设置下各跑过。
- PR 自带的测试脚本加 `--combine store sdma` 完整跑通，包括 CUDA graph 捕获和回放。这一项是用一个不在分支里的本机脚本跑的，它把和 fp32 参考值比较的容差关掉了，原因同上。bench 脚本的新配置也跑通了。

**SDMA 的速度和内存来源无关**，同一台 MI355X 上量的，见 2.4 节。

**按 gfx942 目标编译通过（只编译不运行）。** 用 FlyDSL 的 `COMPILE_ONLY` 加 `FLYDSL_GPU_ARCH=gfx942`，MORI 的设备 bitcode 也按 gfx942 生成。三个模型的层、两种权重格式、宽窄地址、EP8 和 EP4，mega kernel 一共编了 45 个变体。对比汇编：

- `combine="atomic"` 时和 PR 原版逐条指令相同（DeepSeek-V4-Flash，a8w4，容量 8192：8639 条）。
- `store` 版把 64 处 `global_atomic_pk_add_bf16` 一对一换成 `global_store_dword … sc0 sc1 nt`，多出约 100 条指令（发送端查落点）。
- `sdma` 版再多约 1300 条（发货逻辑和内联进来的 MORI put）。
- 全部 45 个变体里，MFMA 数量都没变；寄存器溢出的读写没有一处落在乘加循环里；没有任何 barrier 落在按 lane 分叉的分支里。

**另请一个独立的复核过了一遍代码和这份文档。** 它没有发现会算错或卡死的问题，并用一个 CPU 模型验证了 4.1 的连续性和分段、发货单元、尾部的逻辑（3456 种情形）。它指出的测试盲区、报错路径和文档错误已经改掉。

**没有验证的：**

- gfx942 硬件上的一切：正确性、SDMA 队列能否建起来、拷贝引擎写对称堆、信号行为、性能。
- 写发送缓冲区用的缓存位（`sc0 sc1 nt`）在 gfx942 上是否足以让拷贝引擎读到最新数据。gfx950 上是对的；gfx942 上这个包写对端用的是同样的位，但“本机写、拷贝引擎读”这个组合没有先例。如果第 13 节第一步的逐位对比失败，先怀疑这里。
- MI308X（4 个 XCD）：这台机器伪装不了，一次也没跑过。
- sglang 端到端。
- ROCm 7.2.x：按源码，这种建法不建窗口，MORI 已知的两个 CCO 问题都在窗口路径上，应当碰不到。没有在 7.2.x 上实测。

## 15. 已知限制和风险

- **可能更慢。** 见 2.2 的账，gfx942 上没有数据。
- **只有实例级的开关。** 一个实例的所有 large_M 调用用同一种方式（或由调用方显式切换）。没有“按这次调用的规模自动选”，因为选择必须所有 rank 一致，而各 rank 的行数不同。`TAIL_BLOCKS` 让小调用自动不用 SDMA，但规划和求和的开销还在。
- **多占内存**，见第 12 节。
- **SDMA 队列建好后不释放。** MORI 的硬件队列要到进程退出才回收。`SdmaQueues.close()` 只释放 communicator 和信号槽，而且没有接到 `MegaMoEGfx942` 上。
- **队列建不起来时可能直接退出进程**，见第 13 节的前提。
- **依赖 torch.distributed 的 world 等于 EP 的 rank 集合**，用来广播 communicator 的 id。不满足时构造会报错。
- **收尾的行是一个 dword 一个 dword 写的**，沿用了原子加的排布（每条指令两行 × 128 字节）。写本机内存其实可以用更宽的指令，没有做。

### 这台 MI355X 上顺带看到的数字

这些数字来自做功能验证的那台机器：8 × MI355X，是 gfx950 不是 gfx942，架构探测是伪装的，链路和拷贝引擎都和 MI300X 不同。**它们不能当作 gfx942 的预期**，放在这里只为说明两件事：这份实现没有明显的性能缺陷；几个参数的方向性结论是怎么来的。

用 bench 脚本量的（DeepSeek-V4-Flash，a8w4，容量 8192，每次调用单独计时，取最慢的 rank、三轮的中位数；权重只轮换 2 份，默认是 8 份）：

| 每 rank token | `atomic` | `store` | `sdma`（默认参数） | `atomic` 再测一次 |
|---|---|---|---|---|
| 2048 | 907 微秒 | 912（+0.6%） | 891（−1.8%） | 910 |
| 4096 | 1438 | 1446（+0.6%） | 1405（−2.3%） | 1439 |
| 8192 | 2622 | 2623（+0.0%） | 2460（−6.2%） | 2623 |

另外两种计时方式（测试脚本自带的计时，和连续调用 20 次取平均）在 8192 这一档给出的是 −6.4% 和 −7%，2048 这一档是 0 到 −1.5%。

参数的影响（同一台机器，8192 和 2048 两档，`sdma` 相对 `atomic`）：

- 不留尾部（`TAIL_BLOCKS=0`，4 块的单元）：2048 时慢 14%，8192 时只快 2%。这就是 kernel 结束后等最后一批搬运的代价，也是把尾部做成默认的原因。
- 发货单元 2 块最好，4 块接近，8 块和 16 块基本没有收益：单元越大，能赶在 kernel 结束前搬完的越少。
- 尾部 4 块和 6 块差不多，2 块明显差（2048 时慢 6%）。
- 每对端的 SDMA 队列数取 1、2、4、8，bench 的结果没有差别。8 个队列配 2 块的单元时，测试脚本自带的计时出现过慢 4% 到 12% 且不稳定的情况，2 个队列没有。默认取 2 既因为这一点，也因为它在 MI300X 上更不容易把引擎的队列名额用完（第 6 节）。

这些结论里只有“尾部要留”是结构性的，换一种硬件应当仍然成立。其余的都要在 gfx942 上重新扫。

## 16. 后续可以做的

按我估计的价值排：

1. 先测。如果 `store` 相对 `atomic` 的代价就已经很大，SDMA 很难翻盘，后面的都不用做。
2. 求和并进下一步。求和 kernel 单独读一遍落地缓冲区；如果下游本来就要读 `out`（比如残差相加），可以合成一遍。
3. 收尾改用 16 字节的写，减少指令数。
4. 按调用规模自动选方式：所有 rank 在 `ep_prep` 之后都知道完整的计数矩阵，可以在显存里做一个一致的决定，让不该跑的那个 kernel 空转退出。
5. FP8 回传：字节减半，对 `sdma` 和 `store` 都有效。这次按要求没做。

不在这个单子上的：把缓冲区搬进 CCO 窗口，以及改用引擎侧等待。理由在 2.4 节。
