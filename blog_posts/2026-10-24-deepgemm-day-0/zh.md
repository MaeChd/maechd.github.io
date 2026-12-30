---
title: "DeepGEMM Day 0：六个核心概念与 GPU 硬件常数"
slug: "2026-10-24-deepgemm-day-0"
date: "2026-10-24"
created: "2026-10-24 19:41:40"
updated: "2026-10-24 20:13:40"
category: "systems"
lang: "zh"
summary: "系统梳理阅读 DeepGEMM 前必须掌握的 6 组 GPU 核心概念（SM、Warp/Block、Shared Memory/Registers、Tensor Core/WGMMA、TMA、Pipeline/Occupancy）以及基于 H100 的硬件常数速查表。"
---

今天回顾一下 DeepGEMM 会涉及的 6 个关键概念：

1. **SM（Streaming Multiprocessor）**：GPU 如何将线程块分配给计算单元？
2. **Warp / Thread Block**：线程怎样协作处理一个矩阵 Tile？
3. **Shared Memory / Registers**：为什么复用片上数据比重复读取 HBM 更加高效？
4. **Tensor Core / WGMMA**：如何用专门的矩阵乘加指令代替普通标量乘加？
5. **TMA（Tensor Memory Accelerator）**：如何异步搬运数据，让计算与访存重叠？
6. **Pipeline / Occupancy**：如何在隐藏延迟的同时控制寄存器和共享内存消耗？

下面分别回顾这 6 个概念的精确定义。

## 第一部分：六个核心概念

### 1. SM — Streaming Multiprocessor（流式多处理器）

> An SM is a hardware unit in an NVIDIA GPU. An SM runs one or more thread blocks. An SM has warp schedulers, execution units, registers, and shared memory.

SM 是 NVIDIA GPU 内部的一个硬件计算单元。一个 GPU 包含多个 SM，每个 SM 可以同时驻留并执行一个或多个 Thread Block。SM 内部包含执行指令所需的计算单元、线程调度器和片上存储资源。

需要明确：

- GPU 是完整的处理器；
- SM 是 GPU 内部的计算单元；
- CUDA Core 和 Tensor Core 是 SM 内部的执行单元。

因此，SM 不是一个 CUDA Core，也不是一个线程。

### 2. Warp / Thread Block（线程束与线程块）

这两个概念必须分别定义。

**Thread Block**

> A thread block is a group of threads that run on one SM.

Thread Block 是 CUDA 程序中一组协作执行的线程。同一个 Block 的线程在同一个 SM 上执行，可以通过 Shared Memory 交换数据，并通过同步操作协调执行。

**Warp**

> A warp is a group of 32 threads in a CUDA thread block. The SM schedules instructions for warps.

Warp 是 NVIDIA GPU 的基本线程调度单位。一个 Warp 包含 32 个线程，线程通过 SIMT 模型执行指令。例如，一个 Block 包含 128 个线程，则对应 4 个 Warp。

另外，Tile 不是线程，也不是硬件单元。Tile 是从矩阵中划分出来的一块数据。Thread Block 负责组织线程，Tile 描述这些线程处理的数据。

例如，Block 可以负责计算输出矩阵中的一个 $64\times 64$ Tile。在 DeepGEMM 的某些持久化调度实现中，一个 Block 还可以先后处理多个 Tile。

### 3. Shared Memory / Registers（共享内存与寄存器）

**Registers**

> Registers hold data for individual threads. Other threads cannot directly access these registers.

Register 是 SM 内部用于存储线程私有数据的高速存储资源。线程通常将中间计算结果保存在寄存器中。

**Shared Memory**

> Shared memory holds data that threads in the same block can use.

Shared Memory 是 SM 内部的片上存储空间。同一个 Thread Block 的线程可以通过它共享数据。

二者最重要的区别是：

| 维度 | Registers | Shared Memory |
| --- | --- | --- |
| 数据归属 | 单个 Thread | 单个 Thread Block |
| 访问方式 | 线程私有 | Block 内共享 |
| 主要用途 | 中间变量、累加值 | 数据复用、线程间通信 |
| 资源限制 | 寄存器总量有限 | 共享内存容量有限 |

为什么它们比重复读取 HBM 有利？因为 HBM 位于 GPU 芯片外部，数据需要经过存储系统传输到计算单元；而 Registers 和 Shared Memory 位于 SM 片上，通常具有更低的访问延迟和更高的片上带宽。但需要注意，Global Memory 访问可能由缓存命中满足，并不代表每次都会访问 HBM。

### 4. Tensor Core / WGMMA（张量核心与矩阵乘加指令）

**Tensor Core**

> A Tensor Core is a hardware unit that does matrix multiply-accumulate operations.

Tensor Core 是 NVIDIA GPU 中专门执行矩阵乘加运算的硬件计算单元，它主要执行：

$$
D=A B+C.
$$

与普通 CUDA Core 逐个执行标量乘加相比，Tensor Core 使用专门的矩阵计算数据通路，能够提供更高的矩阵运算吞吐量。

**WGMMA — Warpgroup Matrix Multiply-Accumulate**

> WGMMA is an instruction family for Tensor Cores in NVIDIA Hopper GPUs. Four warps work together to issue a WGMMA operation.

WGMMA 是 NVIDIA Hopper 架构引入的一组异步矩阵乘加指令。它的关键特点是：一个 Warpgroup 包含 4 个 Warp，即 128 个线程，这些线程协作发起矩阵乘加操作。

因此：

- Tensor Core 是硬件；
- WGMMA 是指令；
- Warpgroup 是执行该指令的线程组。

WGMMA 并不是 Tensor Core 的唯一指令接口；在其他 NVIDIA GPU 架构中，矩阵乘加也可以使用不同的指令机制。

### 5. TMA — Tensor Memory Accelerator（张量内存加速器）

> TMA is a hardware unit that moves tensor data. On Hopper GPUs, TMA moves data between global memory and shared memory. The transfer can continue while threads do other work.

TMA 是 NVIDIA Hopper 架构中的专用数据搬运硬件。它可以异步传输多维张量数据，例如在 Global Memory 和 Shared Memory 之间搬运矩阵 Tile。

这里的“异步”是指：程序发起数据传输后，不必一直等待传输结束才能执行其他独立工作。例如：

- TMA 加载 Tile $k+1$
- WGMMA 计算 Tile $k$

两个操作可以在适当的流水线调度和同步机制下重叠执行。TMA 负责搬运数据，WGMMA 负责计算矩阵乘积，两者不执行相同的任务；同时异步传输还需要正确的同步，程序必须确认数据已经到达，才能读取这些数据。

### 6. Pipeline / Occupancy（流水线与占用率）

这两个概念也必须分别定义。

**Pipeline**

> A pipeline divides work into stages. Different stages can process different data at the same time.

Pipeline 是将一个计算任务划分为多个阶段，并允许不同阶段在同一时间处理不同数据的执行方式。在 GEMM 中，常见的阶段包含数据加载、矩阵计算和结果写回。通过流水线，Kernel 可以在计算当前 Tile 时提前加载下一块数据，从而减少计算单元因等待数据而空闲的时间。

**Occupancy**

> Occupancy is the number of active warps on an SM divided by its maximum number of active warps.

Occupancy 是 SM 中活跃 Warp 数量与该 SM 支持的最大活跃 Warp 数量之比：

$$
\mathrm{Occupancy} = \frac{\text{Active Warps}}{\text{Maximum Active Warps}}.
$$

例如，假设某个 SM 最多支持 64 个 Warp，同时驻留 16 个 Warp，则理论 Occupancy 为：

$$
\frac{16}{64}=25\%.
$$

Occupancy 与执行单元利用率不是同一个指标。更高的 Occupancy 通常有助于隐藏访存延迟，但不一定意味着更高的实际吞吐量，因为增加并发 Warp 也需要更多 Registers 和 Shared Memory。

### 7. 将六组概念放在同一个系统里

前面这些术语实际上描述了 GPU Kernel 的几个不同方面：

| 类别 | 概念 | 核心意义 |
| --- | --- | --- |
| 执行组织 | SM | 在哪里执行 |
| 执行组织 | Thread Block / Warp | 哪些线程协作执行 |
| 数据存储 | Registers / Shared Memory | 数据保存在哪里 |
| 计算 | Tensor Core / WGMMA | 如何执行矩阵乘加 |
| 数据传输 | TMA | 如何搬运矩阵数据 |
| 性能组织 | Pipeline / Occupancy | 如何组织并发与隐藏延迟 |

理解 DeepGEMM 时，可以始终沿着下面这条逻辑：

$$
\text{Block/Warp 调度} \longrightarrow \text{TMA 数据加载} \longrightarrow \text{Shared Memory} \longrightarrow \text{WGMMA 计算} \longrightarrow \text{输出写回}
$$

Pipeline 协调上述阶段的重叠执行，Occupancy 衡量 SM 中驻留 Warp 的程度。这六组概念不是六项独立的优化技巧，它们共同描述了一个 GPU Kernel 如何组织线程、存储数据、执行运算以及利用硬件资源。

在下一步学习 DeepGEMM 源码之前，建议先把 Thread Block 与 Warp、Shared Memory 与 Registers、Tensor Core 与 WGMMA 这三组区别完全弄清楚，它们是理解后面 TMA 和 Pipeline 的基础。

## 第二部分：GPU 硬件常数速查表（H100）

对于学习 CUDA 和 DeepGEMM，建议专门建立一份 **GPU Hardware Constants Cheat Sheet（GPU 硬件常数速查表）**，就像刚学 C/C++ 时记忆 `int = 4 Bytes`、`float = 4 Bytes` 一样。但要区分三种数字：

- **固定值**：由 NVIDIA CUDA 架构或特定指令规定；
- **硬件上限**：由具体 GPU 架构决定，例如 H100；
- **可调参数**：由 Kernel 程序员选择，不是硬件常数。

以下以 NVIDIA CUDA 为基础，涉及具体硬件容量时统一使用 **H100（Hopper，Compute Capability 9.0）** 作为参考，数据依据 NVIDIA 官方编程指南与 Hopper Tuning Guide。

### 1. 数据类型与存储单位

这部分最接近传统编程语言里的 `sizeof` 表：

| 数据类型 | 位数 | 存储大小 |
| --- | --- | --- |
| `int8` / `char` | 8 bits | 1 Byte |
| `int16` | 16 bits | 2 Bytes |
| `int32` / `int` | 32 bits | 4 Bytes |
| `int64` | 64 bits | 8 Bytes |
| `FP4` | 4 bits | 0.5 Byte/元素（打包存储） |
| `FP8` | 8 bits | 1 Byte |
| `FP16` / `half` | 16 bits | 2 Bytes |
| `BF16` | 16 bits | 2 Bytes |
| `FP32` / `float` | 32 bits | 4 Bytes |
| `FP64` / `double` | 64 bits | 8 Bytes |

基本换算：

$$
1\ \text{Byte}=8\ \text{bits}, \qquad 1\ \text{KiB}=1024\ \text{Bytes}, \qquad 1\ \text{MiB}=1024\ \text{KiB}.
$$

注意，`int = 4 Bytes` 是常见 CUDA 环境下的情况，不是 C 语言在所有平台上的绝对规定。FP4 的半字节是平均打包存储大小，另外可能需要额外存储 Scaling Factors。TF32 通常以 FP32 的 4 字节存储表示为输入，并不是一个独立的 19-bit 内存数据类型。

### 2. GPU 线程组织常数

| 概念 | 数值 | 性质 |
| --- | --- | --- |
| 1 Warp | 32 Threads | CUDA 固定 |
| 1 Warpgroup（Hopper WGMMA） | 4 Warps | 指令规定 |
| 1 Warpgroup | 128 Threads | 指令规定 |
| 1 Thread Block | 1–1024 Threads | 程序可选，受硬件限制 |
| 常见 Block Size | 128 / 256 Threads | 工程选择 |
| 128-Thread Block | 4 Warps | 计算得到 |
| 256-Thread Block | 8 Warps | 计算得到 |
| 一个 Block 的最大线程数（H100） | 1024 | 硬件上限 |

核心换算：

$$
1\ \text{Warpgroup} = 4\ \text{Warps} = 128\ \text{Threads}, \qquad N_{\mathrm{Warps}} = \left\lceil\frac{N_{\mathrm{Threads}}}{32}\right\rceil.
$$

需要记住一个区别：Warp 的大小固定，但 Block 的大小由你选择；Hopper 的 128-thread Warpgroup 也不意味着每个 CUDA Block 必须包含 128 个线程。

### 3. H100 SM 的硬件资源常数

这一组数字直接约束 Kernel 能使用多少寄存器、共享内存和并发线程：

| 硬件资源 | H100 数值 |
| --- | --- |
| 最大驻留 Threads / SM | 2048 |
| 最大驻留 Warps / SM | 64 |
| 最大驻留 Blocks / SM | 32 |
| 最大 Registers / Thread | 255 |
| Registers / SM | 65,536 个 32-bit 寄存器 |
| Register File 容量 / SM | 256 KiB |
| 最大 Shared Memory / SM | 228 KiB |
| 最大 Shared Memory / Block | 227 KiB |

需要注意，这里给出的是各项独立上限，并不意味着它们可以同时达到。例如在 H100 上：

$$
64\ \text{Warps}\times 32\ \text{Threads} = 2048\ \text{Threads},
$$

线程和 Warp 的最大驻留数量是一致的。但如果一个 Kernel 使用了大量 Registers 或 Shared Memory，即使线程总数尚未达到 2048，也可能无法让更多 Block 驻留在同一个 SM 上。另外，H100 的 Shared Memory 容量可配置，228 KiB 是最大容量而非默认容量。

### 4. Shared Memory、访存和 TMA 常数

| 概念 | 数值 | 适用范围 |
| --- | --- | --- |
| Shared Memory Banks | 32 Banks | H100 |
| 常规 Bank 字宽 | 4 Bytes（32 bits） | H100 |
| 一个 Warp 连续读取 32 个 FP32 | 128 Bytes 数据 | 计算得到 |
| 一维 TMA Bulk Copy 地址对齐 | 16 Bytes | Hopper 对应指令 |
| 一维 TMA Bulk Copy 传输大小 | 16 Bytes 的整数倍 | Hopper 对应指令 |
| Hopper TMA 张量维度 | 1D–5D | 硬件能力 |

注意，TMA 的 16 字节对齐规则对应上述一维 Bulk Copy 操作，其他多维 TMA 操作有各自的布局和对齐约束，不能把 16 字节当作所有 TMA 操作的统一要求。其中最重要的是：

$$
32\ \text{Banks}\times 4\ \text{Bytes}=128\ \text{Bytes},
$$

它说明 32 个 Bank 各提供一个 32-bit 数据字时合计是 128 Bytes，有助于理解为何连续访存有利，但不意味着每条 Shared Memory 指令的吞吐量必定等于 128 Bytes。

### 5. DeepGEMM 中常见的可调数字

下面这些看起来像 Magic Numbers，但并不是固定硬件常数：

| 参数 | 示例值 | 含义 |
| --- | --- | --- |
| `BLOCK_M` | 64、128 | 输出 Tile 的行数 |
| `BLOCK_N` | 64、128、256 | 输出 Tile 的列数 |
| `BLOCK_K` | 32、64、128 | $K$ 维度的分块大小 |
| `num_stages` | 2、3、4、5 | Pipeline 阶段数量 |
| `num_warps` | 4、8 | 部分 Kernel 的 Warp 配置 |
| `num_sms` | 视 GPU 而定 | 参与执行的 SM 数量配置 |

例如，一个 GEMM Kernel 使用 $(B_M,B_N,B_K)=(64,128,32)$，意味着它把计算组织成 $64\times 128$ 的输出分块，每轮沿 $K$ 维度处理 32 个元素。但这个 Tile 不代表 Block 必须包含 $64\times 128$ 个线程：一个线程通常会参与多个输出元素的计算，Tensor Core 也会以自己的指令粒度完成矩阵乘加。

### 6. 用这些数字做一次实际计算

假设 H100 上有一个 Kernel：每个 Block 使用 128 Threads，每个 Thread 使用 64 个 32-bit Registers（暂时忽略其他资源限制和寄存器分配粒度）。那么每个 Block 需要：

$$
128\times 64=8192\ \text{Registers}.
$$

H100 每个 SM 有 65,536 个 Registers，因此仅从寄存器容量考虑：

$$
\left\lfloor\frac{65536}{8192}\right\rfloor = 8\ \text{Blocks}, \qquad 8\times 128=1024\ \text{Threads}.
$$

因此，寄存器约束下的理论 Occupancy 为：

$$
\frac{1024}{2048}=50\%.
$$

实际 Occupancy 还要考虑 Shared Memory、Block 限制、寄存器分配粒度等因素。这个例子解释了为什么 GPU 编程需要记忆硬件常数：它们可以直接用于计算一个 Kernel 的资源占用，而不仅仅是方便阅读源码。

### 7. 如何查询自己 GPU 的具体数值？

不必死记所有 GPU 的硬件规格，CUDA 和 PyTorch 可以查询很多实际设备参数：

```python
import torch

p = torch.cuda.get_device_properties(0)
print("GPU:", p.name)
print("Compute Capability:", p.major, p.minor)
print("SM count:", p.multi_processor_count)

for key in [
    "warp_size",
    "max_threads_per_block",
    "max_threads_per_multi_processor",
    "regs_per_multiprocessor",
    "shared_memory_per_block",
    "shared_memory_per_multiprocessor",
]:
    print(key, getattr(p, key, "Not exposed"))
```

如果部分字段没有被当前 PyTorch 版本暴露，可以使用 CUDA Runtime API 的 `cudaGetDeviceProperties` 查询。

### 8. 建议优先记住的 10 个数字

| 编号 | 项目 | 数值 |
| --- | --- | --- |
| 01 | 1 Byte | 8 bits |
| 02 | 1 FP32 / int32 | 4 Bytes |
| 03 | 1 BF16 / FP16 | 2 Bytes |
| 04 | 1 FP8 | 1 Byte |
| 05 | 1 Warp | 32 Threads |
| 06 | 1 Hopper Warpgroup | 4 Warps = 128 Threads |
| 07 | H100 最大 Threads / Block | 1024 |
| 08 | H100 最大 Warps / SM | 64 |
| 09 | H100 Registers / SM | 65,536 个 32-bit Registers |
| 10 | H100 最大 Shared Memory / SM | 228 KiB |

其中，前六项属于入门需要立即熟悉的存储和执行单位；后四项是 H100 的特定硬件上限。

建议 DeepGEMM 学习笔记以后固定包含三张基础表：数据类型大小、线程组织常数、目标 GPU 硬件资源上限。接触一款新 GPU 时，只需重新核对第三张表，以及任何架构特定的指令规则。这样，后续分析 `BLOCK_M`、`num_stages` 或寄存器瓶颈时，就有了明确的量化基础。
