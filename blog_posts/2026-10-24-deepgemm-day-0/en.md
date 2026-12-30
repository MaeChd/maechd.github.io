---
title: "DeepGEMM Day 0: Six Core Concepts and GPU Hardware Constants"
slug: "2026-10-24-deepgemm-day-0"
date: "2026-10-24"
created: "2026-10-24 19:41:40"
updated: "2026-10-24 20:13:40"
category: "systems"
lang: "en"
summary: "Reviewing the six foundational GPU concepts behind DeepGEMM (SM, Warp/Thread Block, Shared Memory/Registers, Tensor Core/WGMMA, TMA, Pipeline/Occupancy) alongside an H100 hardware constants cheat sheet."
---

Before reading DeepGEMM, it helps to review six core concepts:

1. **SM (Streaming Multiprocessor)**: how a GPU assigns thread blocks to compute units.
2. **Warp / Thread Block**: how threads collaborate to compute a matrix tile.
3. **Shared Memory / Registers**: why reusing on-chip data beats repeatedly reading HBM.
4. **Tensor Core / WGMMA**: how dedicated matrix multiply-accumulate instructions replace scalar arithmetic.
5. **TMA (Tensor Memory Accelerator)**: how asynchronous tensor transfers overlap memory traffic with compute.
6. **Pipeline / Occupancy**: how to hide latency while balancing register and shared memory budgets.

Below are precise definitions for all six concepts, followed by a hardware constants reference sheet.

## Part I: Six Core Concepts

### 1. SM — Streaming Multiprocessor

> An SM is a hardware unit in an NVIDIA GPU. An SM runs one or more thread blocks. An SM has warp schedulers, execution units, registers, and shared memory.

An SM is a hardware compute unit inside an NVIDIA GPU. A GPU contains many SMs, and each SM can host and execute one or more Thread Blocks concurrently. Inside an SM sit execution units, warp schedulers, and on-chip memory resources.

To keep the hierarchy sharp:

- The **GPU** is the complete processor;
- An **SM** is a compute unit inside the GPU;
- **CUDA Cores** and **Tensor Cores** are execution units inside an SM.

Thus, an SM is neither a CUDA Core nor a thread.

### 2. Warp / Thread Block

These two concepts must be defined separately.

**Thread Block**

> A thread block is a group of threads that run on one SM.

A Thread Block is a group of collaborating threads in CUDA. All threads in the same block execute on the same SM, can exchange data via Shared Memory, and coordinate through block-level synchronization.

**Warp**

> A warp is a group of 32 threads in a CUDA thread block. The SM schedules instructions for warps.

A Warp is the fundamental scheduling unit on an NVIDIA GPU: 32 threads executing under the SIMT model. For example, a 128-thread block corresponds to 4 warps.

Note also that a **Tile** is neither a thread nor a hardware unit—it is a partitioned block of matrix data. Thread Blocks organize threads; Tiles describe the data those threads operate on. A block may compute a $64\times 64$ output tile, and in persistent-kernel schedules (such as in DeepGEMM), a single block can iterate across multiple tiles sequentially.

### 3. Shared Memory / Registers

**Registers**

> Registers hold data for individual threads. Other threads cannot directly access these registers.

Registers are fast on-chip storage inside an SM holding thread-private state, such as intermediate values and accumulators.

**Shared Memory**

> Shared memory holds data that threads in the same block can use.

Shared Memory is on-chip SRAM inside an SM shared among threads belonging to the same Thread Block.

| Dimension | Registers | Shared Memory |
| --- | --- | --- |
| Ownership | Single Thread | Single Thread Block |
| Access scope | Thread-private | Shared across the Block |
| Typical role | Intermediate values, accumulators | Data reuse, inter-thread communication |
| Resource limit | Finite per-SM register file | Finite per-SM shared memory capacity |

Why are they preferable to repeatedly reading HBM? HBM sits off-chip and incurs long transfer latency through the memory subsystem, whereas Registers and Shared Memory sit on-chip inside the SM with far lower latency and higher bandwidth. (Keep in mind, however, that global memory accesses can hit L1/L2 caches and do not always go all the way to HBM.)

### 4. Tensor Core / WGMMA

**Tensor Core**

> A Tensor Core is a hardware unit that does matrix multiply-accumulate operations.

Tensor Cores are specialized matrix compute units inside NVIDIA GPUs executing:

$$
D=A B+C.
$$

Compared with CUDA Cores executing scalar multiply-adds one by one, Tensor Cores use dedicated matrix datapaths for dramatically higher throughput.

**WGMMA — Warpgroup Matrix Multiply-Accumulate**

> WGMMA is an instruction family for Tensor Cores in NVIDIA Hopper GPUs. Four warps work together to issue a WGMMA operation.

WGMMA is an asynchronous matrix multiply-accumulate instruction family introduced on Hopper. A **Warpgroup** consists of 4 warps (128 threads) cooperating to issue a WGMMA operation.

Thus:

- **Tensor Core** is the hardware;
- **WGMMA** is the instruction family;
- **Warpgroup** is the group of threads executing it.

WGMMA is not the only Tensor Core interface—other NVIDIA architectures expose different matrix instructions.

### 5. TMA — Tensor Memory Accelerator

> TMA is a hardware unit that moves tensor data. On Hopper GPUs, TMA moves data between global memory and shared memory. The transfer can continue while threads do other work.

TMA is Hopper's dedicated hardware engine for asynchronously moving multidimensional tensor tiles between Global Memory and Shared Memory.

"Asynchronous" means threads can issue a transfer and proceed with independent work rather than stalling until the transfer finishes—for example:

- TMA loads Tile $k+1$
- WGMMA computes Tile $k$

With proper pipelining and barriers, data movement and matrix compute overlap cleanly. TMA moves data; WGMMA computes; and proper synchronization is still required to confirm data arrival before reading.

### 6. Pipeline / Occupancy

**Pipeline**

> A pipeline divides work into stages. Different stages can process different data at the same time.

Pipelining splits kernel work into stages—such as loading, matrix math, and epilogue write-back—so different stages run concurrently on different tiles, hiding memory latency.

**Occupancy**

> Occupancy is the number of active warps on an SM divided by its maximum number of active warps.

$$
\mathrm{Occupancy} = \frac{\text{Active Warps}}{\text{Maximum Active Warps}}.
$$

For instance, if an SM supports up to 64 warps and currently hosts 16 resident warps, theoretical occupancy is $16/64 = 25\%$.

Occupancy is not synonymous with compute utilization. Higher occupancy helps hide latency, yet pushing occupancy higher does not automatically maximize throughput because additional concurrent warps also consume Registers and Shared Memory.

### 7. Putting All Six Concepts Together

| Category | Concept | Core Question Answered |
| --- | --- | --- |
| Execution organization | SM | Where work executes |
| Execution organization | Thread Block / Warp | Which threads collaborate |
| Data storage | Registers / Shared Memory | Where on-chip data lives |
| Compute | Tensor Core / WGMMA | How matrix multiply-accumulate executes |
| Data movement | TMA | How matrix tiles are transferred |
| Performance organization | Pipeline / Occupancy | How concurrency hides latency |

When reading DeepGEMM, keep this flow in mind:

$$
\text{Block/Warp Scheduling} \longrightarrow \text{TMA Load} \longrightarrow \text{Shared Memory} \longrightarrow \text{WGMMA Compute} \longrightarrow \text{Write-Back}
$$

Pipelining orchestrates overlap across these stages, while Occupancy measures warp residency on each SM. Together, these six concepts form a unified picture of how a GPU kernel organizes threads, memory, math, and hardware resources.

Before diving into DeepGEMM's source code, make sure the distinctions between **Thread Block vs. Warp**, **Shared Memory vs. Registers**, and **Tensor Core vs. WGMMA** are crystal clear—they underpin TMA and pipelining.

## Part II: GPU Hardware Constants Cheat Sheet (H100)

Just as C/C++ beginners memorize `int = 4 Bytes` and `float = 4 Bytes`, CUDA and DeepGEMM learners benefit from maintaining a hardware constants cheat sheet—while distinguishing three categories of numbers:

- **Fixed constants**: dictated by CUDA or specific instructions;
- **Hardware limits**: specific to a GPU architecture (here **NVIDIA H100, Hopper, Compute Capability 9.0**);
- **Tunable parameters**: chosen by the kernel author, not hardware constants.

### 1. Data Types and Storage Sizes

| Data Type | Bit Width | Storage Size |
| --- | --- | --- |
| `int8` / `char` | 8 bits | 1 Byte |
| `int16` | 16 bits | 2 Bytes |
| `int32` / `int` | 32 bits | 4 Bytes |
| `int64` | 64 bits | 8 Bytes |
| `FP4` | 4 bits | 0.5 Byte/element (packed) |
| `FP8` | 8 bits | 1 Byte |
| `FP16` / `half` | 16 bits | 2 Bytes |
| `BF16` | 16 bits | 2 Bytes |
| `FP32` / `float` | 32 bits | 4 Bytes |
| `FP64` / `double` | 64 bits | 8 Bytes |

Basic conversions:

$$
1\ \text{Byte}=8\ \text{bits}, \qquad 1\ \text{KiB}=1024\ \text{Bytes}, \qquad 1\ \text{MiB}=1024\ \text{KiB}.
$$

Note that `int = 4 Bytes` reflects standard CUDA environments rather than a universal C mandate; FP4 storage is packed and typically paired with scaling factors; and TF32 uses standard 4-byte FP32 storage as input rather than a standalone 19-bit memory format.

### 2. Thread Organization Constants

| Concept | Value | Nature |
| --- | --- | --- |
| 1 Warp | 32 Threads | Fixed by CUDA |
| 1 Warpgroup (Hopper WGMMA) | 4 Warps | Instruction-defined |
| 1 Warpgroup | 128 Threads | Instruction-defined |
| 1 Thread Block | 1–1024 Threads | Program-chosen, hardware-capped |
| Common Block Size | 128 / 256 Threads | Engineering choice |
| 128-Thread Block | 4 Warps | Derived |
| 256-Thread Block | 8 Warps | Derived |
| Max Threads / Block (H100) | 1024 | Hardware limit |

$$
1\ \text{Warpgroup} = 4\ \text{Warps} = 128\ \text{Threads}, \qquad N_{\mathrm{Warps}} = \left\lceil\frac{N_{\mathrm{Threads}}}{32}\right\rceil.
$$

Remember: warp size is fixed, whereas block size is up to you—Hopper's 128-thread warpgroup does not force every CUDA block to have exactly 128 threads.

### 3. H100 SM Hardware Resource Limits

| Hardware Resource | H100 Value |
| --- | --- |
| Max resident Threads / SM | 2048 |
| Max resident Warps / SM | 64 |
| Max resident Blocks / SM | 32 |
| Max Registers / Thread | 255 |
| Registers / SM | 65,536 (32-bit registers) |
| Register File / SM | 256 KiB |
| Max Shared Memory / SM | 228 KiB |
| Max Shared Memory / Block | 227 KiB |

These are individual upper bounds and cannot necessarily be attained simultaneously. On H100, $64\ \text{Warps} \times 32\ \text{Threads} = 2048\ \text{Threads}$, so thread and warp ceilings match; yet high register or shared memory usage per block will cap resident blocks well before reaching 2048 threads. Likewise, 228 KiB is the configurable maximum Shared Memory per SM, not an automatic default.

### 4. Shared Memory, Memory Access, and TMA Constants

| Concept | Value | Scope |
| --- | --- | --- |
| Shared Memory Banks | 32 Banks | H100 |
| Standard Bank Width | 4 Bytes (32 bits) | H100 |
| Contiguous 32 × FP32 Warp Load | 128 Bytes | Derived |
| 1D TMA Bulk Copy Alignment | 16 Bytes | Hopper 1D bulk copy |
| 1D TMA Bulk Copy Transfer Size | Multiple of 16 Bytes | Hopper 1D bulk copy |
| Hopper TMA Tensor Rank | 1D–5D | Hardware capability |

The key identity

$$
32\ \text{Banks}\times 4\ \text{Bytes}=128\ \text{Bytes}
$$

shows why 32 banks each supplying a 32-bit word deliver 128 Bytes together (explaining why coalesced/conflict-free access matters), though actual instruction throughput depends on the access pattern. Note also that the 16-byte rule applies specifically to 1D TMA bulk copies, while multidimensional TMA tensor copies have their own layout constraints.

### 5. Common Tunable Parameters in DeepGEMM

| Parameter | Example Values | Meaning |
| --- | --- | --- |
| `BLOCK_M` | 64, 128 | Output tile rows |
| `BLOCK_N` | 64, 128, 256 | Output tile columns |
| `BLOCK_K` | 32, 64, 128 | $K$-dimension tile size |
| `num_stages` | 2, 3, 4, 5 | Pipeline stages |
| `num_warps` | 4, 8 | Warp configuration |
| `num_sms` | GPU-dependent | Active SM count |

For instance, $(B_M,B_N,B_K)=(64,128,32)$ computes $64\times 128$ output tiles while stepping 32 elements along $K$ per iteration—without implying $64\times 128$ threads per block, since each thread and Tensor Core instruction handles multiple output elements.

### 6. Putting the Numbers to Work

Suppose an H100 kernel uses 128 threads per block and 64 32-bit registers per thread (ignoring allocation granularity and other limits for a back-of-the-envelope estimate):

$$
128\times 64 = 8192\ \text{Registers / Block}.
$$

With 65,536 registers per SM on H100:

$$
\left\lfloor\frac{65536}{8192}\right\rfloor = 8\ \text{Blocks} \implies 8\times 128 = 1024\ \text{Threads},
$$

yielding a register-limited theoretical occupancy of

$$
\frac{1024}{2048} = 50\%.
$$

In practice, Shared Memory, block limits, and register allocation granularity also apply. This example shows why memorizing hardware constants pays off: they immediately quantify kernel resource bottlenecks.

### 7. Querying Your Own GPU Specs

You do not need to memorize specs for every GPU—PyTorch and CUDA expose them directly:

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

If any field is omitted in your PyTorch build, query `cudaGetDeviceProperties` directly via the CUDA Runtime API.

### 8. Ten Numbers Worth Memorizing First

| # | Item | Value |
| --- | --- | --- |
| 01 | 1 Byte | 8 bits |
| 02 | 1 FP32 / int32 | 4 Bytes |
| 03 | 1 BF16 / FP16 | 2 Bytes |
| 04 | 1 FP8 | 1 Byte |
| 05 | 1 Warp | 32 Threads |
| 06 | 1 Hopper Warpgroup | 4 Warps = 128 Threads |
| 07 | H100 Max Threads / Block | 1024 |
| 08 | H100 Max Warps / SM | 64 |
| 09 | H100 Registers / SM | 65,536 (32-bit Registers) |
| 10 | H100 Max Shared Memory / SM | 228 KiB |

The first six are fundamental storage and execution units; the last four are H100-specific limits. Keeping three core tables—data type sizes, thread constants, and target GPU resource limits—gives every future analysis of `BLOCK_M`, `num_stages`, or register pressure a concrete quantitative anchor.
