---
title: "Core Distinctions Between Triton and CUDA C++"
slug: "2026-10-28-triton-vs-cuda-cpp"
date: "2026-10-28"
created: "2026-10-28 14:34:25"
updated: "2026-10-28 14:37:38"
category: "systems"
lang: "en"
summary: "Comparing Triton and CUDA C++ across programming abstraction, thread mapping, and hardware control, and unpacking the three hierarchies (data, execution, hardware) through a 4096×4096 matrix multiplication."
---

## 1. Core Distinctions Between Triton and CUDA C++

| Dimension | Triton | CUDA C++ |
| --- | --- | --- |
| Language | Python + Triton DSL | C++ + CUDA extensions |
| Programming abstraction | Block / Tile level | Thread / Warp / Block level |
| Thread mapping | Largely handled by the compiler | Explicit thread organization and collaboration |
| Register management | Compiler-driven | Finer control via code structure and compiler flags |
| Shared Memory | High-level abstraction & compiler-managed (with explicit options) | Direct control over allocation, layout, and synchronization |
| Warp collaboration | Mostly via high-level ops and layout abstractions | Direct Warp Intrinsics |
| Hardware-specific instructions | Constrained by Triton backend support | Full access to low-level hardware & toolchain intrinsics |
| Development & iteration | Generally faster | Typically higher engineering effort |
| Debugging complexity | Relatively lower | Relatively higher |
| Performance ceiling | Often already near peak for simple kernels | Greater headroom for complex hardware optimizations |
| Cross-device portability | Depends on Triton backend | Depends on CUDA-compatible toolchains and target architecture |

## 2. Three Hierarchies: From Coarse to Fine

In GPU / PPU programming, abstractions can be viewed along three dimensions from coarse to fine: **data granularity**, **parallel execution granularity**, and **hardware granularity**. They correspond to one another without being strictly identical layers.

![Three hierarchies of GPU programming: Data, Execution, and Hardware](assets/three-hierarchies-en.png)

The two most important chains are:

$$
\underbrace{\text{Tensor} \rightarrow \text{Tile} \rightarrow \text{Vector} \rightarrow \text{Element}}_{\text{What data is operated on}}
$$

$$
\underbrace{\text{Grid} \rightarrow \text{Block} \rightarrow \text{Warp} \rightarrow \text{Thread}}_{\text{Who performs the computation}}
$$

**Triton primarily programs at the Tile level, whereas CUDA C++ traditionally programs at the Thread level.** Still, CUDA C++ can explicitly structure tiles, and modern Triton also exposes finer-grained layout controls.

## 3. Making the Hierarchies Concrete with MatMul

Consider computing:

$$
C=AB,\qquad A,B\in\mathbb{R}^{4096\times 4096}.
$$

Data granularity breaks down as follows:

| Level | Example | Meaning |
| --- | --- | --- |
| Tensor | $4096\times 4096$ | Full matrix |
| Tile | $128\times 64$ | Output matrix block processed together |
| Subtile | $32\times 32$ | Finer partition within a tile |
| Vector | 4 or 8 elements | Contiguous or logically grouped elements |
| Element | One FP32 | Single scalar value |

Using CUDA C++, we can assign one Thread Block to each output tile:

- **One Grid**: $32\times 64=2048$ blocks in total;
- **One Block**: e.g., 256 threads;
- **One Warp**: fixed at 32 threads in NVIDIA CUDA, giving 8 warps per block;
- **One Thread**: handles loading, computing, and storing a subset of elements (often multiple elements per thread).

> Note: The 32-thread warp width is an NVIDIA CUDA convention; one should not assume other accelerators (such as T-Head PPU) share the exact same physical execution width without verifying their SDK.

For studying DeepGEMM, FuseMuon, and PPU kernel optimization, the central relationship to internalize is:

$$
\text{Tile (how data is partitioned)} \longrightarrow \text{Warp/Thread (who computes)} \longrightarrow \text{Memory (where data resides)}
$$

For the exact same $128\times 64$ tile, you can:

- assign different numbers of warps;
- partition subtiles across threads differently;
- keep intermediate values in Shared Memory vs. Registers;
- reorder memory accesses to increase data reuse and cut memory traffic.

These distinct mapping strategies compute the exact same math yet achieve very different runtimes. **Tiles are the key bridge between high-level math and hardware execution**, and the main advantage of CUDA C++ over traditional Triton is finer-grained control over that mapping.
