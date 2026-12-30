---
title: "GPU Optimization: Four Abstraction Layers and Two Optimization Paths"
slug: "2026-10-31-gpu-kernel-optimization"
date: "2026-10-31"
created: "2026-10-31 21:27:36"
updated: "2026-10-31 21:56:35"
category: "systems"
lang: "en"
summary: "Organizing GPU optimization around four abstraction layers (graph, data, execution, hardware) and two optimization paths (intra-kernel vs. cross-kernel), illustrated with compilation pipelines, thread mapping, and SM execution diagrams."
---

To reason systematically about GPU performance, it helps to establish four abstraction layers running from high-level semantics down to physical hardware:

1. **Computational Graph Layer**: defines operators and their dependencies (`Operator → Kernel`); key problems include operator fusion, concurrency, and reuse.
2. **GPU Kernel — Data Layer**: `Tensor → Tile → Subtile → Vector → Element`; key problems include partitioning, memory layout, and data reuse.
3. **GPU Kernel — Execution Layer**: `Grid → Block → Warp → Thread`; key problems include mapping work onto parallel threads and coordinating synchronization.
4. **Hardware Layer**: `GPU → SM → Execution Units`; key problems include saturating compute units and on-chip storage.

This forms a unified cognitive model for GPU optimization:

$$
\underbrace{\text{Operator / Graph}}_{\text{compute semantics}} \xrightarrow{\text{lower \& compile}} \underbrace{\text{Kernel}}_{\text{executable}} \xrightarrow{\text{launch}} \underbrace{\text{Grid / Block / Warp}}_{\text{parallel execution}} \xrightarrow{\text{map}} \underbrace{\text{Hardware}}_{\text{physical execution}}
$$

Frameworks like 3W1H cut across all four layers as an analytical method rather than representing an additional execution layer.

![Four abstraction layers of GPU optimization](assets/gpu-stack-en.png)

## Two Levels of GPU Optimization

GPU optimization splits naturally into two levels:

- **Intra-Kernel Optimization**: preserve a kernel's external semantics while redesigning how it computes internally. For matrix multiplication, this asks:
  - How should tiles be partitioned?
  - How should work be distributed across warps and threads?
  - How should Registers, Shared Memory, and Tensor Cores be utilized?
  - How can memory latency be hidden?

  This level focuses on data layout, thread mapping, and hardware utilization.

- **Cross-Kernel Optimization (Graph & Execution Scheduling)**: look beyond individual kernels to the relationships across operators. For example:
  - Can MatMul and ReLU be fused?
  - Can two independent kernels execute concurrently?
  - Can intermediate tensors be eliminated from HBM?
  - Can intermediate results be reused across operators?

  This level reshapes graph topology, kernel boundaries, dataflow, and execution dependencies.

> **Under correctness constraints, GPU optimization is fundamentally about reorganizing computation, dataflow, and hardware scheduling to eliminate unnecessary compute, memory movement, and stalls. Reducing FLOPs is only one lever and does not by itself guarantee speedup.**

## Triton vs. CUDA C++ Compilation Paths

On NVIDIA GPUs, both Triton and CUDA C++ can lower through PTX before the target-architecture backend produces native machine code (SASS):

![Compilation pipelines for Triton and CUDA C++](assets/triton-vs-cuda-compile-en.png)

## Example: Mapping 1024-Element Addition to Threads

Consider computing the vector addition:

$$
C_i = A_i + B_i,\qquad i = 0,\ldots,1023.
$$

If each thread computes one element and each block contains 256 threads, the execution hierarchy unfolds as `Grid (4 Blocks) → Block 1 (8 Warps) → Warp 0 (32 Threads)`:

![Grid, Block, Warp, and Thread layout for 1024-element vector addition](assets/grid-block-warp-thread-en.png)

## How Do These Threads Actually Execute on a GPU?

Inside a GPU are many SMs (Streaming Multiprocessors), each housing compute units, registers, Shared Memory, and Warp Schedulers.

![Blocks and Warps executing across GPU SMs](assets/gpu-sm-execution-en.png)

During kernel execution, five key steps take place:

1. Blocks from the Grid are scheduled onto available SMs;
2. Each Block remains resident on a single SM for its lifetime;
3. The SM groups threads within each Block into Warps;
4. Warp Schedulers pick ready Warps and issue their instructions;
5. Whenever one Warp stalls waiting on data, the SM switches to another ready Warp to hide latency.
