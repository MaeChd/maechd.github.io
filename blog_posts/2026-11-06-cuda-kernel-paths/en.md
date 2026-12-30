---
title: "Two Paths of CUDA Kernel Optimization"
slug: "2026-11-06-cuda-kernel-paths"
date: "2026-11-06"
created: "2026-11-06 15:45:40"
updated: "2026-11-06 15:49:59"
category: "systems"
lang: "en"
summary: "Comparing the two primary compilation and programming paths in modern CUDA kernel optimization (the PTX stack vs. cuTile / CUDA Tile IR), along with trade-offs across control, engineering cost, and research entry points."
---

Modern CUDA kernel optimization can be organized around two primary programming and compilation paths:

- **Path 1 (PTX-based stack across high-level DSLs and C++)**:

$$
\text{Triton / CUDA C++ / CuTe DSL (CUTLASS, CuTe C++, CuTe DSL)} \longrightarrow \text{PTX} \longrightarrow \text{GPU}
$$

- **Path 2 (Tile IR-based declarative tiling stack)**:

$$
\text{cuTile} \longrightarrow \text{CUDA Tile IR} \longrightarrow \text{GPU}
$$

## Comparison of Kernel Authoring Stacks

| Approach | Low-Level Control | Typical Engineering Cost | Primary Strength |
| --- | --- | --- | --- |
| Triton | Moderate | Lower | Rapid development of high-performance kernels |
| cuTile | Minimal thread-level exposure | Lower to moderate | Compiler-managed tile mapping and cross-architecture portability |
| Triton Gluon | High | Moderate | Explicit layout control while staying within the Triton ecosystem |
| CuTe DSL | High | Higher | Fine-grained control over layouts, MMA instructions, and pipelines |
| CUDA C++ | Very high | Higher | Generality, thread-level control, and direct hardware instruction access |

## Choosing a Research Entry Point

| Problem You Want to Solve | Prioritize |
| --- | --- |
| Rapidly prototyping fused kernels to explore algorithms | Triton |
| Pushing peak GEMM / Attention throughput | CuTe DSL, CUTLASS C++ |
| Explicit control over threads, synchronization, and memory | CUDA C++ |
| Relying on the compiler to automate tile mapping | cuTile |
| Studying GPU compilers and performance portability | Triton IR, CUDA Tile IR |
| End-to-end execution remains slow even after kernel tuning | Nsight, CUDA Graphs, operator fusion, end-to-end profiling |

> Note: These recommendations serve as research entry points, not a performance ranking.
