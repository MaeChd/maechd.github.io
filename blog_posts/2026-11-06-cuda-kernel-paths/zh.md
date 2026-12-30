---
title: "算子优化的两条路径（CUDA）"
slug: "2026-11-06-cuda-kernel-paths"
date: "2026-11-06"
created: "2026-11-06 15:45:40"
updated: "2026-11-06 15:49:59"
category: "systems"
lang: "zh"
summary: "对比 CUDA 生态中算子优化的两条编译与编程路径（PTX 路线与 CUDA Tile IR / cuTile 路线），整理不同工具链在底层控制能力、开发成本与研究切入点上的取舍。"
---

在当前 CUDA GPU 算子优化生态中，整体可以沿着两条主要路径来理解：

- **第一条路径（基于 PTX 的传统与现代 DSL 路线）**：

$$
\text{Triton / CUDA C++ / CuTe DSL（CUTLASS、CuTe C++、CuTe DSL）} \longrightarrow \text{PTX} \longrightarrow \text{GPU}
$$

- **第二条路径（基于 Tile IR 的声明式分块路线）**：

$$
\text{cuTile} \longrightarrow \text{CUDA Tile IR} \longrightarrow \text{GPU}
$$

## 不同方案的定位对比

| 方案 | 底层控制能力 | 开发成本（典型） | 最大优势 |
| --- | --- | --- | --- |
| Triton | 中等 | 较低 | 快速实现高性能 Kernel |
| cuTile | 较少暴露线程级控制 | 较低至中等 | 编译器自动映射 Tile，跨架构适配 |
| Triton Gluon | 较高 | 中等 | 显式 Layout 控制，保留 Triton 生态 |
| CuTe DSL | 高 | 较高 | Layout、MMA、Pipeline 精细控制 |
| CUDA C++ | 很高 | 较高 | 通用性、线程级控制、硬件指令访问 |

## 从性能优化研究角度如何选择？

| 你想解决的问题 | 优先关注 |
| --- | --- |
| 快速写融合 Kernel，探索算法 | Triton |
| GEMM / Attention 的极致性能 | CuTe DSL、CUTLASS C++ |
| 显式控制线程、同步与内存 | CUDA C++ |
| 利用编译器自动完成 Tile 映射 | cuTile |
| 研究 GPU 编译器和性能可移植性 | Triton IR、CUDA Tile IR |
| 已有 Kernel 调优后仍然很慢 | Nsight、CUDA Graphs、算子融合、端到端 Profiling |

> 注：这里的选择是研究切入点，不是性能排名。
