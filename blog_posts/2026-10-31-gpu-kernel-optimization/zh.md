---
title: "GPU 算子优化：四层抽象与两类路径"
slug: "2026-10-31-gpu-kernel-optimization"
date: "2026-10-31"
created: "2026-10-31 21:27:36"
updated: "2026-10-31 21:56:35"
category: "systems"
lang: "zh"
summary: "建立从计算图、Kernel（数据与执行层级）到 GPU 硬件的四层抽象模型，梳理 Kernel 内部优化与跨 Kernel 图优化两条路径，并配合编译路径与 SM 调度图示具象理解执行机制。"
---

首先需要建立计算层级的概念。在 GPU 的实际计算中，从高层语义到底层实现可以分为四个抽象层级：

1. **计算图层级**：定义有哪些 Operator 以及它们的依赖关系（即 `Operator → Kernel`）；优化问题在于算子融合、算子并行与算子复用。
2. **GPU Kernel — 数据层级**：`Tensor → Tile → Subtile → Vector → Element`；优化问题在于数据如何切分、存储和复用。
3. **GPU Kernel — 执行层级**：`Grid → Block → Warp → Thread`；优化问题在于计算任务如何被映射到并行线程上。
4. **硬件层级**：`GPU → SM → 执行单元`；优化问题在于实际的计算与存储资源如何被充分利用。

可以把 GPU 优化组织成如下认知模型：

$$
\underbrace{\text{Operator / Graph}}_{\text{计算语义}} \xrightarrow{\text{实现与编译}} \underbrace{\text{Kernel}}_{\text{可执行程序}} \xrightarrow{\text{Launch}} \underbrace{\text{Grid / Block / Warp}}_{\text{并行执行组织}} \xrightarrow{\text{映射}} \underbrace{\text{Hardware}}_{\text{物理执行}}
$$

而 3W1H 则是贯穿上述各层的优化思考框架，而不是另一个执行层级。

![GPU 优化四层抽象架构](assets/gpu-stack-zh.png)

## 两类 GPU 优化路径

GPU 优化可以分成两个层次：

- **第一类：Kernel 内部优化** —— 保持 Kernel 的外部计算语义不变，改变它内部如何计算。例如优化 MatMul：
  - 如何划分 Tile？
  - 如何给 Warp 和 Thread 分配工作？
  - 如何利用 Register、Shared Memory 和 Tensor Core？
  - 如何隐藏访存延迟？

  这一层主要关注数据组织、执行组织与硬件利用。

- **第二类：跨 Kernel 优化（计算图与执行调度优化）** —— 不再局限于单个 Kernel，而是考虑多个计算任务之间的关系。例如：
  - MatMul 和 ReLU 能否融合？
  - 两个独立 Kernel 能否并发？
  - 是否可以消除中间 Tensor？
  - 是否可以跨算子复用计算结果？

  这一层主要改变计算图结构、Kernel 边界、数据流与执行依赖。

> **GPU 优化本质上是在正确性约束下，重新组织计算、数据流和硬件调度，尽可能减少不必要的计算、数据搬运和等待。减少 FLOPs 只是其中一种手段，并不保证实际加速。**

## Triton 与 CUDA C++ 的编译路径对比

以 NVIDIA GPU 为例，Triton 与 CUDA C++ 两条典型编译路径都可以经过 PTX，最终由目标架构后端生成机器指令（SASS）：

![Triton 与 CUDA C++ 编译路径对比](assets/triton-vs-cuda-compile-zh.png)

## 实例：1024 个数字的加法如何映射到线程层级？

假设我们要计算向量加法：

$$
C_i = A_i + B_i,\qquad i = 0,\ldots,1023.
$$

假设每个 Thread 负责计算一个元素，并且每个 Block 分配 256 个 Thread，那么整个执行结构会展开为 `Grid (4 Blocks) → Block 1 (8 Warps) → Warp 0 (32 Threads)`：

![1024 元素加法的 Grid、Block、Warp 与 Thread 映射结构](assets/grid-block-warp-thread-zh.png)

## 这些线程如何在真实 GPU 上运行？

这才是理解执行层级的关键。GPU 内部有许多 SM（Streaming Multiprocessor），可以把 SM 理解为具备计算单元、寄存器、Shared Memory 和 Warp Scheduler 的硬件执行单元。

![GPU 与多 SM 上 Block 和 Warp 的驻留执行示意](assets/gpu-sm-execution-zh.png)

GPU 执行 Kernel 时大致发生以下五件事：

1. Grid 中的 Block 被调度到可用 SM；
2. 一个 Block 在执行期间驻留在一个 SM 上；
3. SM 将 Block 内的 Thread 组织成 Warp；
4. Warp Scheduler 选择准备就绪的 Warp，向其发射指令；
5. 当某个 Warp 等待数据时，SM 可以调度其他就绪的 Warp，以隐藏延迟。
