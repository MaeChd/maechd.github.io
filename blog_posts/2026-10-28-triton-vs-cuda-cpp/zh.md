---
title: "Triton 与 CUDA C++ 的核心区别"
slug: "2026-10-28-triton-vs-cuda-cpp"
date: "2026-10-28"
created: "2026-10-28 14:34:25"
updated: "2026-10-28 14:37:38"
category: "systems"
lang: "zh"
summary: "系统对比 Triton 与 CUDA C++ 在抽象层级、线程映射与硬件控制上的差异，并沿着数据、执行与硬件三层粒度用 4096×4096 矩阵乘法厘清 Tile 的核心作用。"
---

## 1. Triton 与 CUDA C++ 的核心区别

| 维度 | Triton | CUDA C++ |
| --- | --- | --- |
| 编程语言 | Python + Triton DSL | C++ + CUDA 扩展 |
| 编程抽象 | Block / Tile 级 | Thread / Warp / Block 级 |
| 线程映射 | 大部分交给编译器 | 可显式组织线程及协作 |
| 寄存器管理 | 编译器主导 | 可通过代码与编译选项更细致地影响 |
| Shared Memory | 高层抽象与编译器管理，也支持显式控制 | 可直接控制分配、布局与同步 |
| Warp 协作 | 主要通过高层操作及布局抽象 | 可使用 Warp Intrinsics |
| 硬件专用指令 | 受 Triton 后端支持范围限制 | 可使用硬件及工具链支持的低级接口 |
| 开发与迭代 | 通常更快 | 通常需要更多工程工作 |
| 调试复杂度 | 相对较低 | 相对较高 |
| 性能上限 | 简单算子常常已经很高 | 复杂硬件优化通常具有更大的可控空间 |
| 跨设备迁移 | 依赖 Triton 后端 | 依赖 CUDA 兼容工具链和目标架构 |

## 2. 三种层级：从大到小

在 GPU / PPU 编程中，编程抽象从大到小可以沿着三个维度理解：**数据粒度、并行执行粒度、硬件粒度**。它们相互对应，但不是完全相同的层级。

![数据、执行与硬件三种层级示意图](assets/three-hierarchies-zh.png)

其中最重要的两条链是：

$$
\underbrace{\text{Tensor} \rightarrow \text{Tile} \rightarrow \text{Vector} \rightarrow \text{Element}}_{\text{操作什么数据}}
$$

$$
\underbrace{\text{Grid} \rightarrow \text{Block} \rightarrow \text{Warp} \rightarrow \text{Thread}}_{\text{谁来执行计算}}
$$

**Triton 主要以 Tile 作为编程对象，CUDA C++ 传统上主要以 Thread 作为编程对象。** 但 CUDA C++ 同样能显式组织 Tile，现代 Triton 也能控制部分更细的执行布局。

## 3. 用一个矩阵乘法理解这些层级

假设要计算：

$$
C=AB,\qquad A,B\in\mathbb{R}^{4096\times 4096}.
$$

可以按下面的方式划分数据层级：

| 层级 | 具体例子 | 含义 |
| --- | --- | --- |
| Tensor | $4096\times 4096$ | 完整矩阵 |
| Tile | $128\times 64$ | 一次处理的输出矩阵块 |
| Subtile | $32\times 32$ | Tile 内进一步划分的矩阵块 |
| Vector | 4 或 8 个元素 | 一组连续或逻辑组织的数据 |
| Element | 一个 FP32 | 单个标量值 |

假设使用 CUDA C++，还可以为每个输出 Tile 分配一个 Thread Block：

- **一个 Grid**：共 $32\times 64=2048$ 个 Block；
- **一个 Block**：例如 256 个 Thread；
- **一个 Warp**：NVIDIA CUDA 中固定为 32 个 Thread，因此每个 Block 有 8 个 Warp；
- **一个 Thread**：负责部分数据的加载、计算和写回，可能操作多个 Element。

> 注：这里的 Warp 32 线程是 NVIDIA CUDA 的规定，不能在尚未核实 SDK 的情况下假定平头哥 PPU 使用完全相同的物理执行宽度。

如果目标是学习 DeepGEMM、FuseMuon 和 PPU Kernel 优化，最关键的是理解三个概念之间的关系：

$$
\text{Tile（数据怎么切）} \longrightarrow \text{Warp/Thread（谁来计算）} \longrightarrow \text{Memory（数据放在哪里）}
$$

例如同样一个 $128\times 64$ Tile：

- 可以使用不同数量的 Warp 处理；
- 可以让不同 Thread 负责不同的子块；
- 可以将中间数据放在 Shared Memory 或 Register；
- 可以调整访存顺序，增加数据复用并减少内存访问。

这些不同的映射策略可能实现完全相同的数学计算，却获得截然不同的执行速度。因此，**Tile 是连接高层数学运算与底层硬件执行的关键抽象**，而 CUDA C++ 相比传统 Triton 编程方式的主要价值，就是允许开发者更细致地控制这种映射。
