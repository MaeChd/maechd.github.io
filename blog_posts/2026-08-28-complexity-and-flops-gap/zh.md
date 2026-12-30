---
title: "计算复杂度与实际 FLOPs 的 Gap"
slug: "2026-08-28-complexity-and-flops-gap"
date: "2026-08-28"
created: "2026-08-28 11:51:20"
updated: "2026-08-28 14:57:55"
category: "systems"
lang: "zh"
summary: "从 Muon 中的 Newton–Schulz 迭代与 SVD 对比出发，理解 Big-O 复杂度、FLOPs、GEMM/Tensor Core 吞吐与 Arithmetic Intensity 之间的层次差异。"
---

笔者最近考古几篇前 LLM 时代的文章，发现一个有意思的点：很多当前所谓“新方法”，最核心的点其实在几年前就已经被人研究过，但是之所以到如今才大放异彩，原因颇多，但其中一个必然是硬件导致的高效计算与理论计算之间产生的 gap。举一个例子：SVD 分解。它是很多经典方法分析的一个工具，但因为计算复杂度是 $O(mn^2)$，导致很多人诟病在高性能计算中几乎无法频繁使用，因此即便有基于 SVD 分解的方法，它也在 deep learning 的飞速发展中被淹没了。

接着举笔者熟悉的 Muon 中的 NS 迭代，它的作用是近似计算 $(XX^\top)^{-1/2}X$，其核心在于近似计算 $(XX^\top)^{-1/2}$，惯用办法就是采用多项式拟合，即

$$
(XX^\top)^{-1/2} \approx a I + b XX^\top + c (XX^\top)^2
$$

那么我们就可以通过迭代法的办法得到：

$$
X_{t+1} := \left[a I + b X_tX_t^\top + c (X_tX_t^\top)^2\right]X_t = aX_t + bX_tX_t^\top X_t + c(X_tX_t^\top)^2X_t \approx (X_tX_t^\top)^{-1/2}X_t
$$

这本质上是在做奇异值的多项式拟合，即：

$$
X_{t+1} = U(a\Sigma_t + b \Sigma_t^3 + c \Sigma_t^5) V^\top
$$

通过选择合适的系数，可以反复压缩奇异值的动态范围，使 $\Sigma_t$ 快速接近 $I$，或者更准确地说，使其奇异值集中到 $1$ 附近的窄区间。经典 NS 追求收敛至 $1$，而 Muon 使用的 aggressive quintic 系数更强调有限步内的快速谱压缩。

那么可以看到这里面本质上都是在做矩阵乘法，在实际的硬件计算中均为 GEMM。接着按照一般 NS 迭代的 5 步分析，整个计算复杂度是这样的：不失一般性，我们假设 $X\in \mathbb{R}^{m\times n}$ 且 $m \le n$。

实际计算中，我们先算 $A=X_tX_t^\top : O(m^2n)$，然后算 $B=bA + cA^2: O(m^3)$，最后 $X_{t+1}=a X_t + BX_t: O(m^2n)$，因此一步迭代的计算复杂度是 $O(2m^2n + m^3)$，5 步迭代的计算复杂度是 $O(10m^2n+5m^3)=O(m^2n)$。因此 NS 迭代的计算复杂度与 SVD 分解其实是同阶的，但是为什么我们说 NS 迭代更快呢？

这就要考虑实际的 FLOPs 计算了。

## FLOPs 与 FLOP/s

- **FLOPs**：floating-point operations，表示“总共做了多少次浮点运算”。
- **FLOP/s**：floating-point operations per second，表示“每秒能做多少次浮点运算”，也就是计算吞吐率。

在矩阵乘法中，例如 $XX^\top$，本质上为了计算一个元素做了 $n$ 次乘法和 $n-1$ 次加法。因此每个元素做了 $2n-1$ 次浮点运算，一共有 $m^2$ 个元素，因此 FLOPs 大约是 $2m^2n$。

也就是说，$(m\times k)(k\times n)$ 的矩阵乘法浮点计算次数大约是 $2mkn$。

这里需要强调一个容易混淆的问题：**FLOPs 描述的是“需要算多少”，而 FLOP/s 描述的是“这些计算能以多快的速度被执行”。**

因此实际运行时间并不简单满足 $T\propto \mathrm{FLOPs}$，更合理的粗略关系是

$$
T_{\mathrm{compute}} \approx \frac{\mathrm{FLOPs}}{\mathrm{achieved\ FLOP/s}}.
$$

这意味着，一个算法即使需要更多 FLOPs，只要这些 FLOPs 能够被硬件更高效地执行，最终的 wall-clock time 反而可能更短。

## GEMM 与 Tensor Core

这就回到了 NS 迭代。令

$$
A=X_tX_t^\top,\qquad B=bA+cA^2,\qquad X_{t+1}=aX_t+BX_t,
$$

其中最主要的三次计算分别是

$$
X_tX_t^\top,\qquad A^2,\qquad BX_t.
$$

它们有一个共同特点：**全部都是矩阵乘法**。

在高性能计算中，这类一般矩阵乘法通常被称为 GEMM，即 General Matrix-Matrix Multiplication。

而 GEMM 恰好是现代 GPU 最擅长的计算之一。以 NVIDIA GPU 为例，大规模矩阵乘法可以被拆成大量小规模 matrix multiply-accumulate，并交给专门的 Tensor Core 执行。

因此 Tensor Core 并没有改变矩阵乘法的数学复杂度：$(m\times k)(k\times n)$ 依然需要大约 $2mkn$ FLOPs。它改变的是另一件事：单位时间内可以执行多少 FLOPs，也就是 FLOP/s。

这也是为什么在 BF16、FP16、TF32 等适合 Tensor Core 的低精度格式下，矩阵乘法能够获得极高的实际吞吐。

换句话说：**Tensor Core 没有让我们少算，而是让这些计算变便宜了。**

## 为什么 SVD 不一样？

这时候再回头看 SVD。SVD 当然也会使用矩阵乘法，而且现代数值线性代数库也会尽可能把其中的计算组织成高效的 GEMM。但问题在于，SVD **并不只有 GEMM**。一个典型的 SVD 实现还可能包含 bidiagonalization、Householder transformation、QR iteration、reduction、norm 等操作。

与高度规则的 GEMM 相比，这些计算通常存在更强的数据依赖、同步以及内存访问开销，也没有那么容易充分利用 Tensor Core 的高吞吐能力。

所以两种算法虽然在渐近复杂度上可能都是 $O(m^2n)$，但它们实际执行的是两种非常不同的 workload：

$$
\mathrm{NS}: \qquad \mathrm{GEMM} \rightarrow \mathrm{GEMM} \rightarrow \mathrm{GEMM},
$$

而 SVD 更接近

$$
\mathrm{SVD}: \qquad \mathrm{GEMM} + \mathrm{reduction} + \mathrm{Householder} + \mathrm{QR} +\cdots.
$$

因此，即使

$$
\mathrm{FLOPs}_{\mathrm{NS}} \ge \mathrm{FLOPs}_{\mathrm{SVD}},
$$

也完全可能出现

$$
T_{\mathrm{NS}} < T_{\mathrm{SVD}}.
$$

真正决定运行时间的并不是 FLOPs 一个量，而是这些 FLOPs **以什么形式映射到硬件上**。

## 还差一个量：Arithmetic Intensity

这里还可以再往前一步。GPU 执行计算时，不只有“算”这个过程，还需要不断从显存中读取数据。

因此一个计算是否适合 GPU，还取决于：**读一次数据之后，能够做多少计算？**

一个常用的量是 arithmetic intensity：

$$
I= \frac{\mathrm{FLOPs}}{\mathrm{Bytes\ moved}}.
$$

矩阵乘法的一个重要特点，就是数据复用率很高。

例如在

$$
C=AB
$$

中，$A$ 中的一个元素通常会参与多个输出元素的计算，$B$ 中的元素也是如此。因此一次数据读取可以对应大量浮点运算。

这使得 GEMM 往往具有较高的 arithmetic intensity，更容易成为 **compute-bound** 的任务，即主要受 GPU 算力限制，而不是显存带宽限制。

与之相反，大量 element-wise 操作往往每读取一个数据只进行很少几次运算，因此更容易成为 **memory-bound** 的任务。

一个非常粗糙但有用的模型是

$$
T \approx \max \left( \frac{\mathrm{FLOPs}}{\mathrm{compute\ throughput}}, \frac{\mathrm{memory\ traffic}}{\mathrm{memory\ bandwidth}} \right).
$$

这实际上已经开始进入经典 Roofline Model 的思想。

## 从复杂度到真实计算

所以再回到最开始的问题：为什么 NS 与 SVD 明明具有相近的渐近计算复杂度，实际训练中却更偏爱 NS？答案并不是简单的“NS 的计算复杂度更低”。事实上，这句话很多时候并不成立。

更准确的说法是：

> **NS 将 polar decomposition 的近似计算转化成了少量规则的 GEMM。即使其 FLOP count 并不更低，这些 FLOPs 却非常适合现代 GPU 和 Tensor Core，因此能够获得远高于一般数值线性代数操作的实际硬件吞吐。**

所以我们至少需要区分四个不同层面的概念：

$$
\text{Big-O complexity} \rightarrow \text{FLOP count} \rightarrow \text{hardware efficiency} \rightarrow \text{wall-clock time}
$$

- Big-O 告诉我们计算量如何随着问题规模增长；
- FLOPs 告诉我们实际需要进行多少浮点运算；
- hardware efficiency 告诉我们这些运算能够多充分地利用硬件；
- 最终的 wall-clock time 才告诉我们：**这个算法实际上跑得有多快。**

这也是笔者最近逐渐意识到的一点：**理论告诉我们应该算什么，硬件决定我们最好怎样算**。很多过去因为“计算昂贵”而沉寂的方法，并不一定是数学思想本身失去了价值。有时只是当年的硬件还没有找到一种足够便宜的方式去实现它。

而当硬件、数值表示和计算 primitive 发生变化后，一些十年前就已经存在的数学思想，也完全可能以新的形式重新成为主流。

（所以什么时候学术考古可以发一篇 A，期待 ing）
