---
title: "The Gap Between Asymptotic Complexity and Actual FLOPs"
slug: "2026-08-28-complexity-and-flops-gap"
date: "2026-08-28"
created: "2026-08-28 11:51:20"
updated: "2026-08-28 14:57:55"
category: "systems"
lang: "en"
summary: "Comparing Newton–Schulz iterations in Muon against SVD to unpack the hierarchy from Big-O complexity and FLOP count to GEMM/Tensor Core throughput and arithmetic intensity."
---

While digging through several pre-LLM papers recently, I noticed an interesting pattern: the core ideas behind many so-called "new methods" today were already studied years ago. There are many reasons why they are only shining now, and one of the biggest is the gap between theoretical computational complexity and hardware-efficient computation. Take SVD (Singular Value Decomposition) as an example. It is a foundational analytical tool for many classical methods, yet its $O(mn^2)$ complexity made it widely criticized as impractical to invoke frequently in high-performance computing. As a result, even promising SVD-based methods were largely buried during the rapid rise of deep learning.

Now consider the Newton–Schulz (NS) iteration in Muon, which I am familiar with. Its goal is to approximate $(XX^\top)^{-1/2}X$, with the core step being the approximation of $(XX^\top)^{-1/2}$. The standard approach uses a polynomial approximation:

$$
(XX^\top)^{-1/2} \approx a I + b XX^\top + c (XX^\top)^2
$$

Through iteration, we obtain:

$$
X_{t+1} := \left[a I + b X_tX_t^\top + c (X_tX_t^\top)^2\right]X_t = aX_t + bX_tX_t^\top X_t + c(X_tX_t^\top)^2X_t \approx (X_tX_t^\top)^{-1/2}X_t
$$

In essence, this applies a polynomial mapping to the singular values:

$$
X_{t+1} = U(a\Sigma_t + b \Sigma_t^3 + c \Sigma_t^5) V^\top
$$

By choosing appropriate coefficients, we repeatedly compress the dynamic range of the singular values so that $\Sigma_t$ rapidly approaches $I$—or more precisely, concentrates its singular values into a narrow band around $1$. Classical NS aims for convergence to $1$, whereas the aggressive quintic coefficients used in Muon prioritize fast spectral compression within a small fixed number of steps.

Notice that every operation here is essentially matrix multiplication, which maps directly to GEMM on real hardware. Analyzing a typical 5-step NS iteration, without loss of generality assume $X\in \mathbb{R}^{m\times n}$ with $m \le n$.

In actual execution, we first compute $A=X_tX_t^\top$ in $O(m^2n)$, then $B=bA + cA^2$ in $O(m^3)$, and finally $X_{t+1}=a X_t + BX_t$ in $O(m^2n)$. One iteration therefore costs $O(2m^2n + m^3)$, and 5 iterations cost $O(10m^2n+5m^3)=O(m^2n)$. Thus, NS iteration has the exact same asymptotic complexity order as SVD. Why, then, do we say NS iteration is much faster?

To answer this, we have to look at actual FLOPs and hardware throughput.

## FLOPs vs. FLOP/s

- **FLOPs** (floating-point operations): the total number of floating-point operations performed.
- **FLOP/s** (floating-point operations per second): how many floating-point operations can be executed per second, i.e., computational throughput.

In a matrix multiplication such as $XX^\top$, computing each output entry requires $n$ multiplications and $n-1$ additions, or $2n-1$ floating-point operations. Across $m^2$ output elements, the total is roughly $2m^2n$ FLOPs.

More generally, multiplying an $(m\times k)$ matrix by a $(k\times n)$ matrix requires approximately $2mkn$ FLOPs.

An easily confused distinction is worth emphasizing: **FLOPs measure how much work must be done, whereas FLOP/s measure how fast that work can be executed.**

Accordingly, actual runtime does not simply obey $T \propto \mathrm{FLOPs}$; a better first-order relationship is

$$
T_{\mathrm{compute}} \approx \frac{\mathrm{FLOPs}}{\mathrm{achieved\ FLOP/s}}.
$$

This means an algorithm requiring more FLOPs can still finish in less wall-clock time if those FLOPs execute far more efficiently on hardware.

## GEMM and Tensor Cores

Returning to the NS iteration, let

$$
A=X_tX_t^\top,\qquad B=bA+cA^2,\qquad X_{t+1}=aX_t+BX_t,
$$

where the three dominant computations are

$$
X_tX_t^\top,\qquad A^2,\qquad BX_t.
$$

All three share one defining property: **every single one is a matrix multiplication.**

In high-performance computing, general matrix multiplication is referred to as GEMM (General Matrix-Matrix Multiplication).

GEMM happens to be one of the workloads modern GPUs execute best. On NVIDIA GPUs, large matrix multiplications are tiled into many small matrix multiply-accumulate operations and dispatched to dedicated Tensor Cores.

Tensor Cores do not change the mathematical complexity of matrix multiplication: $(m\times k)(k\times n)$ still requires roughly $2mkn$ FLOPs. What they change is how many FLOPs can be executed per unit time—namely, FLOP/s.

That is why matrix multiplications in Tensor-Core-friendly lower-precision formats such as BF16, FP16, and TF32 achieve extraordinarily high throughput.

Put differently: **Tensor Cores do not reduce how much we compute; they make those computations much cheaper.**

## Why Is SVD Different?

Now look back at SVD. Of course SVD also uses matrix multiplications, and modern numerical linear algebra libraries work hard to structure as much of it as possible into efficient GEMMs. The issue is that SVD is **not only GEMM**. A typical SVD implementation also involves bidiagonalization, Householder transformations, QR iterations, reductions, and norm evaluations.

Compared with highly regular GEMMs, these operations introduce tighter data dependencies, synchronization barriers, and irregular memory access patterns, making it much harder to saturate the high throughput of Tensor Cores.

Thus, even though both algorithms may share an asymptotic complexity of $O(m^2n)$, they execute very different hardware workloads:

$$
\mathrm{NS}: \qquad \mathrm{GEMM} \rightarrow \mathrm{GEMM} \rightarrow \mathrm{GEMM},
$$

whereas SVD looks closer to

$$
\mathrm{SVD}: \qquad \mathrm{GEMM} + \mathrm{reduction} + \mathrm{Householder} + \mathrm{QR} +\cdots.
$$

Consequently, even when

$$
\mathrm{FLOPs}_{\mathrm{NS}} \ge \mathrm{FLOPs}_{\mathrm{SVD}},
$$

it is completely possible to observe

$$
T_{\mathrm{NS}} < T_{\mathrm{SVD}}.
$$

What ultimately governs runtime is not FLOPs alone, but **the form in which those FLOPs map onto hardware**.

## One More Quantity: Arithmetic Intensity

We can push this one step further. When a GPU executes a kernel, it does not only compute—it must also continuously load and store data from device memory.

Whether an operation suits a GPU therefore also depends on: **for each byte moved from memory, how much computation can we perform?**

This is captured by **arithmetic intensity**:

$$
I= \frac{\mathrm{FLOPs}}{\mathrm{Bytes\ moved}}.
$$

A hallmark of matrix multiplication is high data reuse.

In

$$
C=AB,
$$

each element of $A$ participates in computing many elements of $C$, and likewise for $B$. A single memory fetch therefore supports a large number of floating-point operations.

This gives GEMM a high arithmetic intensity, making it naturally **compute-bound**—limited primarily by GPU compute throughput rather than memory bandwidth.

By contrast, most element-wise operations perform only a handful of operations per loaded element, making them **memory-bound**.

A rough yet very useful performance model is

$$
T \approx \max \left( \frac{\mathrm{FLOPs}}{\mathrm{compute\ throughput}}, \frac{\mathrm{memory\ traffic}}{\mathrm{memory\ bandwidth}} \right).
$$

This is already the core intuition of the classic Roofline Model.

## From Asymptotic Complexity to Real-World Speed

Returning to the original question: why does practical training prefer NS over SVD despite their comparable asymptotic complexity? The answer is not simply that "NS has lower computational complexity"—in fact, that statement is often false.

A more accurate explanation is:

> **NS turns approximate polar decomposition into a small sequence of regular GEMMs. Even when its FLOP count is no lower, those FLOPs align cleanly with modern GPUs and Tensor Cores, achieving far higher real hardware throughput than general numerical linear algebra routines.**

We should therefore distinguish at least four distinct layers:

$$
\text{Big-O complexity} \rightarrow \text{FLOP count} \rightarrow \text{hardware efficiency} \rightarrow \text{wall-clock time}
$$

- **Big-O** tells us how computation scales with problem size;
- **FLOPs** tell us how many floating-point operations are actually required;
- **Hardware efficiency** tells us how effectively those operations utilize the hardware;
- **Wall-clock time** is what finally tells us **how fast the algorithm actually runs**.

This also connects to a realization I have increasingly come to appreciate: **theory tells us what we ought to compute; hardware determines how we should best compute it.** Many ideas that fell quiet in the past for being "computationally expensive" did not necessarily lose their mathematical value—sometimes the hardware of that era simply lacked a sufficiently cheap way to realize them.

Once hardware, numerical formats, and computational primitives evolve, mathematical ideas from a decade ago can resurface in new forms and return to the mainstream.

(So when can academic archaeology get a top-venue paper accepted? Still hoping!)
