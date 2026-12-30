---
title: "KV Cache 是怎么来的？"
slug: "2026-09-14-how-kv-cache-works"
date: "2026-09-14"
created: "2026-09-14 21:58:19"
updated: "2026-09-14 22:08:55"
category: "architecture"
lang: "zh"
summary: "从 causal self-attention 的计算流出发，厘清为什么自回归推理缓存的是 K、V 而不是 Q 或 QK^T，以及 KV Cache 显存规模与 Looped Transformer 的联系。"
---

KV Cache 是大模型自回归推理中最核心的优化之一。理解它之前，先要把 causal self-attention 的计算过程想清楚。

假设当前已经有序列：

$$
x_1,x_2,\ldots,x_t.
$$

在某一层 attention 中，每个 token 都会生成：

$$
q_i=W_Qh_i,\qquad k_i=W_Kh_i,\qquad v_i=W_Vh_i.
$$

对于第 $i$ 个 token，它的 attention 输出为：

$$
o_i = \sum_{j\le i}\alpha_{ij}v_j,
$$

其中：

$$
\alpha_{ij} = \operatorname{softmax}_j \left( \frac{q_i^\top k_j}{\sqrt d} \right).
$$

Causal mask 保证 $j>i$ 的位置无法被访问，因此第 $i$ 个 token 只能读取当前位置及其之前的信息。可以把这个过程理解为：

$$
q_i=\text{当前 token 想找什么},\qquad k_j=\text{历史 token 的索引},\qquad v_j=\text{历史 token 真正携带的信息}.
$$

所以 $q_i^\top k_j$ 决定第 $i$ 个 token 应该从第 $j$ 个 token 读取多少信息，而 $v_j$ 决定真正读取到什么。

## 1. 为什么需要缓存历史 KV？

考虑自回归生成。假设已经生成 $x_1,x_2,x_3$，现在准备生成 $x_4$。

对于 $x_4$，模型会新计算 $q_4,k_4,v_4$。然后 $q_4$ 需要访问 $k_1,k_2,k_3,k_4$，并使用 $v_1,v_2,v_3,v_4$，也就是：

$$
o_4 = \operatorname{softmax} \left( \frac{[q_4^\top k_1,\, q_4^\top k_2,\, q_4^\top k_3,\, q_4^\top k_4]}{\sqrt{d}} \right) \begin{bmatrix} v_1\\ v_2\\ v_3\\ v_4 \end{bmatrix}.
$$

下一步生成 $x_5$ 时，$q_5$ 又需要访问 $k_1,k_2,k_3,k_4,k_5$ 以及 $v_1,v_2,v_3,v_4,v_5$。可以发现，$k_1,k_2,k_3,\ldots$ 和 $v_1,v_2,v_3,\ldots$ 会被之后每一个新 token 反复使用，而这些历史 token 的 $K,V$ 在第一次计算完成以后不会再变化。

因此最自然的做法就是：**历史 $K,V$ 算一次，然后保存下来。** 这就是 KV Cache。

## 2. 为什么是 KV Cache，而不是 Q Cache？

关键在于 $Q,K,V$ 的生命周期不同。

对于历史 token $x_j$，它的 $q_j$ 只在生成自己的 attention 输出 $o_j$ 时使用一次；后续生成 $x_{j+1},x_{j+2},\ldots$ 时，都不会再使用 $q_j$。因此 **$Q$ 是瞬时变量**。

但 $k_j,v_j$ 会被未来所有 query $q_{j+1},q_{j+2},\ldots$ 不断访问。所以 **$K,V$ 是持久化状态**。

这就是为什么缓存的是 KV，而不是 Q。

## 3. 为什么不是缓存 $QK^\top$？

另一个自然的问题是：既然 attention 要计算 $QK^\top$，为什么不直接缓存过去算好的 attention score？

原因是每一个新 token 都会产生新的 query。例如生成 $x_4$ 时需要 $q_4^\top k_1$，生成 $x_5$ 时需要 $q_5^\top k_1$，而 $q_4\neq q_5$，所以之前计算的 $q_4^\top k_1$ 无法用于 $q_5^\top k_1$。

因此每一个新 query 到来以后，仍然必须重新计算 $q_iK_{1:i}^\top$。KV Cache 并没有省掉这部分计算，它省掉的是**重新计算历史 token 的 $K,V$**，以及更重要的——重新把所有历史 token 经过前面的网络层计算一遍。

## 4. KV Cache 实际保存了什么？

假设当前已经生成到第 $t$ 个 token。对于某一层 attention，cache 中保存：

$$
K_{\text{cache}} = [k_1,k_2,\ldots,k_t],\qquad V_{\text{cache}} = [v_1,v_2,\ldots,v_t].
$$

第 $t+1$ 个 token 到来以后，只需要计算 $q_{t+1},k_{t+1},v_{t+1}$。然后 $q_{t+1}$ 查询 $[K_{\text{cache}};k_{t+1}]$，再读取 $[V_{\text{cache}};v_{t+1}]$。计算结束后，$q_{t+1}$ 可以直接丢弃，而 $k_{t+1},v_{t+1}$ 会追加进入 cache，留给未来 token 使用。

因此可以把整个 decode 过程写成：

$$
\mathcal C_t=(K_{1:t},V_{1:t}),
$$

然后：

$$
\mathcal C_t \rightarrow q_{t+1} \rightarrow o_{t+1} \rightarrow \mathcal C_{t+1}.
$$

KV Cache 本质上就是 autoregressive decoding 的历史状态。

## 5. 为什么 KV Cache 会很大？

因为每一层 Transformer 都有自己的 $W_K^{(l)},W_V^{(l)}$，所以同一个 token $x_i$ 在不同 layer 中会产生不同的 $k_i^{(1)},v_i^{(1)},k_i^{(2)},v_i^{(2)},\ldots,k_i^{(L)},v_i^{(L)}$。

因此 cache 不仅随着 sequence length $T$ 增长，还随着 layer 数量 $L$ 增长。对于 GQA 模型，KV Cache 大致为：

$$
K,V \in \mathbb{R}^{L\times T\times H_{KV}\times d_h}.
$$

显存复杂度因此约为：

$$
M_{\text{KV}} = 2 \times L \times T \times H_{KV} \times d_h \times \text{bytes},
$$

其中前面的 $2$ 来自 $K$ 和 $V$ 两份张量。最粗略地看：

$$
M_{\text{KV}}\propto L\times T.
$$

## 6. 最核心的心智模型

KV Cache 和 causal mask 是两件不同的事情。

- **Causal mask** 解决的是：token $i$ 能读取哪些历史 token；
- **KV Cache** 解决的是：这些历史 token 的 $K,V$ 不要重复计算。

因此 KV Cache 最简单的理解是：

> **KV Cache = 历史 token 留给未来 token 的 attention memory**（其中 $K$ 是索引，$V$ 是内容）。

每一个新的 query 都需要重新访问这份历史 memory。这也自然引出一个更有意思的问题：

> 如果模型存在 recurrent depth / loop，那么同一个历史 token 在不同 loop 中产生的多份 KV，真的都必须保存吗？

这正是 Looped Transformer 能否进一步降低 KV Cache 的核心问题。
