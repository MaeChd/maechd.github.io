---
title: "Where Does KV Cache Come From?"
slug: "2026-09-14-how-kv-cache-works"
date: "2026-09-14"
created: "2026-09-14 21:58:19"
updated: "2026-09-14 22:08:55"
category: "architecture"
lang: "en"
summary: "Walking through causal self-attention in autoregressive decoding to explain why we cache K and V rather than Q or QK^T, why KV memory scales as L × T, and how this connects to Looped Transformers."
---

KV Cache is one of the most fundamental optimizations in autoregressive LLM inference. To understand where it comes from, we first need to trace causal self-attention clearly.

Suppose we already have a token sequence:

$$
x_1,x_2,\ldots,x_t.
$$

In a given attention layer, each token projects its hidden state into:

$$
q_i=W_Qh_i,\qquad k_i=W_Kh_i,\qquad v_i=W_Vh_i.
$$

For token $i$, the attention output is:

$$
o_i = \sum_{j\le i}\alpha_{ij}v_j,
$$

where

$$
\alpha_{ij} = \operatorname{softmax}_j \left( \frac{q_i^\top k_j}{\sqrt d} \right).
$$

The causal mask forbids attending to positions $j > i$, so token $i$ can only read from itself and preceding tokens. Intuitively:

$$
q_i=\text{what token }i\text{ is looking for},\qquad k_j=\text{index of past token }j,\qquad v_j=\text{payload carried by past token }j.
$$

Thus $q_i^\top k_j$ determines how much information token $i$ reads from token $j$, while $v_j$ determines what information is actually retrieved.

## 1. Why Cache Historical K and V?

Consider autoregressive decoding. Suppose we have already generated $x_1,x_2,x_3$ and are now generating $x_4$.

For $x_4$, the model computes new vectors $q_4,k_4,v_4$. Then $q_4$ attends over $k_1,k_2,k_3,k_4$ and aggregates $v_1,v_2,v_3,v_4$:

$$
o_4 = \operatorname{softmax} \left( \frac{[q_4^\top k_1,\, q_4^\top k_2,\, q_4^\top k_3,\, q_4^\top k_4]}{\sqrt{d}} \right) \begin{bmatrix} v_1\\ v_2\\ v_3\\ v_4 \end{bmatrix}.
$$

At the next step, generating $x_5$, $q_5$ again needs $k_1,k_2,k_3,k_4,k_5$ and $v_1,v_2,v_3,v_4,v_5$. Notice that $k_1,k_2,k_3,\ldots$ and $v_1,v_2,v_3,\ldots$ are reused by every future token—and once computed for a past token, they never change.

The most natural optimization is therefore to **compute past $K,V$ once and store them**—that is KV Cache.

## 2. Why KV Cache, Not Q Cache?

The key difference is the lifetime of $Q$, $K$, and $V$.

For any past token $x_j$, its query $q_j$ is used exactly once—when computing its own attention output $o_j$. Future steps $x_{j+1},x_{j+2},\ldots$ never touch $q_j$ again, so **$Q$ is transient**.

By contrast, $k_j$ and $v_j$ are queried repeatedly by every future query $q_{j+1},q_{j+2},\ldots$, so **$K,V$ are persistent state**.

That is why we cache $K$ and $V$, not $Q$.

## 3. Why Not Cache $QK^\top$?

Another natural question: since attention computes $QK^\top$, why not cache past attention scores directly?

Because every new token brings a brand-new query. Generating $x_4$ requires $q_4^\top k_1$; generating $x_5$ requires $q_5^\top k_1$. Since $q_4 \neq q_5$, the score $q_4^\top k_1$ cannot be reused for $q_5^\top k_1$.

Each incoming query must still compute $q_iK_{1:i}^\top$ afresh. KV Cache does not eliminate that dot product; what it eliminates is **recomputing $K,V$ for all past tokens**—and, even more importantly, passing all previous tokens through every preceding Transformer layer all over again.

## 4. What Does KV Cache Actually Store?

Suppose decoding has reached token $t$. At a given layer, the cache stores:

$$
K_{\text{cache}} = [k_1,k_2,\ldots,k_t],\qquad V_{\text{cache}} = [v_1,v_2,\ldots,v_t].
$$

When token $t+1$ arrives, we compute only $q_{t+1},k_{t+1},v_{t+1}$. Then $q_{t+1}$ queries $[K_{\text{cache}};k_{t+1}]$ and reads from $[V_{\text{cache}};v_{t+1}]$. Afterward, $q_{t+1}$ is discarded, while $k_{t+1},v_{t+1}$ are appended to the cache for all subsequent tokens.

We can write the decoding state compactly as:

$$
\mathcal C_t=(K_{1:t},V_{1:t}),
$$

with the step transition:

$$
\mathcal C_t \rightarrow q_{t+1} \rightarrow o_{t+1} \rightarrow \mathcal C_{t+1}.
$$

At heart, KV Cache is the recurrent historical state of autoregressive decoding.

## 5. Why Does KV Cache Grow So Large?

Because every Transformer layer has its own projection matrices $W_K^{(l)},W_V^{(l)}$, a single token $x_i$ produces distinct key-value pairs $k_i^{(1)},v_i^{(1)},k_i^{(2)},v_i^{(2)},\ldots,k_i^{(L)},v_i^{(L)}$ across all $L$ layers.

Cache memory therefore grows with both sequence length $T$ and layer count $L$. For a GQA model, the cached tensors have shape:

$$
K,V \in \mathbb{R}^{L\times T\times H_{KV}\times d_h},
$$

giving total memory:

$$
M_{\text{KV}} = 2 \times L \times T \times H_{KV} \times d_h \times \text{bytes},
$$

where the factor of $2$ accounts for both $K$ and $V$. At a rough level:

$$
M_{\text{KV}}\propto L\times T.
$$

## 6. Core Mental Model

KV Cache and causal masking solve two distinct problems:

- **Causal masking** answers: which past tokens is token $i$ allowed to read?
- **KV Cache** answers: avoid recomputing $K,V$ for those past tokens.

The simplest mental model is:

> **KV Cache = attention memory left by past tokens for future tokens** (where $K$ serves as the index and $V$ carries the content).

Every new query revisits this historical memory. And this naturally raises a deeper architectural question:

> If a model uses recurrent depth (looping), must we really keep separate KV copies for the same historical token across every loop iteration?

That is precisely the central question behind whether Looped Transformers can substantially compress KV Cache.
