---
title: "Why Is a Model's Thinking Time Limited by Fixed Depth?"
slug: "2026-09-13-fixed-depth-and-thinking-time"
date: "2026-09-13"
created: "2026-09-13 19:27:24"
updated: "2026-09-13 19:39:54"
category: "architecture"
lang: "en"
summary: "Examining why fixed Transformer depth caps per-token sequential compute, and how Chain-of-Thought turns next-token prediction itself into iterative computation over externalized token state."
---

A common claim about Transformers is:

> A Transformer's "thinking time" is limited by its fixed number of layers.

Here, "thinking time" does not mean wall-clock seconds—it means **how many rounds of sequential computation a model can perform before emitting an output.**

## 1. Fixed Layers Mean Fixed Per-Token Compute Depth

Suppose a Transformer has $L$ layers. To generate the next token, it runs through:

$$
h^{(0)} \rightarrow h^{(1)} \rightarrow \cdots \rightarrow h^{(L)} \rightarrow p(x_{t+1}).
$$

Whether the problem is trivial or deeply complex, before each next-token prediction the model undergoes the exact same fixed $L$ transformations.

Take a 100-layer Transformer:

- Answering `1 + 1`
- Solving a difficult math problem

Before emitting the next token, the network depth is still 100 layers in both cases. It cannot pause on a hard problem and decide: "Let me run another 500 layers to think a bit longer."

Therefore:

$$
\text{fixed network depth} \;\Longrightarrow\; \text{fixed internal compute depth per token}.
$$

What is constrained here is **sequential computation depth**, not total FLOPs.

## 2. Why Can't Attention Solve This Completely?

Attention is powerful because it lets one token read information from many other tokens within a single layer—it excels at **information routing**.

Yet some problems inherently require sequential state transitions:

$$
s_0 \rightarrow s_1 \rightarrow s_2 \rightarrow \cdots \rightarrow s_T,
$$

for example:

$$
s_{t+1}=f(s_t).
$$

If step $t+1$ depends on the result of step $t$, those steps cannot simply be parallelized away. This mirrors the fundamental distinction in parallel algorithms:

$$
\text{Work} \neq \text{Depth}.
$$

Increasing width increases how much work can happen simultaneously, but it cannot automatically eliminate sequential dependencies intrinsic to the problem.

## 3. How Does CoT "Work Around" This Limit?

The crucial point is:

> Chain-of-Thought (CoT) does not change next-token prediction.

The model still computes:

$$
p(x_{t+1}\mid x_{\le t}).
$$

What actually changes is that **instead of committing to the final answer right away, the model first generates intermediate computational states.**

Consider multiplying:

$$
123\times 47
$$

Answering directly looks like:

$$
\text{Question} \xrightarrow{L\text{ layers}} 5781.
$$

The model must commit to the final answer very early. With CoT, it can first generate:

$$
123\times 40=4920,
$$

which enters the context. On the next forward pass, the model reads it back and computes:

$$
123\times 7=861,
$$

and in the following round:

$$
4920+861=5781.
$$

Thus:

$$
\text{Question} \rightarrow s_1 \rightarrow s_2 \rightarrow s_3 \rightarrow \text{Answer}.
$$

With every intermediate token generated, the model gains another $L$-layer forward pass. CoT essentially exploits:

$$
\text{autoregressive generation} = \text{recurrent computation}.
$$

## 4. What CoT Really Does: Turning Tokens into Computational State

In ordinary text generation, tokens primarily serve as **communication**; in CoT, tokens also serve as **computational state**.

For example:

```text
123 × 40 = 4920
123 × 7 = 861
4920 + 861 = 5781
```

These tokens are not merely "explanations written for a human reader"—they are intermediate states that the model itself reads on subsequent forward passes.

CoT can therefore be viewed as:

> **CoT = next-token prediction used as iterative computation.**

Each generated token acts like one computational clock cycle:

$$
\text{context}_t \xrightarrow{L\text{ layers}} x_t,
$$

followed by:

$$
\text{context}_{t+1} = [\text{context}_t,x_t],
$$

entering the next cycle.

## 5. Isn't Direct Answering Also Next-Token Prediction?

Yes—and that is an important nuance.

Under the hood, both direct answering and CoT are completely identical: **next-token prediction**. The difference is not how the model is invoked, but **how many tokens are spent storing and advancing intermediate computation before the final answer is committed.**

Direct answer:

$$
Q \rightarrow A
$$

CoT:

$$
Q \rightarrow s_1 \rightarrow s_2 \rightarrow \cdots \rightarrow s_T \rightarrow A.
$$

So one should not loosely say:

$$
\text{Direct}=L,\qquad \text{CoT}=LT,
$$

since a direct answer can itself span multiple tokens. A sharper statement is: **CoT expands the sequential computation available before the final decision is made.**

## 6. CoT Is Not Equivalent to Making the Transformer Deeper

If an $L$-layer model generates $T$ reasoning tokens, it roughly gains $O(LT)$-level opportunities for sequential computation.

However, this is not strictly equivalent to an $LT$-layer Transformer. A genuinely deep network passes continuous hidden states all the way through:

$$
h_0\rightarrow h_1\rightarrow\cdots\rightarrow h_{LT}.
$$

CoT instead alternates through discrete symbols:

$$
h \rightarrow \text{token} \rightarrow h' \rightarrow \text{token} \rightarrow h'',
$$

introducing the information bottleneck:

$$
\text{hidden state} \longrightarrow \text{discrete token}
$$

A more accurate description of CoT is therefore:

> Wrapping an autoregressive recurrent loop around a fixed-depth Transformer.

## 7. What About Hidden Reasoning?

Early CoT displayed the entire reasoning chain directly:

```text
Let's think step by step...
...
Therefore, the answer is ...
```

making all intermediate steps visible to the user. Modern reasoning systems often separate:

$$
\text{reasoning} \quad\text{and}\quad \text{final answer}.
$$

Conceptually, this resembles:

```text
<think>
intermediate reasoning
</think>

<answer>
final answer
</answer>
```

or separating them into distinct system output channels. The mechanism is not the tags themselves, but rather that **reasoning tokens first act as computational state, and final tokens are generated conditioned on them.**

This allows patterns such as:

$$
\text{internal reasoning}=5000\text{ tokens}, \qquad \text{visible answer}=100\text{ tokens}.
$$

## 8. Takeaway

The fundamental limitation of a conventional fixed-depth Transformer is **a fixed internal compute depth before each token output**. CoT does not remove that per-token depth limit; instead, it bridges:

$$
\text{fixed per-token depth} \longrightarrow \text{variable cross-token computation time}.
$$

So **Depth $\times$ Autoregressive Time** jointly determines how much sequential computation the model can perform.

The single sentence worth remembering is:

> **CoT does not change next-token prediction; it turns next-token prediction itself into an iterative computation process—turning tokens into computational state.**

That is why the essence of test-time reasoning is not simply "generating more words," but **allowing the model to execute more effective sequential computation before committing to the final answer.**
