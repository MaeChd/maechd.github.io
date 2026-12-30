---
title: "为什么说模型的思考时间会被固定层数限制？"
slug: "2026-09-13-fixed-depth-and-thinking-time"
date: "2026-09-13"
created: "2026-09-13 19:27:24"
updated: "2026-09-13 19:39:54"
category: "architecture"
lang: "zh"
summary: "从固定层数带来的单 token 串行计算深度上限出发，理解为什么 CoT 没有改变 next-token prediction，而是把 token 变成了迭代计算的中间状态。"
---

一个常见说法是：

> Transformer 的“思考时间”会受到固定层数的限制。

这里的“思考时间”并不是现实中的秒数，而是：**一次输出之前，模型能够进行多少轮串行计算。**

## 1. 固定层数意味着固定的单步计算深度

假设一个 Transformer 有 $L$ 层。

在生成下一个 token 时，它经历：

$$
h^{(0)} \rightarrow h^{(1)} \rightarrow \cdots \rightarrow h^{(L)} \rightarrow p(x_{t+1}).
$$

因此无论问题简单还是困难，在一次 next-token prediction 之前，模型都只能经过固定的 $L$ 轮 transformation。

例如一个 100 层 Transformer：

- 回答 `1+1`
- 做一道复杂数学题

在生成下一个 token 前，网络深度都还是 100 层。它不能因为问题困难就临时说：“我再多跑 500 层想一会儿。”

因此：

$$
\text{fixed network depth} \;\Longrightarrow\; \text{fixed internal compute depth per token}.
$$

这里真正被限制的是 **sequential computation depth**，而不是总 FLOPs。

## 2. 为什么 Attention 不能完全解决这个问题？

Attention 很强，因为它允许一个 token 在一层内读取很多其他 token 的信息，因此它特别擅长 **information routing**。

但有些问题天然需要串行状态转移：

$$
s_0 \rightarrow s_1 \rightarrow s_2 \rightarrow \cdots \rightarrow s_T,
$$

例如：

$$
s_{t+1}=f(s_t).
$$

如果第 $t+1$ 步必须依赖第 $t$ 步的计算结果，那么这些步骤不能简单全部并行化。这和并行算法中的区别类似：

$$
\text{Work} \neq \text{Depth}.
$$

增加 width 可以增加同时进行的计算量，但不能自动消除问题本身要求的串行依赖。

## 3. CoT 是怎么“绕过”这个限制的？

关键点是：

> CoT 并没有改变 next-token prediction。

它仍然是：

$$
p(x_{t+1}\mid x_{\le t}).
$$

真正发生变化的是：**模型不急着生成最终答案，而是先生成中间计算状态。**

例如计算：

$$
123\times 47
$$

直接回答可能相当于：

$$
\text{Question} \xrightarrow{L\text{ layers}} 5781.
$$

模型必须很早就确定最终结果。而 CoT 可以先生成：

$$
123\times 40=4920,
$$

然后这个结果进入 context。下一次 forward 又可以读取它，再计算：

$$
123\times 7=861.
$$

下一轮再：

$$
4920+861=5781.
$$

因此：

$$
\text{Question} \rightarrow s_1 \rightarrow s_2 \rightarrow s_3 \rightarrow \text{Answer}.
$$

每生成一个新的中间 token，模型就获得一次新的 $L$-layer forward。所以 CoT 本质上利用了：

$$
\text{autoregressive generation} = \text{recurrent computation}.
$$

## 4. CoT 的真正作用：把 Token 变成计算状态

普通语言生成中，token 主要承担 **communication**；而在 CoT 中，token 还承担 **computational state**。

例如：

```text
123 × 40 = 4920
123 × 7 = 861
4920 + 861 = 5781
```

这些文字不只是“解释给人听”，它们还是模型下一步计算可以读取的中间状态。

因此可以把 CoT 理解成：

> **CoT = next-token prediction used as iterative computation.**

甚至可以把每次生成 token 类比成一个 computational clock cycle：

$$
\text{context}_t \xrightarrow{L\text{ layers}} x_t,
$$

随后：

$$
\text{context}_{t+1} = [\text{context}_t,x_t],
$$

再进入下一轮。

## 5. 但“直接回答”不也是 Next-Token Prediction 吗？

是的，这是一个非常重要的细节。

直接回答和 CoT 在底层完全都是 **next-token prediction**。区别不在模型调用方式，而在：**最终答案确定之前，有多少 token 被用于保存和推进中间计算。**

直接回答：

$$
Q \rightarrow A
$$

CoT：

$$
Q \rightarrow s_1 \rightarrow s_2 \rightarrow \cdots \rightarrow s_T \rightarrow A.
$$

所以不能简单说：

$$
\text{Direct}=L,\qquad \text{CoT}=LT,
$$

因为直接回答本身也可能生成多个 token。更准确的说法是：**CoT 增加了 final decision 之前可利用的 sequential computation。**

## 6. CoT 并不等价于把 Transformer 变成更深的网络

假设模型有 $L$ 层，生成了 $T$ 个 reasoning tokens。可以粗略说它获得了更多 $O(LT)$ 级别的串行计算机会。

但这并不严格等价于一个 $LT$ 层 Transformer。真正的深层网络是：

$$
h_0\rightarrow h_1\rightarrow\cdots\rightarrow h_{LT},
$$

连续 hidden state 一直传递。而 CoT 更像：

$$
h \rightarrow \text{token} \rightarrow h' \rightarrow \text{token} \rightarrow h'',
$$

其中存在：

$$
\text{hidden state} \longrightarrow \text{discrete token}
$$

这个信息瓶颈。因此 CoT 更准确的描述是：

> 给 fixed-depth Transformer 外面套了一个 autoregressive recurrent loop。

## 7. Hidden Reasoning 又是什么？

最早的 CoT 通常直接展示：

```text
Let's think step by step...
...
Therefore, the answer is ...
```

所以中间计算用户都能看到。现代 reasoning system 则可能区分：

$$
\text{reasoning} \quad\text{和}\quad \text{final answer}.
$$

概念上类似：

```text
<think>
中间推理
</think>

<answer>
最终答案
</answer>
```

或者直接通过不同的系统输出通道进行区分。关键不是标签，而是：**reasoning tokens 先成为计算状态，final tokens 再基于它们生成。**

因此可以出现：

$$
\text{internal reasoning}=5000\text{ tokens}, \qquad \text{visible answer}=100\text{ tokens}.
$$

## 8. 最终理解

传统 fixed-depth Transformer 的限制是**每个 token 输出之前的内部计算深度固定**。CoT 并没有消除这个限制，它做的是：

$$
\text{fixed per-token depth} \longrightarrow \text{variable cross-token computation time}.
$$

因此 **Depth $\times$ Autoregressive Time** 共同决定了模型能够进行多少串行计算。

最值得记住的一句话是：

> **CoT 没有改变 next-token prediction；它把 next-token prediction 本身变成了迭代计算过程（CoT turns tokens into computational state）。**

这也是为什么 test-time reasoning 的核心不是单纯“输出更多文字”，而是：**在最终答案产生之前，允许模型执行更多有效的 sequential computation。**
