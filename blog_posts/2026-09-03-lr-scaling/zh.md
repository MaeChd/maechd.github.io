---
title: "学习率 Scaling"
slug: "2026-09-03-lr-scaling"
date: "2026-09-03"
created: "2026-08-27 17:47:38"
updated: "2026-09-03 12:15:57"
category: "optimization"
lang: "zh"
summary: "从尺度自洽性推导出最优峰值学习率随训练 horizon 的幂律候选形式，并结合 log-lr 二次局部拟合给出短期外推长期最优学习率的两步实践流程。"
---

我们所思考的问题是：随着 horizon 不断增大，最优学习率会如何变化？

Scaling Laws 告诉我们，模型规模 $N$、数据量 $D$、计算量 $C$ 与 loss 的变化往往呈现出简单的幂律结构，比如

$$
L = L_{\infty} + A N^{-\alpha} + B C^{-\beta}.
$$

然而它没有回答的是：对于同一个模型，随着训练 horizon 不断增大，也就是 $D$ 不断增大，训练的 $\eta^*$ 会如何变化？需要注意的是，这里面的 $\eta^*$ 并非指一整个学习率调度，而往往指确定的学习率调度（warmup-cosine decay / warmup-stable-decay 等）下的峰值学习率。

**那么 optimal learning rate 是否也存在自己的 scaling laws？**

> **Motivation**：为什么知道 horizon 增大后，同一个模型训练的最优学习率变化很重要？因为在实践中，我们往往无法预先知道到底要训多久，而训的数据量越大，需要的时间越久。理解了这个问题，就能够通过短期的训练最优学习率合理外推到长期训练的最优学习率中，从而节约大量长期训练的试错成本；并且随着与 $\mu\mathrm{P}$ 等参数化技术搭配使用，还可以对更大规模、更大数据量的训练做更多的合理预测。

> **Method**：如何做呢？从第一性原理出发，我们往往想要用一些“简单”的建模，例如 2-layer ReLU 激活神经网络来推导。然而不幸的是，往往这种推导会得到一些与“regime”相关的结论——也就是说，它是一种 formal 正确但总需要限定在一定条件中的结论；可问题是，我们怎么知道真实的 LLM、ViT 等等的训练是处在什么条件中的？

与其强行从一个未必对应真实训练 regime 的 toy model 中推出 $\eta^*(D)$，不如退一步，只问：$\eta^*(D)$ 至少应该满足什么结构性的约束？

## 尺度自洽性与幂律形式

因此，我们可以采用的做法正如 scaling laws 的来历一样：直接做短期最优学习率的采样，通过采样拟合适合的函数，根据该函数来指导长期训练。

一个典型的做法是：**假设最优学习率只与 $D$ 有关，且扩展到 $cD$ 之后的变化只与 $c$ 有关**：

$$
\frac{\eta^*(cD)}{\eta^*(D)} = g(c).
$$

那么我们可以推导出：

$$
\begin{aligned}
\eta^*(c_1 c_2 D) &= g(c_1c_2) \eta^*(D)\\
&= g(c_1)g(c_2) \eta^*(D),
\end{aligned}
$$

从而我们可以得到一个函数关系：

$$
g(c_1 c_2) = g(c_1)g(c_2).
$$

这个定义其实很容易让人想起“线性”的定义，某种程度上它是一种“乘法线性”，而满足这个关系的 $g$ 函数在连续、可测或者局部有界等非常弱的正则条件下必然是 power 形式，即

$$
g(c) = c^{-\beta}.
$$

简单的解释是：令

$$
h(x) = \log g(e^x),
$$

那么

$$
h(x+y) = h(x) + h(y).
$$

通常我们可以设 $h(x) = kx$ 是一个线性函数，这样上式自然成立，因此最后就有：

$$
h(x) = \log g(e^x) = kx \Rightarrow g(e^x) = e^{kx} \Rightarrow g(c) = c^{k}, \quad \forall c>0.
$$

接着，我们预期 horizon 越大，最优学习率可能越小，所以我们就可以设

$$
k=-\beta,\quad \beta\ge 0.
$$

从而，我们有

$$
\eta^*(D) =\eta^*\left(\frac{D}{D_0}D_0\right) = \left(\frac{D}{D_0}\right)^{-\beta} \eta^*(D_0) = \underbrace{\eta^*(D_0) D_0^{\beta}}_{B} D^{-\beta}.
$$

> 注意，我们并没有假设 $\eta^*(D)$ 是 power law。我们真正假设的只是：将训练 horizon 放大相同比例，对最优学习率产生的相对影响也是相同的。Power law 是这个假设的结果，而不是输入。

接着两边取 $\log$，我们有：

$$
\log \eta^* = \log B - \beta \log D.
$$

根据这个公式，我们确定了 $B, D, \beta$ 之后就可以拟合一条关于 $\eta^*$ 与 $D$ 的关系了。

## 从离散 Grid 到连续最优学习率

但有个问题是，我们通常做 lr sweep 是做离散的学习率点，也就是说我们通常只在一个 grid 中扫描一个 range 的学习率。虽然我们通常能得到一个最好的学习率，但这个学习率是离散点扫出来的，多多少少带点误差。因此实践中，我们往往会继续增加一个最优 loss 与最优学习率的拟合。

考虑一个损失函数，同样假设它只与 $\eta$ 有关，那么我们可以很自然地对它做一个近似，出发点是把变量换成

$$
x=\log \eta.
$$

然后把固定 horizon $D$ 下的最终 loss 看成 $x$ 的函数：

$$
L_D(\eta)=\tilde L_D(x),\qquad x=\log\eta.
$$

如果最优学习率附近这条曲线足够光滑，那么在最优点 $x_D^\star$ 附近做 Taylor 展开：

$$
\tilde L_D(x) = \tilde L_D(x_D^\star) + \tilde L_D'(x_D^\star)(x-x_D^\star) + \frac{1}{2}\tilde L_D''(x_D^\star)(x-x_D^\star)^2+\cdots.
$$

因为 $x_D^\star$ 是局部最优点，

$$
\tilde L_D'(x_D^\star)=0.
$$

所以最低阶非平凡项就是二次项：

$$
\tilde L_D(x) \approx \tilde L_D(x_D^\star) + \frac{1}{2}\tilde L_D''(x_D^\star)(x-x_D^\star)^2.
$$

把平方展开：

$$
(x-x_D^\star)^2 = x^2-2x_D^\star x+(x_D^\star)^2,
$$

于是自然可以写成

$$
L_D(\eta) \approx a_D(\log\eta)^2+b_D\log\eta+c_D.
$$

所以它的来源非常朴素：**对 $L$ 关于 $\log\eta$ 在最优点附近做二阶局部近似，因此连续意义下的最优学习率可以直接由 $\log \eta_D^* = - \frac{b_D}{2a_D}$ 得出。**

## 实践中的外推步骤

因此最后我们在实践中就可以通过以下几个步骤完成最优学习率在 horizon 上的 scaling：

1. 扫描一个 lr range 与多个短期训练任务；
2. 拟合 $L_D(\eta) \approx a_D(\log\eta)^2+b_D\log\eta+c_D$，得到固定数据量 $D$ 下损失与学习率的函数曲线，这个曲线能够“较为精确地”预测出当前固定数据量 $D$ 下的最优学习率；
3. 接着，拟合 $\log \eta^* = \log B - \beta \log D$，得到第 2 步最优学习率与可变数据量 $D$ 的函数曲线，用于预测长期任务。

到这里，我们并没有证明最优学习率一定随着 horizon 按 power law 变化。我们只是发现：如果 horizon scaling 具有最简单的尺度自洽性，那么 power law 几乎是唯一自然的候选。而真正需要实验回答的问题，则变成了一个参数：

$$
\beta\overset{?}{=}0.
$$

如果答案接近 $0$，那么所谓“最优学习率随训练时长变化”的问题，最后可能得到一个更简单、也更有用的答案：**$\eta^*(D)$ 其实不怎么变。**

## 参考文献

- Nayeon Kim, Hojin Lee, Yunju Bak, Jaesun Park, Boseop Kim (2026). [*Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts*](https://arxiv.org/abs/2608.20061). arXiv:2608.20061.
- Johan Bjorck, Alon Benhaim, Vishrav Chaudhary, Furu Wei, Xia Song (2025). [*Scaling Optimal LR Across Token Horizons*](https://arxiv.org/abs/2409.19913). ICLR 2025.
