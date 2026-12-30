---
title: "Loss Spike：当梯度持续减小时的 Adam 步长放大"
slug: "2025-12-16-adam-loss-spike"
date: "2025-12-16"
created: "2025-12-16 14:05:35"
updated: "2025-12-16 14:05:35"
category: "optimization"
lang: "zh"
summary: "从 Adam 更新幅度的理论上界出发，通过三阶段动力学模型分析：为何在梯度同向减小后恢复正常梯度时，一、二阶动量衰减失配会引发数量级的步长放大与 Loss Spike。"
---

## Adam 幅度上限

在 [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464) 中，定理假设移动平均系数满足 $\beta_1^2 < \beta_2$（在标准 Adam 中，$\beta_1 = 0.9$，$\beta_1^2 = 0.81$，$\beta_2 = 0.999$，显然 $0.81 < 0.999$，条件成立）。在此条件下，定理给出了以下不等式：

$$
\frac{|m_t^{(j)}|}{\sqrt{v_t^{(j)}}} \leq \frac{(1 - \beta_1) \sqrt{1 - \beta_2^t} \sqrt{1 - \left( \frac{\beta_1^2}{\beta_2} \right)^t}}{(1 - \beta_1^t) \sqrt{1 - \beta_2} \sqrt{1 - \frac{\beta_1^2}{\beta_2}}}.
$$

当 $t$ 很大时，由于 $\beta_1$ 和 $\beta_2$ 都小于 $1$，$\beta_2^t$ 和 $\left( \frac{\beta_1^2}{\beta_2} \right)^t$ 会趋近于 $0$，因此不等式右边的表达式近似为：

$$
\frac{1 - \beta_1}{\sqrt{1 - \beta_2} \sqrt{1 - \frac{\beta_1^2}{\beta_2}}}.
$$

这意味着 $\frac{|m_t^{(j)}|}{\sqrt{v_t^{(j)}}}$ 的值始终被这个上界限制住。换句话说，无论梯度 $g_t^{(j)}$ 如何变化，这个比值都不会超过这个界限：

- $\beta_1=0.9,\ \beta_2=0.999$ 时，界限约为 $7.28$；
- $\beta_1=0.9,\ \beta_2=0.99$ 时，界限约为 $2.40$；
- $\beta_1=0.9,\ \beta_2=0.98$ 时，界限约为 $1.79$。

## 假说

回顾 Adam 动量展开形式：

$$
\begin{aligned}
m_t^{j} &= (1-\beta_1) \sum_{i=1}^t \beta_1^i g_{t-i} \\
v_t^{j} &= (1-\beta_2) \sum_{i=1}^t \beta_2^i g_{t-i}^2 \\
\hat{m}_t^{j} &= \frac{m_t^j}{1-\beta_1^t},\qquad \hat{v}_t^{j} = \frac{v_t^j}{1-\beta_2^t}\\
h_t^j &= \frac{m_t^j}{\sqrt{v_t^j}},\qquad \hat{h}_t^j = \frac{\hat{m}_t^j}{\sqrt{\hat{v}_t^j}}.
\end{aligned}
$$

此前的假设是：当梯度一直同方向且增大时，$m_t^j$ 的累计速度大于 $\sqrt{v_t^j}$，导致更新幅度不断逼近上界，从而引发 loss spike。

但是我观察到，**当梯度一直同方向且减小时，loss spike 仍然会出现。**

我们现在就考虑梯度一直同方向的设置，然后分析 $\beta_1$ 以及 $\beta_2$ 这两个参数随时间变化的动态，会导致 $m_t^j$ 以及 $v_t^j$ 如何产生较大的差异，以至于引发 loss spike。

## 三阶段数学分析

接下来我们构建一个数学分析来解释这个现象。

核心思想是证明：在经历一段“大梯度”历史后，当梯度突然“持续变小”，Adam 的更新机制会进入一种“停滞”状态。在这个状态下，一个“正常”梯度的回归会不成比例地放大更新步长，从而导致 loss spike。

我们将整个过程建模为三个阶段。为简化分析，我们假设梯度为标量且同向（$g_t > 0$），并忽略 Adam 的偏差修正项（假设 $t$ 已经足够大，$1-\beta^t \approx 1$）。

### 数学设定

- 第一动量：$m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$
- 第二动量：$v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$
- 更新项：$S_t = \frac{m_t}{\sqrt{v_t}}$（忽略学习率 $\eta$ 和 $\epsilon$）
- 参数：$\beta_1 = 0.9$，$\beta_2 = 0.999$

### 阶段一：建立历史——高梯度区域

假设在 $t=1, \dots, T$ 时间步，梯度值很大且稳定，为 $g_t = G \gg 0$。

当 $T$ 足够大时，动量会收敛到一个稳定状态：

$$
m_T = (1-\beta_1)\sum_{i=0}^{T-1} \beta_1^i G \approx (1-\beta_1)G \frac{1}{1-\beta_1} = G,
$$

$$
v_T = (1-\beta_2)\sum_{i=0}^{T-1} \beta_2^i G^2 \approx (1-\beta_2)G^2 \frac{1}{1-\beta_2} = G^2.
$$

在这一阶段结束时，我们有：

- $m_T \approx G$
- $v_T \approx G^2$
- 更新项 $S_T = \frac{m_T}{\sqrt{v_T}} \approx \frac{G}{\sqrt{G^2}} = 1$

此时系统是稳定的，更新步长与梯度大小相匹配。

### 阶段二：状态失配——低梯度区域

从 $t=T+1$ 开始，梯度突然变得很小并保持稳定，为 $g_t = g$，其中 $g \ll G$。我们来分析 $k$ 个时间步之后，在 $t=T+k$ 时的状态。

$m_t$ 和 $v_t$ 的递归表达式可以展开为：

$$
m_{T+k} = \beta_1^k m_T + (1-\beta_1^k)g \approx \beta_1^k G + (1-\beta_1^k)g,
$$

$$
v_{T+k} = \beta_2^k v_T + (1-\beta_2^k)g^2 \approx \beta_2^k G^2 + (1-\beta_2^k)g^2.
$$

这里的关键在于 $\beta_1$ 和 $\beta_2$ 的衰减速度不同。选择一个 $k$ 值，使得 $\beta_1^k$ 已经很小，但 $\beta_2^k$ 仍然接近 $1$。例如，令 $k=50$：

- $\beta_1^{50} = (0.9)^{50} \approx 0.005$（短期记忆已基本遗忘）
- $\beta_2^{50} = (0.999)^{50} \approx 0.951$（长期记忆仍非常牢固）

代入这些值，我们得到在 $t=T+50$ 时的状态：

- $m_{T+50} \approx 0.005 G + 0.995 g$。因为 $g \ll G$，可以近似认为 $m_{T+50} \approx g$。
- $v_{T+50} \approx 0.951 G^2 + 0.049 g^2$。因为 $g^2 \ll G^2$，可以近似认为 $v_{T+50} \approx 0.951 G^2$。

此时的更新项为：

$$
S_{T+50} = \frac{m_{T+50}}{\sqrt{v_{T+50}}} \approx \frac{g}{\sqrt{0.951 G^2}} \approx \frac{g}{0.975 G}.
$$

由于 $g \ll G$，这个更新项 $S_{T+50}$ 的值变得**非常小**。这在数学上描述了优化器因其“过时”的第二动量而进入**“停滞”**或**“过度谨慎”**的状态。

### 阶段三：Spike 的触发

在 $t=T+k+1$ 时刻，假设由于数据批次的随机性，梯度突然恢复到一个正常值，例如 $g_{T+k+1} = G$。我们来计算这一步的更新项 $S_{T+k+1}$。

我们使用 $t=T+k$ 时的状态作为前一时刻的值：

$$
m_{T+k+1} = \beta_1 m_{T+k} + (1-\beta_1) G,
$$

$$
v_{T+k+1} = \beta_2 v_{T+k} + (1-\beta_2) G^2.
$$

代入我们在阶段二中得到的近似值（$m_{T+k} \approx g$，$v_{T+k} \approx \beta_2^k G^2$）：

- $m_{T+k+1} \approx \beta_1 g + (1-\beta_1) G$。由于 $g \ll G$，我们可以忽略第一项，得到 $m_{T+k+1} \approx (1-\beta_1)G = 0.1 G$。
- $v_{T+k+1} \approx \beta_2 (\beta_2^k G^2) + (1-\beta_2) G^2 = (\beta_2^{k+1} + 1 - \beta_2) G^2$。对于 $k=50$ 的例子，$v_{T+51} \approx (0.999 \times 0.951 + 0.001) G^2 \approx 0.951 G^2$。$v_t$ 的值几乎没有变化，依然被历史上的大梯度所锚定。

现在，计算 Spike 发生瞬间的更新项：

$$
S_{T+k+1} = \frac{m_{T+k+1}}{\sqrt{v_{T+k+1}}} \approx \frac{(1-\beta_1)G}{\sqrt{\beta_2^{k+1} G^2}} = \frac{1-\beta_1}{\beta_2^{(k+1)/2}} \approx \frac{0.1}{0.975} \approx 0.102.
$$

## 数学结论：步长的爆炸性增长

Loss spike 的本质不在于 $S_{T+k+1}$ 的绝对值有多大，而在于它相对于前一步的**相对增幅**。

比较一下 Spike 发生时和发生前一步的更新步长：

- 停滞步长：$|\Delta\theta_{T+k}| = \eta S_{T+k} \approx \eta \frac{g}{G \cdot \beta_2^{k/2}}$
- Spike 步长：$|\Delta\theta_{T+k+1}| = \eta S_{T+k+1} \approx \eta \frac{1-\beta_1}{\beta_2^{(k+1)/2}}$

计算它们的比值，即步长的放大倍数：

$$
\text{放大倍数} = \frac{|\Delta\theta_{T+k+1}|}{|\Delta\theta_{T+k}|} \approx \frac{\frac{1-\beta_1}{\beta_2^{(k+1)/2}}}{\frac{g}{G \cdot \beta_2^{k/2}}} = \frac{G}{g} \cdot \frac{1-\beta_1}{\sqrt{\beta_2}}.
$$

代入标准值 $\beta_1=0.9,\ \beta_2=0.999$：

$$
\text{放大倍数} \approx \frac{G}{g} \cdot \frac{0.1}{\sqrt{0.999}} \approx 0.1 \cdot \frac{G}{g}.
$$

假设在阶段一中梯度 $G=1.0$，而在阶段二中梯度 $g=0.01$，那么放大倍数将是 $0.1 \times \frac{1.0}{0.01} = 10$ 倍。

> **结论**：这个数学推导清晰地表明，当梯度历史从大变小，Adam 的第二动量 $v_t$ 由于其巨大的“惯性”无法及时调整，导致优化器进入一个更新步长极小的“停滞”期。此时，任何一个正常的梯度回归都可能导致更新步长**瞬间增大一个数量级（或更多）**。对于一个已经在非常精细的损失地貌中进行微调的优化器来说，这种突然的、巨大的步长变化足以将其“踢出”当前的最优解区域，从而在曲线上表现为一次剧烈的 Loss Spike。

## 参考文献

- [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464). arXiv:2507.06464.
