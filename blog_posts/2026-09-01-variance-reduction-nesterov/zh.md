---
title: "方差缩减？Nesterov 加速！"
slug: "2026-09-01-variance-reduction-nesterov"
date: "2026-09-01"
created: "2026-09-01 11:23:42"
updated: "2026-09-01 11:24:05"
category: "optimization"
lang: "zh"
summary: "从 MARS-Approx 的梯度差分修正项出发，梳理其在确定性与随机情形下同 Nesterov 加速（AGD / NAG I–III）之间的等价关系，以及收敛率与实践现象。"
---

回顾 AdamW 的算法：

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t},\qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}\\
u_t &= \frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\\
x_{t+1} &= (1-\lambda \eta)x_t - \eta u_t
\end{aligned}
$$

考虑最近的 MARS 算法，其受启发于 SUPER-Adam、SPIDER、SVRG、STORM 等 SGD-type 的方差缩减算法，核心在于：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_t))\right)
$$

抽象出 $c_t:=\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_t))$，这可以称之为标准方差缩减项。由于 $\nabla f(x_{t-1};\xi_t)$ 需要采样当前步的样本（噪声为 $\xi_t$），利用上一步权重状态（$x_{t-1}$）计算随机梯度，因此会带来更高的计算复杂度。实践中采用 MARS-Approx 来作为替代，即：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_{t-1}))\right)
$$

我们可以简写为：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(g_t+ \gamma \frac{\beta_1}{1-\beta_1} (g_t - g_{t-1})\right)
$$

这是 **Nesterov 加速**的一个等价形式。

## 确定性情形

考虑确定性的情形：

$$
\begin{aligned}
g_t &= \nabla f(x_t -\eta \beta_1 m_{t-1})\\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
x_{t+1} &= x_t -\eta m_t
\end{aligned}
$$

对 $g_t$ 应用一阶泰勒展开，我们有

$$
\begin{aligned}
g_t &= \nabla f(x_t - \eta \beta_1 m_{t-1}) \\
&\approx \nabla f(x_t) + \beta_1 \nabla^2 f(x_t)(-\eta m_{t-1})\\
&=\nabla f(x_t) + \beta_1\nabla^2 f(x_t)(x_t-x_{t-1})\\
&\approx \nabla f(x_t) + \beta_1 (\nabla f(x_t)-\nabla f(x_{t-1}))
\end{aligned}
$$

这可以等价于：

$$
\begin{aligned}
g_t &= \nabla f(x_t)\\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) \left(g_t + \beta_1 (g_t - g_{t-1})\right) \\
x_{t+1} &= x_t - \eta m_t
\end{aligned}
$$

## 随机性情形

参考 [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464) 以及 [*Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models*](https://arxiv.org/abs/2208.06677)。

在这种情况下，上述的一阶泰勒展开会有所不同。在 Adan 这篇文章里面阐述了如下两种等价形式：

$$
\begin{aligned}
&\mathrm{AGD:}
\begin{cases}
g_t=\nabla f(x_t-\eta\beta_1 m_{t-1})+\xi_t \\
m_t=\beta_1 m_{t-1}+g_t \\
x_{t+1}=x_t-\eta m_t
\end{cases},\\[8pt]
&\mathrm{AGD~II:}
\begin{cases}
g_t = \mathbb{E}_{\zeta \sim \mathcal{D}}[\nabla f(x_t,\zeta)]+\xi_t\\
m_t = \beta_1 m_{t-1} + g'_t\\
x_{t+1}=x_t - \eta m_t
\end{cases},
\end{aligned}
$$

其中 $g'_t =g_t + \beta_1 (g_t - g_{t-1})$，等价条件为 $\mathbb{E}[\xi_t]=0,\ \operatorname{Cov}(\xi_i,\xi_j)=0,\ \forall t,i,j>0$。

在 SoftSignSGD 这篇文章中，总结了三种 NAG（Nesterov’s accelerated stochastic gradient）策略：

$$
\begin{aligned}
 & \mathrm{NAG~(I)}:
\begin{cases}
g_{t}=\nabla f(\tilde{x}_{t}-\gamma\beta m_{t-1};\zeta_{t}) \\
m_{t}=\beta m_{t-1}+(1-\beta) g_{t} \\
\tilde{x}_{t+1}=\tilde{x}_{t}-\gamma m_{t}
\end{cases}, \\[8pt]
 & \mathrm{NAG~(II)}:
\begin{cases}
g_t=\nabla f(x_t;\zeta_t) \\
m_t=\beta m_{t-1}+(1-\beta)g_t \\
x_{t+1}=x_t-\gamma(\beta m_t+(1-\beta)g_t)
\end{cases}, \\[8pt]
 & \mathrm{NAG~(III):}
\begin{cases}
g_t=\nabla f(x_t;\zeta_t) \\
m_t=\beta m_{t-1}+(1-\beta)g_t \\
r_t=\beta r_{t-1}+(1-\beta)(g_t-g_{t-1}) \\
x_{t+1}=x_t-\gamma(m_t+\beta r_t)
\end{cases}.
\end{aligned}
$$

此处的 $\gamma$ 是学习率的意思。

### 等价性证明

首先证明 $\mathrm{NAG~(I)}$ 等价于 $\mathrm{NAG~(II)}$。根据 $\mathrm{NAG~(I)}$，我们有：

$$
\begin{aligned}
\tilde{x}_{t+1} &= \tilde{x}_t - \gamma m_t \\
& = \tilde{x}_t - \gamma \left(\beta m_{t-1} + (1-\beta)\nabla f(\tilde{x}_{t}-\gamma\beta m_{t-1};\zeta_{t}) \right)
\end{aligned}
$$

两边同时减去 $\gamma \beta m_t$：

$$
\tilde{x}_{t+1}-\gamma\beta m_t = \tilde{x}_t - \gamma\beta m_{t-1} - \gamma\left(\beta m_t + (1-\beta)\nabla f(\tilde{x}_t - \gamma\beta m_{t-1};\zeta_t)\right)
$$

令 $x_t = \tilde{x}_t -\gamma \beta m_{t-1}$，我们就能得到：

$$
x_{t+1}=x_t-\gamma\left(\beta m_t+(1-\beta)\nabla f(x_t;\zeta_t)\right)
$$

这就得到了 $\mathrm{NAG~(II)}$。

接着，令 $n_t = \beta m_t + (1-\beta) g_t$，我们有

$$
\begin{aligned}
n_t-\beta n_{t-1} & =\beta m_t+(1-\beta)g_t-\beta n_{t-1} \\
 & =(1-\beta)g_t+\beta(\beta m_{t-1}+(1-\beta)g_t)-\beta n_{t-1} \\
 & =(1-\beta)g_t+\beta(\beta m_{t-1}+(1-\beta)g_t)-\beta(\beta m_{t-1}+(1-\beta)g_{t-1}) \\
 & =(1-\beta)g_t+\beta(1-\beta)(g_t-g_{t-1}) \\
 & =(1-\beta)\left(g_t+\beta(g_t-g_{t-1})\right).
\end{aligned}
$$

这就意味着 $n_t = m_t + \beta r_t$，其中 $m_t = \beta m_{t-1} + (1-\beta) g_t$，$r_t = \beta r_{t-1}+(1-\beta) (g_t - g_{t-1})$。因此 $\mathrm{NAG~(II)}$ 等价于 $\mathrm{NAG~(III)}$。

## 收敛率与实践现象

因此尽管在 Muon-MVR（[*On the Convergence of Muon and Beyond*](https://arxiv.org/abs/2509.15816)）这篇文章中，笔者给出了首个随机非凸优化下 NAG 加速的 Muon-MVR1 算法的粗收敛率为 $\tilde{\mathcal{O}}(\epsilon^{-4})$，但是根据以往的经验，在额外增加 Hessian-smooth 等技巧性假设的情况下，Muon-MVR1 或者说 NAG 加速的算法是应该可以突破至 $O(\epsilon^{-3.5})$，紧随精确方差缩减的 $O(\epsilon^{-3})$，这将与实践所观察到的现象保持一致。

尽管现有的证明技术仍然并未给出精确的收敛性证明结论，但 NAG 加速或者说 MARS-AdamW-Approx 算法：

$$
\begin{aligned}
c_t &= g_t + \gamma \frac{\beta_1}{1-\beta_1}(g_t - g_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) c_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) c_t^2 \\
u_t &= \frac{m_t}{\sqrt{v_t}}\\
x_{t+1} &= (1-\lambda \eta)x_t - \eta u_t
\end{aligned}
$$

其在实践中存在一个特别的现象：大致为，在相近的学习率下，MARS-AdamW-Approx（简称为 MARS-A）与 AdamW 相比，训练损失曲线呈现出前期不如 AdamW，后期某个节点超越 AdamW。

## 参考文献

- [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464). arXiv:2507.06464.
- Xingyu Xie, Pan Zhou, Huan Li, Zhouchen Lin, Shuicheng Yan (2022). [*Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models*](https://arxiv.org/abs/2208.06677). arXiv:2208.06677.
- Da Chang, Yongxiang Liu, Ganzhao Yuan (2025). [*On the Convergence of Muon and Beyond*](https://arxiv.org/abs/2509.15816). arXiv:2509.15816.
