---
title: "Variance Reduction? Nesterov Acceleration!"
slug: "2026-09-01-variance-reduction-nesterov"
date: "2026-09-01"
created: "2026-09-01 11:23:42"
updated: "2026-09-01 11:24:05"
category: "optimization"
lang: "en"
summary: "Tracing how the practical gradient-difference correction in MARS-Approx aligns with Nesterov acceleration in deterministic and stochastic settings (AGD and NAG I–III), along with convergence rates and empirical behavior."
---

Let us recall the AdamW algorithm:

$$
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t},\qquad \hat{v}_t = \frac{v_t}{1-\beta_2^t}\\
u_t &= \frac{\hat{m}_t}{\sqrt{\hat{v}_t}}\\
x_{t+1} &= (1-\lambda \eta)x_t - \eta u_t
\end{aligned}
$$

Now consider the recent MARS algorithm, inspired by SGD-type variance-reduction methods such as SUPER-Adam, SPIDER, SVRG, and STORM. Its core update is:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_t))\right)
$$

Extracting $c_t:=\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_t))$, we recognize this as a standard variance-reduced gradient estimator. However, because $\nabla f(x_{t-1};\xi_t)$ evaluates the stochastic gradient on the current sample (with noise $\xi_t$) at the previous weights ($x_{t-1}$), it incurs extra computational overhead. In practice, MARS-Approx is used as a substitute:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(\nabla f(x_t;\xi_t)+ \gamma \frac{\beta_1}{1-\beta_1} (\nabla f(x_t;\xi_t)-\nabla f(x_{t-1};\xi_{t-1}))\right)
$$

Which can be written concisely as:

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) \left(g_t+ \gamma \frac{\beta_1}{1-\beta_1} (g_t - g_{t-1})\right)
$$

This is an equivalent form of **Nesterov acceleration**.

## Deterministic Case

Consider the deterministic setting:

$$
\begin{aligned}
g_t &= \nabla f(x_t -\eta \beta_1 m_{t-1})\\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) g_t \\
x_{t+1} &= x_t -\eta m_t
\end{aligned}
$$

Applying a first-order Taylor expansion to $g_t$, we have

$$
\begin{aligned}
g_t &= \nabla f(x_t - \eta \beta_1 m_{t-1}) \\
&\approx \nabla f(x_t) + \beta_1 \nabla^2 f(x_t)(-\eta m_{t-1})\\
&=\nabla f(x_t) + \beta_1\nabla^2 f(x_t)(x_t-x_{t-1})\\
&\approx \nabla f(x_t) + \beta_1 (\nabla f(x_t)-\nabla f(x_{t-1}))
\end{aligned}
$$

This is equivalent to:

$$
\begin{aligned}
g_t &= \nabla f(x_t)\\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) \left(g_t + \beta_1 (g_t - g_{t-1})\right) \\
x_{t+1} &= x_t - \eta m_t
\end{aligned}
$$

## Stochastic Case

See [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464) and [*Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models*](https://arxiv.org/abs/2208.06677).

In the stochastic setting, the first-order Taylor argument behaves differently. The Adan paper establishes the following two equivalent formulations:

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

where $g'_t =g_t + \beta_1 (g_t - g_{t-1})$, under the conditions $\mathbb{E}[\xi_t]=0$ and $\operatorname{Cov}(\xi_i,\xi_j)=0$ for all $t,i,j>0$.

In SoftSignSGD, three formulations of NAG (Nesterov's accelerated stochastic gradient) are summarized:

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

Here $\gamma$ denotes the learning rate.

### Proof of Equivalence

First, we show that $\mathrm{NAG~(I)}$ is equivalent to $\mathrm{NAG~(II)}$. From $\mathrm{NAG~(I)}$, we have:

$$
\begin{aligned}
\tilde{x}_{t+1} &= \tilde{x}_t - \gamma m_t \\
& = \tilde{x}_t - \gamma \left(\beta m_{t-1} + (1-\beta)\nabla f(\tilde{x}_{t}-\gamma\beta m_{t-1};\zeta_{t}) \right)
\end{aligned}
$$

Subtracting $\gamma \beta m_t$ from both sides gives:

$$
\tilde{x}_{t+1}-\gamma\beta m_t = \tilde{x}_t - \gamma\beta m_{t-1} - \gamma\left(\beta m_t + (1-\beta)\nabla f(\tilde{x}_t - \gamma\beta m_{t-1};\zeta_t)\right)
$$

Setting $x_t = \tilde{x}_t -\gamma \beta m_{t-1}$, we obtain:

$$
x_{t+1}=x_t-\gamma\left(\beta m_t+(1-\beta)\nabla f(x_t;\zeta_t)\right),
$$

which is precisely $\mathrm{NAG~(II)}$.

Next, define $n_t = \beta m_t + (1-\beta) g_t$. Then

$$
\begin{aligned}
n_t-\beta n_{t-1} & =\beta m_t+(1-\beta)g_t-\beta n_{t-1} \\
 & =(1-\beta)g_t+\beta(\beta m_{t-1}+(1-\beta)g_t)-\beta n_{t-1} \\
 & =(1-\beta)g_t+\beta(\beta m_{t-1}+(1-\beta)g_t)-\beta(\beta m_{t-1}+(1-\beta)g_{t-1}) \\
 & =(1-\beta)g_t+\beta(1-\beta)(g_t-g_{t-1}) \\
 & =(1-\beta)\left(g_t+\beta(g_t-g_{t-1})\right).
\end{aligned}
$$

This implies $n_t = m_t + \beta r_t$, where $m_t = \beta m_{t-1} + (1-\beta) g_t$ and $r_t = \beta r_{t-1}+(1-\beta) (g_t - g_{t-1})$. Hence $\mathrm{NAG~(II)}$ is equivalent to $\mathrm{NAG~(III)}$.

## Convergence Rate and Practical Behavior

Although in our paper Muon-MVR ([*On the Convergence of Muon and Beyond*](https://arxiv.org/abs/2509.15816)), we established the first coarse convergence rate of $\tilde{\mathcal{O}}(\epsilon^{-4})$ for the NAG-accelerated Muon-MVR1 algorithm in stochastic non-convex optimization, prior experience suggests that under additional technical assumptions such as Hessian smoothness, Muon-MVR1—and NAG-accelerated algorithms more broadly—should be able to break through to $O(\epsilon^{-3.5})$, closely trailing exact variance reduction at $O(\epsilon^{-3})$, which would align with empirical observations.

Even though existing proof techniques have not yet yielded that sharp convergence result, NAG acceleration—or equivalently MARS-AdamW-Approx:

$$
\begin{aligned}
c_t &= g_t + \gamma \frac{\beta_1}{1-\beta_1}(g_t - g_{t-1}) \\
m_t &= \beta_1 m_{t-1} + (1-\beta_1) c_t \\
v_t &= \beta_2 v_{t-1} + (1-\beta_2) c_t^2 \\
u_t &= \frac{m_t}{\sqrt{v_t}}\\
x_{t+1} &= (1-\lambda \eta)x_t - \eta u_t
\end{aligned}
$$

exhibits a distinctive empirical behavior: at comparable learning rates, MARS-AdamW-Approx (MARS-A) tends to trail AdamW during the early phase of training, before crossing over and surpassing AdamW at a later point along the training loss curve.

## References

- [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464). arXiv:2507.06464.
- Xingyu Xie, Pan Zhou, Huan Li, Zhouchen Lin, Shuicheng Yan (2022). [*Adan: Adaptive Nesterov Momentum Algorithm for Faster Optimizing Deep Models*](https://arxiv.org/abs/2208.06677). arXiv:2208.06677.
- Da Chang, Yongxiang Liu, Ganzhao Yuan (2025). [*On the Convergence of Muon and Beyond*](https://arxiv.org/abs/2509.15816). arXiv:2509.15816.
