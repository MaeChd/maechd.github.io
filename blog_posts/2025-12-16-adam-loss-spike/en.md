---
title: "Loss Spikes in Adam: Step-Size Amplification After Gradient Decay"
slug: "2025-12-16-adam-loss-spike"
date: "2025-12-16"
created: "2025-12-16 14:05:35"
updated: "2025-12-16 14:05:35"
category: "optimization"
lang: "en"
summary: "Starting from the theoretical upper bound on Adam's update magnitude, modeling a three-phase mechanism showing how timescale mismatch between first and second moments triggers an order-of-magnitude step-size jump and loss spike after gradients shrink."
---

## Upper Bound on Adam's Update Magnitude

In [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464), the theorem assumes the moving-average coefficients satisfy $\beta_1^2 < \beta_2$ (for standard Adam, $\beta_1 = 0.9$, $\beta_1^2 = 0.81$, and $\beta_2 = 0.999$, so $0.81 < 0.999$ clearly holds). Under this condition, the update ratio satisfies:

$$
\frac{|m_t^{(j)}|}{\sqrt{v_t^{(j)}}} \leq \frac{(1 - \beta_1) \sqrt{1 - \beta_2^t} \sqrt{1 - \left( \frac{\beta_1^2}{\beta_2} \right)^t}}{(1 - \beta_1^t) \sqrt{1 - \beta_2} \sqrt{1 - \frac{\beta_1^2}{\beta_2}}}.
$$

When $t$ is large, since both $\beta_1$ and $\beta_2$ are less than $1$, the terms $\beta_2^t$ and $\left( \frac{\beta_1^2}{\beta_2} \right)^t$ vanish, and the right-hand side approaches:

$$
\frac{1 - \beta_1}{\sqrt{1 - \beta_2} \sqrt{1 - \frac{\beta_1^2}{\beta_2}}}.
$$

This means $\frac{|m_t^{(j)}|}{\sqrt{v_t^{(j)}}}$ is always bounded above—no matter how the gradient $g_t^{(j)}$ fluctuates, the ratio cannot exceed this limit:

- For $\beta_1=0.9,\ \beta_2=0.999$, the bound is approximately $7.28$;
- For $\beta_1=0.9,\ \beta_2=0.99$, the bound is approximately $2.40$;
- For $\beta_1=0.9,\ \beta_2=0.98$, the bound is approximately $1.79$.

## Hypothesis

Recall the unrolled Adam momentum terms:

$$
\begin{aligned}
m_t^{j} &= (1-\beta_1) \sum_{i=1}^t \beta_1^i g_{t-i} \\
v_t^{j} &= (1-\beta_2) \sum_{i=1}^t \beta_2^i g_{t-i}^2 \\
\hat{m}_t^{j} &= \frac{m_t^j}{1-\beta_1^t},\qquad \hat{v}_t^{j} = \frac{v_t^j}{1-\beta_2^t}\\
h_t^j &= \frac{m_t^j}{\sqrt{v_t^j}},\qquad \hat{h}_t^j = \frac{\hat{m}_t^j}{\sqrt{\hat{v}_t^j}}.
\end{aligned}
$$

A common prior hypothesis is that when gradients point consistently in the same direction while growing in magnitude, $m_t^j$ accumulates faster than $\sqrt{v_t^j}$, pushing the update magnitude toward its upper bound and causing a loss spike.

However, I observed that **loss spikes still occur even when gradients point in the same direction while steadily shrinking.**

Let us consider this constant-direction setting and analyze how the different decay dynamics of $\beta_1$ and $\beta_2$ create a large discrepancy between $m_t^j$ and $v_t^j$ capable of triggering a loss spike.

## Three-Phase Mathematical Analysis

Next, we construct a mathematical analysis to explain this phenomenon.

The core idea is to show that after a period of "large gradients," when the gradient suddenly becomes and remains small, Adam's update enters a "stalled" regime. In that regime, the return of a single "normal" gradient disproportionately amplifies the update step size, triggering a loss spike.

We model the process in three phases. For simplicity, assume scalar gradients of constant sign ($g_t > 0$) and ignore Adam's bias-correction terms (assuming $t$ is sufficiently large so that $1-\beta^t \approx 1$).

### Setup

- First moment: $m_t = \beta_1 m_{t-1} + (1-\beta_1)g_t$
- Second moment: $v_t = \beta_2 v_{t-1} + (1-\beta_2)g_t^2$
- Update term: $S_t = \frac{m_t}{\sqrt{v_t}}$ (omitting learning rate $\eta$ and $\epsilon$)
- Hyperparameters: $\beta_1 = 0.9$, $\beta_2 = 0.999$

### Phase 1: Building History — High-Gradient Regime

Suppose that for steps $t=1, \dots, T$, the gradient is large and steady at $g_t = G \gg 0$.

For sufficiently large $T$, both moments converge to steady state:

$$
m_T = (1-\beta_1)\sum_{i=0}^{T-1} \beta_1^i G \approx (1-\beta_1)G \frac{1}{1-\beta_1} = G,
$$

$$
v_T = (1-\beta_2)\sum_{i=0}^{T-1} \beta_2^i G^2 \approx (1-\beta_2)G^2 \frac{1}{1-\beta_2} = G^2.
$$

At the end of Phase 1, we have:

- $m_T \approx G$
- $v_T \approx G^2$
- Update term $S_T = \frac{m_T}{\sqrt{v_T}} \approx \frac{G}{\sqrt{G^2}} = 1$

Here the system is well calibrated, with the step size matched to the gradient scale.

### Phase 2: State Mismatch — Low-Gradient Regime

Starting at $t=T+1$, suppose the gradient drops abruptly and stays small at $g_t = g$, where $g \ll G$. Let us evaluate the state after $k$ steps, at $t=T+k$.

Unrolling the recursions for $m_t$ and $v_t$ yields:

$$
m_{T+k} = \beta_1^k m_T + (1-\beta_1^k)g \approx \beta_1^k G + (1-\beta_1^k)g,
$$

$$
v_{T+k} = \beta_2^k v_T + (1-\beta_2^k)g^2 \approx \beta_2^k G^2 + (1-\beta_2^k)g^2.
$$

The crux is the mismatch in decay rates between $\beta_1$ and $\beta_2$. Choose $k$ such that $\beta_1^k$ is already tiny while $\beta_2^k$ remains close to $1$. For instance, with $k=50$:

- $\beta_1^{50} = (0.9)^{50} \approx 0.005$ (short-term memory has almost completely decayed)
- $\beta_2^{50} = (0.999)^{50} \approx 0.951$ (long-term memory remains firmly intact)

Plugging these into the state at $t=T+50$:

- $m_{T+50} \approx 0.005 G + 0.995 g$. Since $g \ll G$, $m_{T+50} \approx g$.
- $v_{T+50} \approx 0.951 G^2 + 0.049 g^2$. Since $g^2 \ll G^2$, $v_{T+50} \approx 0.951 G^2$.

The resulting update term is:

$$
S_{T+50} = \frac{m_{T+50}}{\sqrt{v_{T+50}}} \approx \frac{g}{\sqrt{0.951 G^2}} \approx \frac{g}{0.975 G}.
$$

Because $g \ll G$, $S_{T+50}$ becomes **extremely small**. Mathematically, this captures the optimizer entering a **"stalled"** or **"overly cautious"** state due to its stale second moment.

### Phase 3: Triggering the Spike

At step $t=T+k+1$, suppose minibatch randomness causes the gradient to return abruptly to a normal level, $g_{T+k+1} = G$. Let us compute the update term $S_{T+k+1}$.

Using the state from $t=T+k$:

$$
m_{T+k+1} = \beta_1 m_{T+k} + (1-\beta_1) G,
$$

$$
v_{T+k+1} = \beta_2 v_{T+k} + (1-\beta_2) G^2.
$$

Substituting the Phase 2 approximations ($m_{T+k} \approx g$, $v_{T+k} \approx \beta_2^k G^2$):

- $m_{T+k+1} \approx \beta_1 g + (1-\beta_1) G$. Since $g \ll G$, neglecting the first term yields $m_{T+k+1} \approx (1-\beta_1)G = 0.1 G$.
- $v_{T+k+1} \approx \beta_2 (\beta_2^k G^2) + (1-\beta_2) G^2 = (\beta_2^{k+1} + 1 - \beta_2) G^2$. For $k=50$, $v_{T+51} \approx (0.999 \times 0.951 + 0.001) G^2 \approx 0.951 G^2$. Thus $v_t$ barely moves and stays anchored to the historical large gradient.

The update term at the instant of the spike is therefore:

$$
S_{T+k+1} = \frac{m_{T+k+1}}{\sqrt{v_{T+k+1}}} \approx \frac{(1-\beta_1)G}{\sqrt{\beta_2^{k+1} G^2}} = \frac{1-\beta_1}{\beta_2^{(k+1)/2}} \approx \frac{0.1}{0.975} \approx 0.102.
$$

## Mathematical Conclusion: Explosive Relative Step-Size Growth

The essence of a loss spike lies not in how large $S_{T+k+1}$ is in absolute terms, but in its **relative jump** compared to the preceding step.

Comparing the step size right before and during the spike:

- Stalled step size: $|\Delta\theta_{T+k}| = \eta S_{T+k} \approx \eta \frac{g}{G \cdot \beta_2^{k/2}}$
- Spike step size: $|\Delta\theta_{T+k+1}| = \eta S_{T+k+1} \approx \eta \frac{1-\beta_1}{\beta_2^{(k+1)/2}}$

Taking their ratio gives the step-size amplification factor:

$$
\text{Amplification Factor} = \frac{|\Delta\theta_{T+k+1}|}{|\Delta\theta_{T+k}|} \approx \frac{\frac{1-\beta_1}{\beta_2^{(k+1)/2}}}{\frac{g}{G \cdot \beta_2^{k/2}}} = \frac{G}{g} \cdot \frac{1-\beta_1}{\sqrt{\beta_2}}.
$$

With standard Adam parameters $\beta_1=0.9,\ \beta_2=0.999$:

$$
\text{Amplification Factor} \approx \frac{G}{g} \cdot \frac{0.1}{\sqrt{0.999}} \approx 0.1 \cdot \frac{G}{g}.
$$

If $G=1.0$ in Phase 1 and $g=0.01$ in Phase 2, the amplification factor is $0.1 \times \frac{1.0}{0.01} = 10\times$.

> **Conclusion:** This derivation shows clearly that when gradients transition from large to small, Adam's second moment $v_t$ cannot adapt quickly due to its massive inertia, pushing the optimizer into a stalled regime with tiny effective steps. Once any normal-sized gradient returns, the update step can **jump instantaneously by an order of magnitude (or more)**. For an optimizer making fine adjustments inside a sharp loss valley, such an abrupt step-size surge is enough to kick it out of the local optimum—manifesting visually as a sharp loss spike.

## References

- [*SoftSignSGD(S3): An Enhanced Optimizer for Practical DNN Training and Loss Spikes Minimization Beyond Adam*](https://arxiv.org/abs/2507.06464). arXiv:2507.06464.
