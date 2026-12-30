---
title: "Learning Rate Scaling Across Token Horizons"
slug: "2026-09-03-lr-scaling"
date: "2026-09-03"
created: "2026-08-27 17:47:38"
updated: "2026-09-03 12:15:57"
category: "optimization"
lang: "en"
summary: "Deriving power-law learning-rate horizon scaling from scale self-consistency and pairing it with a local quadratic fit in log learning rate to extrapolate optimal peak learning rates from short runs."
---

The question we want to think about is: as the training horizon grows, how does the optimal learning rate change?

Scaling laws tell us that model size $N$, dataset size $D$, compute $C$, and loss often follow clean power-law relationships, such as

$$
L = L_{\infty} + A N^{-\alpha} + B C^{-\beta}.
$$

What they do not directly answer is: for a fixed model, as the training horizon $D$ grows, how does the optimal learning rate $\eta^*$ evolve? Note that $\eta^*$ here does not refer to an entire schedule shape, but rather the peak learning rate under a fixed schedule family (such as warmup-cosine decay or warmup-stable-decay).

**Does the optimal learning rate also obey its own scaling law?**

> **Motivation:** Why does it matter to know how the optimal learning rate changes with horizon for the same model? In practice, we often do not know in advance how long a model will ultimately be trained, and training on more data takes vastly longer. Understanding this relationship allows us to extrapolate the optimal learning rate from short-horizon runs to long-horizon training—saving enormous trial-and-error cost. Combined with parameterization techniques like $\mu\mathrm{P}$, it also enables reliable predictions for larger models trained on larger datasets.

> **Method:** How should we approach this? From first principles, we are often tempted to analyze a "simple" model—say, a 2-layer ReLU neural network. Unfortunately, such derivations tend to yield regime-dependent conclusions: formally valid under specific assumptions, yet leaving us unable to tell which regime real LLMs or ViTs actually inhabit during training.

Rather than forcing $\eta^*(D)$ out of a toy model that may not match the true training regime, we can step back and ask a weaker question: what structural constraints must $\eta^*(D)$ at least satisfy?

## Scale Self-Consistency and Power Laws

Just as standard scaling laws were discovered, we can sample optimal learning rates across short horizons, fit a principled functional form, and use it to guide long-horizon training.

A natural starting assumption is: **suppose the optimal learning rate depends only on $D$, and scaling the horizon to $cD$ changes $\eta^*$ by a factor depending only on $c$**:

$$
\frac{\eta^*(cD)}{\eta^*(D)} = g(c).
$$

Then it follows immediately that

$$
\begin{aligned}
\eta^*(c_1 c_2 D) &= g(c_1c_2) \eta^*(D)\\
&= g(c_1)g(c_2) \eta^*(D),
\end{aligned}
$$

which yields the functional equation

$$
g(c_1 c_2) = g(c_1)g(c_2).
$$

This looks much like linearity—specifically, a form of "multiplicative linearity." Under very mild regularity conditions (continuity, measurability, or local boundedness), any function $g$ satisfying this identity must be a power law:

$$
g(c) = c^{-\beta}.
$$

A quick way to see this is to define

$$
h(x) = \log g(e^x),
$$

which satisfies Cauchy's additive equation

$$
h(x+y) = h(x) + h(y).
$$

Taking the linear solution $h(x) = kx$, we obtain

$$
h(x) = \log g(e^x) = kx \Rightarrow g(e^x) = e^{kx} \Rightarrow g(c) = c^{k}, \quad \forall c>0.
$$

Expecting the optimal learning rate to decrease (or stay non-increasing) as the horizon grows, we set

$$
k=-\beta,\quad \beta\ge 0.
$$

Thus,

$$
\eta^*(D) =\eta^*\left(\frac{D}{D_0}D_0\right) = \left(\frac{D}{D_0}\right)^{-\beta} \eta^*(D_0) = \underbrace{\eta^*(D_0) D_0^{\beta}}_{B} D^{-\beta}.
$$

> Notice that we did **not** assume $\eta^*(D)$ is a power law. All we assumed is that multiplying the training horizon by a constant factor produces the same relative change in the optimal learning rate. The power law is a consequence of that assumption, not an input.

Taking logarithms on both sides gives

$$
\log \eta^* = \log B - \beta \log D.
$$

Once $B$ and $\beta$ are estimated, we obtain a clean relationship between $\eta^*$ and $D$.

## From Discrete Grids to a Continuous Optimum

There is still a practical catch: learning-rate sweeps are run on discrete grids. While a grid search finds the best tested point, discretization inevitably introduces error. In practice, we therefore pair horizon fitting with a smooth fit between final loss and learning rate.

Consider the final loss at a fixed horizon $D$ as a function of $\eta$, and change variables to

$$
x=\log \eta,
$$

writing

$$
L_D(\eta)=\tilde L_D(x),\qquad x=\log\eta.
$$

Assuming the curve is smooth near the optimal log learning rate $x_D^\star$, a Taylor expansion around $x_D^\star$ gives

$$
\tilde L_D(x) = \tilde L_D(x_D^\star) + \tilde L_D'(x_D^\star)(x-x_D^\star) + \frac{1}{2}\tilde L_D''(x_D^\star)(x-x_D^\star)^2+\cdots.
$$

Because $x_D^\star$ is a local minimum,

$$
\tilde L_D'(x_D^\star)=0,
$$

so the lowest-order nontrivial term is quadratic:

$$
\tilde L_D(x) \approx \tilde L_D(x_D^\star) + \frac{1}{2}\tilde L_D''(x_D^\star)(x-x_D^\star)^2.
$$

Expanding $(x-x_D^\star)^2 = x^2-2x_D^\star x+(x_D^\star)^2$, we naturally get

$$
L_D(\eta) \approx a_D(\log\eta)^2+b_D\log\eta+c_D.
$$

Its origin is completely elementary: **a second-order local approximation of $L$ in $\log\eta$ around the optimum, which immediately gives the continuous estimate $\log \eta_D^* = -\frac{b_D}{2a_D}$.**

## Practical Extrapolation Workflow

Putting both pieces together yields a simple workflow for horizon scaling of the optimal learning rate:

1. Sweep a learning-rate range across several short-horizon training runs;
2. Fit $L_D(\eta) \approx a_D(\log\eta)^2+b_D\log\eta+c_D$ at each fixed token horizon $D$ to estimate the continuous optimal learning rate $\eta_D^*$ accurately;
3. Fit $\log \eta^* = \log B - \beta \log D$ across the short-horizon optima from step 2 to extrapolate $\eta^*$ to long-horizon runs.

Note that we have not proved that the optimal learning rate *must* follow a power law with horizon—only that under the simplest scale self-consistency, a power law is practically the unique natural candidate. The real empirical question then boils down to a single parameter:

$$
\beta\overset{?}{=}0.
$$

If the answer turns out to be close to $0$, then the whole question of "how the optimal learning rate varies with training duration" resolves into a far simpler and even more useful takeaway: **$\eta^*(D)$ barely changes at all.**

## References

- Nayeon Kim, Hojin Lee, Yunju Bak, Jaesun Park, Boseop Kim (2026). [*Let's Scale Step by Step: Compute-Efficient Hyperparameter Transfer for Large-Scale Mixture-of-Experts*](https://arxiv.org/abs/2608.20061). arXiv:2608.20061.
- Johan Bjorck, Alon Benhaim, Vishrav Chaudhary, Furu Wei, Xia Song (2025). [*Scaling Optimal LR Across Token Horizons*](https://arxiv.org/abs/2409.19913). ICLR 2025.
