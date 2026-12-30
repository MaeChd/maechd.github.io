---
title: "Steepest Descent: Parameter Space and Feature Space"
slug: "2026-09-01-steepest-descent-spaces"
date: "2026-09-01"
created: "2026-08-28 10:25:13"
updated: "2026-09-01 19:57:13"
category: "optimization"
lang: "en"
summary: "Starting from the descent lemma under general norms, unifying SGD, SignSGD, and Muon through parameter-space geometry, and extending steepest descent to feature space via Jacobian pullback."
---

To talk about steepest descent, we first have to revisit where "descent" comes from. In optimization, suppose the objective function $f$ is $L$-smooth. In the familiar Euclidean space, this means

$$
\|\nabla f(y)-\nabla f(x)\| \le L \|y-x\|.
$$

From this follows the well-known **descent lemma**:

$$
f(y) \le f(x) + \langle \nabla f(x) , y-x\rangle + \frac{L}{2}\|y-x\|^2 .
$$

The right-hand side can be viewed as a local quadratic upper bound on $f(y)$. Many optimization algorithms can be understood through how they minimize this upper bound. For gradient descent, substituting $x=x_t$ and $y=x_{t+1}$ gives

$$
f(x_{t+1}) \le f(x_t) + \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 .
$$

Since our goal is to make the next function value as small as possible, a natural choice is to minimize this upper bound directly:

$$
x_{t+1} = \arg \min_{x_{t+1}} \left\{ f(x_t) + \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 \right\}.
$$

Because $f(x_t)$ does not depend on $x_{t+1}$, this reduces to

$$
x_{t+1} = \arg \min_{x_{t+1}} \left\{ \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 \right\}.
$$

Setting the derivative to zero yields

$$
\nabla f(x_t) + L (x_{t+1} - x_t) = 0 \Rightarrow x_{t+1} = x_t - \frac{1}{L}\nabla f(x_t).
$$

This provides a clean derivation of gradient descent.

Yet a subtle question hides right here: **why must we use the $L_2$ norm?**

The derivation above produced ordinary gradient descent not because the negative gradient is intrinsically the only valid descent direction, but because we chose $\|x-x_t\|_2^2$ to measure the cost of a single update step.

Change the geometry, and the picture changes. More generally, if we endow the parameter space with an arbitrary norm $\|\cdot\|$ instead of restricting it to $L_2$, we first need to ask whether the descent lemma still holds.

Notice that the key quantity we need to control in deriving the descent lemma is an inner product of the form

$$
\langle \nabla f(y)-\nabla f(x),\,y-x\rangle.
$$

In $L_2$ space, we simply invoke the Cauchy–Schwarz inequality:

$$
\langle g,\Delta\rangle \le \|g\|_2\|\Delta\|_2.
$$

Under a general norm $\|\cdot\|$, however, the norm paired with it is no longer necessarily the same one. We therefore define its **dual norm**:

$$
\|g\|_* = \max_{\|\Delta\|\le 1} \langle g,\Delta\rangle.
$$

By definition, it immediately satisfies

$$
\langle g,\Delta\rangle \le \|g\|_*\|\Delta\|.
$$

Hence, if parameter displacements $y-x$ are measured in $\|\cdot\|$, gradient variations should naturally be measured in the dual norm $\|\cdot\|_*$.

The $L$-smoothness condition under a general norm then reads

$$
\|\nabla f(y)-\nabla f(x)\|_* \le L\|y-x\|,
$$

under which the descent lemma remains intact:

$$
f(y) \le f(x) + \langle\nabla f(x),y-x\rangle + \frac{L}{2}\|y-x\|^2.
$$

What changes is purely how we measure "distance" in parameter space. Setting

$$
\Delta_t=x_{t+1}-x_t,
$$

the update step takes the unified form

$$
\Delta_t = \arg\min_{\Delta} \left\{ \langle\nabla f(x_t),\Delta\rangle + \frac{L}{2}\|\Delta\|^2 \right\}.
$$

Under $L_2$ geometry, where $\|\Delta\|=\|\Delta\|_2$, the solution is precisely

$$
\Delta_t = -\frac{1}{L}\nabla f(x_t),
$$

which is standard gradient descent. Once we change the norm in $\frac{L}{2}\|\Delta\|^2$, our definition of "how large a step is" changes, and the optimal update $\Delta_t$ changes accordingly.

In other words, **the gradient itself has not changed; what changes is how we define step size—and once the geometry of the space changes, the "steepest descent direction" changes with it.**

This leads directly to steepest descent.

## Steepest Descent

For neural network parameters $x$, following the derivation above, the subproblem we solve at each step is

$$
\arg\min_{\|\Delta\|\le \rho} \left\{ \langle \nabla f(x_t),\Delta\rangle +\frac{L}{2}\|\Delta\|^2 \right\} .
$$

Write $g_t=\nabla f(x_t)$. Under the prescribed parameter-space geometry $\|\cdot\|$, we seek a step that reduces the first-order model as much as possible without straying too far from the current iterate. Different norms define different notions of "steepest." By definition of the dual norm,

$$
\|g_t\|_*=\max_{\|v\|\le1} \langle g_t,v\rangle.
$$

Thus, the unit direction achieving the greatest linear decrease is given by

$$
v_t^\star \in \arg\max_{\|v\|\le1} \langle g_t,v\rangle .
$$

The steepest descent update can then be written concisely as

$$
\Delta_t = -\min\left\{ \frac{\|g_t\|_*}{L},\rho \right\} v_t^\star.
$$

What determines the update direction is entirely the norm chosen for parameter space.

### $L_2$ Geometry: Gradient Descent

If parameter space uses the Euclidean norm (vector $\ell_2$ norm or matrix Frobenius norm),

$$
\|\Delta\|=\|\Delta\|_2,
$$

its dual norm is again the $L_2$ norm. By Cauchy–Schwarz,

$$
\max_{\|v\|_2\le1} \langle g_t , v\rangle = \|g_t\|_2,
$$

with optimal direction

$$
v_t^\star=\frac{g_t}{\|g_t\|_2}.
$$

When the trust-region constraint is inactive,

$$
\Delta_t = -\frac{\|g_t\|_2}{L}\cdot \frac{g_t}{\|g_t\|_2} = -\frac{g_t}{L}.
$$

This is ordinary gradient descent. The negative gradient is the "steepest descent direction" not by any inherent privilege of the gradient, but simply because we implicitly assumed Euclidean geometry in parameter space.

### $L_\infty$ Geometry: Sign Descent

If we switch to the infinity norm

$$
\|\Delta\|_\infty,
$$

its dual norm is the $L_1$ norm. The direction subproblem becomes

$$
\max_{\|v\|_\infty\le1} \langle g_t , v\rangle = \|g_t\|_1.
$$

Since every coordinate satisfies $|v_{t,i}|\le 1$, the optimal choice is clearly

$$
v_{t,i}^\star = \operatorname{sign}(g_{t,i}),
$$

which is exactly the update direction of SignSGD. When the constraint is inactive, the steepest descent step is

$$
\Delta_t = -\frac{\|g_t\|_1}{L}\operatorname{sign}(g_t).
$$

### Spectral-Norm Geometry: Orthogonalized Descent

When parameters are matrices, we can define geometry directly in matrix space. Let $G_t\in\mathbb{R}^{m\times n}$ be the gradient matrix, and equip the space with the spectral norm $\|\Delta\|_{\mathrm{op}}=\sigma_{\max}(\Delta)$. Its dual norm is the nuclear norm:

$$
\|G_t\|_{\mathrm{nuc}}=\sum_i\sigma_i(G_t).
$$

The steepest descent direction satisfies

$$
V_t^\star \in \arg\max_{\|V\|_{\mathrm{op}}\le1} \langle G_t,V\rangle_F.
$$

Take the SVD of the gradient:

$$
G_t=P_t\Sigma_tQ_t^\top.
$$

By von Neumann's trace inequality,

$$
\langle G_t,V\rangle_F \le \sum_i\sigma_i(G_t),
$$

with equality attained precisely when

$$
V_t^\star=P_tQ_t^\top.
$$

Hence, the steepest descent direction under spectral-norm geometry is the polar factor of the gradient matrix. The full update is

$$
\Delta_t = -\min\left\{ \frac{\|G_t\|_{\mathrm{nuc}}}{L}, \rho \right\} P_tQ_t^\top.
$$

Focusing on direction alone gives

$$
\Delta_t\propto-P_tQ_t^\top,
$$

which is the core form of Muon's orthogonalized update. SGD, SignSGD, and Muon therefore sit neatly under a single unified view:

| Parameter-Space Geometry | Dual Norm | Steepest Descent Direction |
| --- | --- | --- |
| $\|\cdot\|_2$ | $\|\cdot\|_2$ | $-g$ |
| $\|\cdot\|_\infty$ | $\|\cdot\|_1$ | $-\operatorname{sign}(g)$ |
| $\|\cdot\|_{\mathrm{op}}$ | $\|\cdot\|_{\mathrm{nuc}}$ | $-PQ^\top$ |

From this viewpoint, "gradient descent" is merely a special case of a more general principle:

$$
v^\star \in \arg\max_{\|v\|\le1} \langle g,v\rangle.
$$

Given a geometry on parameter space, we find the unit-ball direction most aligned with the gradient and step in the opposite direction. More precisely: **the negative gradient is not naturally the steepest descent direction; it only happens to be so under $L_2$ geometry.** Change the geometry, and the steepest descent direction changes with it. SGD, SignSGD, and Muon are simply three concrete instances of this principle.

## From Parameter Space to Feature Space

Up to this point, we have implicitly assumed one thing: **the size of an update is measured by the change in the parameters themselves, $\Delta W$.** For a matrix weight $W$, whether we use SGD, SignSGD, or Muon, we have been working with parameter-space geometries such as

$$
\|\Delta W\|_F,\qquad \|\Delta W\|_\infty,\qquad \|\Delta W\|_{\mathrm{op}}.
$$

For a neural network, however, parameters are not the end object being consumed. Parameters matter because they act on inputs to produce features.

Consider the simplest linear layer

$$
H=WX,
$$

where $X\in\mathbb{R}^{n\times B}$ denotes input features and $W\in\mathbb{R}^{m\times n}$ is the weight matrix. A parameter update

$$
W\rightarrow W+\Delta W
$$

actually affects the network through the feature change

$$
\Delta H=\Delta W X.
$$

This immediately exposes a limitation of parameter-space geometry:

> Two parameter updates $\Delta W$ of identical size can induce vastly different changes in representations when acting on different features $X$.

Accordingly, perhaps what we should really constrain is not how far the parameters move, but **how far the network's features move**. This leads naturally from parameter-space steepest descent to feature-space steepest descent.

### Feature-Space Steepest Descent

In the simplest case, we measure feature movement using the Frobenius norm:

$$
\|\Delta W\|_X^2 \triangleq \frac{1}{B}\|\Delta W X\|_F^2.
$$

Let the empirical covariance of the input features be

$$
C_X=\frac{1}{B}XX^\top.
$$

Then

$$
\|\Delta W\|_X^2 = \operatorname{tr} \left( \Delta W C_X\Delta W^\top \right).
$$

The parameter-space steepest descent problem

$$
\min_{\Delta W} \left\{ \langle G,\Delta W\rangle_F + \frac{L}{2}\|\Delta W\|_F^2 \right\}
$$

therefore becomes

$$
\min_{\Delta W} \left\{ \langle G,\Delta W\rangle_F + \frac{L}{2B}\|\Delta W X\|_F^2 \right\}.
$$

Taking the derivative with respect to $\Delta W$ gives

$$
G+L\Delta W C_X=0.
$$

If $C_X$ is invertible, then

$$
\Delta W^\star = -\frac{1}{L}G C_X^{-1}.
$$

More generally, using the pseudoinverse,

$$
\Delta W^\star = -\frac{1}{L}G C_X^\dagger.
$$

Something remarkable emerges immediately:

$$
\text{Feature-space steepest descent} \quad\Longrightarrow\quad G(XX^\top)^\dagger.
$$

Once we shift from demanding "small parameter change" to demanding "small feature change induced by the parameters," the input feature covariance enters the optimizer automatically. If

$$
XX^\top\propto I,
$$

meaning the features are already approximately isotropic, then

$$
G(XX^\top)^{-1}\propto G,
$$

and feature-space steepest descent reduces back to ordinary gradient descent. Conversely, when different feature directions have very different scales or strong correlations, ordinary gradient descent treats them uniformly in parameter space, whereas feature-space steepest descent rescales them via $XX^\top$.

The distinction between the two perspectives can be distilled into one sentence:

> **Parameter-space steepest descent asks "what is the most cost-effective way to change the parameters?" whereas feature-space steepest descent asks "what is the most cost-effective way to change the network's representations?"**

More generally, let $h(\theta)$ denote some intermediate representation in the network. Locally around $\theta$,

$$
\Delta h \approx J_\theta\Delta\theta,
$$

where $J_\theta=\frac{\partial h}{\partial\theta}$ is the Jacobian from parameters to features. Using Euclidean geometry in feature space induces the parameter-space cost

$$
\|J_\theta\Delta\theta\|_2^2 = \Delta\theta^\top J_\theta^\top J_\theta \Delta\theta.
$$

The steepest descent subproblem becomes

$$
\Delta\theta^\star = \arg\min_{\Delta\theta} \left\{ \langle g,\Delta\theta\rangle + \frac{L}{2} \Delta\theta^\top J_\theta^\top J_\theta\Delta\theta \right\},
$$

yielding formally

$$
\Delta\theta^\star = -\frac{1}{L} (J_\theta^\top J_\theta)^\dagger g.
$$

Thus, "feature-space steepest descent" does not actually leave parameter space. What it really does is:

> Define a geometry in feature space $\longrightarrow$ pull it back to parameter space via the Jacobian.

This sets up a crisp contrast with parameter-space steepest descent:

$$
\begin{aligned}
\text{Parameter-space:}\quad &\|\Delta\theta\| \\[3pt]
\text{Feature-space:}\quad &\|J_\theta\Delta\theta\|.
\end{aligned}
$$

The former directly prescribes how parameters should move; the latter first prescribes how representations should move and then pulls that back to deduce how parameters ought to update. And this raises an even more intriguing question: **just as we can choose $L_2$, $L_\infty$, or spectral geometry in parameter space, can we also choose different geometries in feature space?**

Of course we can. The design space of steepest descent thus expands from

$$
\|\Delta W\|
$$

to

$$
\|\Delta W X\|_{\mathcal F},
$$

where $\|\cdot\|_{\mathcal F}$ specifies how we wish to measure the feature movement caused by an update. This is the key step from **parameter-space steepest descent** to **feature-space steepest descent**.

## References

- Jianlin Su (2026). [*Why Do We Prefer Isotropy? Understanding via Steepest Descent (为什么我们偏爱各向同性？基于最速下降的理解)*](https://www.spaces.ac.cn/archives/11549). Scientific Spaces Blog.
- David E. Carlson, Edo Collins, Ya-Ping Hsieh, Lawrence Carin, Volkan Cevher (2015). [*Preconditioned Spectral Descent for Deep Learning*](https://papers.neurips.cc/paper_files/paper/2015/hash/f50a6c02a3fc5a3a5d4d9391f05f3efc-Abstract.html). NeurIPS 2015.
- Jeremy Bernstein, Laker Newhouse (2024). [*Old Optimizer, New Norm: An Anthology*](https://arxiv.org/abs/2409.20325). arXiv:2409.20325.
