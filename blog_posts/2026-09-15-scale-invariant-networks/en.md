---
title: "Scale-Invariant Networks: Why Gradients Are Orthogonal to Weights"
slug: "2026-09-15-scale-invariant-networks"
date: "2026-09-15"
created: "2026-09-15 20:58:59"
updated: "2026-09-15 22:26:06"
category: "optimization"
lang: "en"
summary: "Deriving the orthogonality between gradients and weights directly from scale invariance L(cW) = L(W), and explaining why finite-step tangential SGD updates still increase weight norm and shape optimization dynamics."
---

## 1. What Is Scale Invariance?

If rescaling a group of parameters $W$ by any positive scalar leaves the loss unchanged,

$$
L(cW)=L(W),\qquad c>0,
$$

then $L$ is said to be **scale-invariant** with respect to $W$.

This means the model does not care about the magnitude $\|W\|$, only about the direction of $W$:

$$
\hat W=\frac{W}{\|W\|}.
$$

Functionally, $W$, $2W$, and $10W$ are identical.

Normalization layers naturally induce this property: for parameters followed by BatchNorm or LayerNorm, any overall rescaling is canceled out by the subsequent normalization.

## 2. Why Is the Inner Product Between Gradient and Weight Zero?

Since

$$
L(cW)=L(W),
$$

define $f(c)=L(cW)$. Because $f(c)$ is constant in $c$,

$$
\frac{df}{dc}=0.
$$

Applying the chain rule gives

$$
\frac{df}{dc} = \left\langle \nabla_{cW}L(cW),W \right\rangle.
$$

Evaluating at $c=1$:

$$
\langle \nabla_W L,W\rangle=0,
$$

Hence:

$$
\nabla_W L\perp W.
$$

The intuition is just as direct:

> If scaling parameters up or down along the direction of $W$ does not change the loss, the directional derivative of the loss along that radial direction must be $0$.

## 3. Geometric Meaning

Write the weights in polar form:

$$
W=rU,\qquad \|U\|=1.
$$

Scale invariance implies:

$$
L(rU)=L(U),
$$

so the loss ignores the radius $r$ and depends solely on the unit direction $U$. In parameter space:

- The direction along $W$ is **radial**;
- Directions orthogonal to $W$ are **tangential**.

The gradient therefore lies strictly in the tangent space:

$$
\nabla_WL = (\nabla_WL)_{\mathrm{tan}}, \qquad (\nabla_WL)_{\mathrm{rad}}=0.
$$

For an idealized scale-invariant network, we can view learning as:

> **Learning changes the direction of $W$, not its length.**

## 4. A Common Point of Confusion

Even though

$$
G\perp W,
$$

a discrete SGD step

$$
W_{t+1}=W_t-\eta G_t
$$

still increases the weight norm:

$$
\|W_{t+1}\|^2 = \|W_t\|^2+\eta^2\|G_t\|^2.
$$

Thus:

$$
G\perp W \not\Rightarrow \|W_{t+1}\|=\|W_t\|.
$$

The reason is geometric: the gradient points along the tangent plane to the sphere, and moving a finite distance along a tangent inevitably lands on a sphere of strictly larger radius.

This is why weight norm still governs optimization dynamics even when the loss function itself is scale-invariant.

## One-Sentence Summary

Scale invariance $L(cW)=L(W)$ directly implies

$$
\langle\nabla_WL,W\rangle=0,
$$

meaning gradients have zero radial component and only rotate weight directions. Yet finite-step tangential updates still alter $\|W\|$:

> **The function only cares about direction; optimization dynamics still care about scale.**
