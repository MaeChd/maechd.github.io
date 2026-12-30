---
title: "尺度不变网络：为什么梯度与权重正交"
slug: "2026-09-15-scale-invariant-networks"
date: "2026-09-15"
created: "2026-09-15 20:58:59"
updated: "2026-09-15 22:26:06"
category: "optimization"
lang: "zh"
summary: "由尺度不变性 L(cW)=L(W) 直接推导梯度与权重正交的几何性质，并解释为何有限步长的切向 SGD 更新仍会增大权重范数并影响优化动力学。"
---

## 1. 什么是尺度不变？

如果对某组参数 $W$，整体缩放不会改变 loss：

$$
L(cW)=L(W),\qquad c>0,
$$

那么称 $L$ 关于 $W$ 是尺度不变的（scale-invariant）。

这意味着模型真正关心的不是 $\|W\|$，而是 $W$ 的方向：

$$
\hat W=\frac{W}{\|W\|}.
$$

因此 $W,2W,10W$ 在函数意义上是等价的。

Normalization 往往会产生这种性质：例如某些经过 BatchNorm / LayerNorm 的参数，其整体尺度会被后续归一化抵消。

## 2. 为什么梯度与权重内积为 $0$？

因为

$$
L(cW)=L(W),
$$

令 $f(c)=L(cW)$。$f(c)$ 是常数，所以

$$
\frac{df}{dc}=0.
$$

利用链式法则：

$$
\frac{df}{dc} = \left\langle \nabla_{cW}L(cW),W \right\rangle.
$$

在 $c=1$ 时：

$$
\langle \nabla_W L,W\rangle=0,
$$

因此：

$$
\nabla_W L\perp W.
$$

直观上也很简单：

> 如果沿着 $W$ 的方向放大或缩小参数不会改变 loss，那么 loss 在这个径向方向上的导数必然为 $0$。

## 3. 几何上意味着什么？

将权重写成极坐标形式：

$$
W=rU,\qquad \|U\|=1.
$$

尺度不变意味着：

$$
L(rU)=L(U).
$$

所以 loss 不关心半径 $r$，只关心方向 $U$。参数空间中：

- $W$ 方向是径向；
- 与 $W$ 正交的方向是切向。

因此梯度只能存在于切空间：

$$
\nabla_WL = (\nabla_WL)_{\mathrm{tan}},
$$

而

$$
(\nabla_WL)_{\mathrm{rad}}=0.
$$

所以对于理想尺度不变网络，可以理解为：

> **学习本质上是在改变 $W$ 的方向，而不是长度。**

## 4. 一个容易混淆的点

虽然

$$
G\perp W,
$$

但 SGD 更新

$$
W_{t+1}=W_t-\eta G_t
$$

仍然会让 norm 增大：

$$
\|W_{t+1}\|^2 = \|W_t\|^2+\eta^2\|G_t\|^2.
$$

所以：

$$
G\perp W \not\Rightarrow \|W_{t+1}\|=\|W_t\|.
$$

原因是：梯度是球面的切线方向，但沿切线走一个有限步之后，会落到半径更大的球面上。

这也是为什么即使 loss 本身尺度不变，weight norm 仍然会影响优化动力学。

## 一句话总结

尺度不变 $L(cW)=L(W)$ 直接推出

$$
\langle\nabla_WL,W\rangle=0,
$$

即梯度天然没有径向分量，只负责改变权重方向。但有限步长的切向更新仍然会改变 $\|W\|$，因此：

> **函数层面只关心方向，优化动力学仍然关心尺度。**
