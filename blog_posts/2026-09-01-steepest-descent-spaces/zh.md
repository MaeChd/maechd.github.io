---
title: "最速下降：参数空间与特征空间"
slug: "2026-09-01-steepest-descent-spaces"
date: "2026-09-01"
created: "2026-08-28 10:25:13"
updated: "2026-09-01 19:57:13"
category: "optimization"
lang: "zh"
summary: "从一般范数下的下降引理出发，统一理解 SGD、SignSGD 与 Muon 的参数空间几何，并进一步将最速下降推广至特征空间几何及其 Jacobian 拉回。"
---

说到最速下降，那就不得不先提及“下降”是怎么来的。在优化领域中，假设目标函数 $f$ 满足 $L$-光滑，在最熟悉的欧氏空间中，即

$$
\|\nabla f(y)-\nabla f(x)\| \le L \|y-x\|.
$$

那么我们就可以得到一个著名的引理——下降引理：

$$
f(y) \le f(x) + \langle \nabla f(x) , y-x\rangle + \frac{L}{2}\|y-x\|^2 .
$$

右侧可以理解为 $f(y)$ 的一个局部二次上界。很多优化算法，本质上都可以从“如何最小化这个上界”的角度来理解，例如梯度下降：将 $x=x_t, y = x_{t+1}$ 代入其中，我们可以得到

$$
f(x_{t+1}) \le f(x_t) + \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 .
$$

既然我们的目标是让下一步的函数值尽可能小，一个自然的选择就是直接最小化这个上界：

$$
x_{t+1} = \arg \min_{x_{t+1}} \left\{ f(x_t) + \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 \right\}.
$$

由于 $f(x_t)$ 与 $x_{t+1}$ 无关，所以本质上这个优化问题变成了：

$$
x_{t+1} = \arg \min_{x_{t+1}} \left\{ \langle \nabla f(x_t) , x_{t+1}-x_t\rangle + \frac{L}{2}\|x_{t+1}-x_t\|^2 \right\}.
$$

求导令导数为 $0$，我们可以得到：

$$
\nabla f(x_t) + L (x_{t+1} - x_t) = 0 \Rightarrow x_{t+1} = x_t - \frac{1}{L}\nabla f(x_t).
$$

这就是梯度下降由来的一个解释。

但这里其实藏着一个很容易被忽略的问题：为什么一定要使用 $L_2$ 范数？

上面的推导之所以得到普通的梯度下降，并不是因为“负梯度”天然就是唯一正确的下降方向，而是因为我们使用 $\|x-x_t\|_2^2$ 来衡量一步更新的代价。

如果我们换一种几何，事情就会发生变化。更一般地，如果我们不再限定参数空间使用 $L_2$ 范数，而是给它定义一个一般的范数 $\|\cdot\|$，那么首先需要回答一个问题：前面的下降引理还能不能成立？

注意，下降引理的推导中真正需要控制的是类似

$$
\langle \nabla f(y)-\nabla f(x),\,y-x\rangle
$$

这样的内积。

在 $L_2$ 空间中，我们可以直接利用 Cauchy–Schwarz 不等式：

$$
\langle g,\Delta\rangle \le \|g\|_2\|\Delta\|_2.
$$

但当参数空间使用一般范数 $\|\cdot\|$ 时，与它配对的就不再一定是同一个范数。为此，我们定义它的**对偶范数**：

$$
\|g\|_* = \max_{\|\Delta\|\le 1} \langle g,\Delta\rangle.
$$

从定义可以直接得到

$$
\langle g,\Delta\rangle \le \|g\|_*\|\Delta\|.
$$

因此，如果参数位移 $y-x$ 使用 $\|\cdot\|$ 衡量，那么梯度的变化自然应该使用对应的对偶范数 $\|\cdot\|_*$ 衡量。

于是，一般范数下的 $L$-光滑条件可以写成

$$
\|\nabla f(y)-\nabla f(x)\|_* \le L\|y-x\|.
$$

在这个条件下，下降引理仍然成立：

$$
f(y) \le f(x) + \langle\nabla f(x),y-x\rangle + \frac{L}{2}\|y-x\|^2.
$$

也就是说，真正发生变化的只是我们如何衡量参数空间中的“距离”。于是令

$$
\Delta_t=x_{t+1}-x_t,
$$

下一步更新就可以统一地写成

$$
\Delta_t = \arg\min_{\Delta} \left\{ \langle\nabla f(x_t),\Delta\rangle + \frac{L}{2}\|\Delta\|^2 \right\}.
$$

在 $L_2$ 几何下，由于

$$
\|\Delta\|=\|\Delta\|_2,
$$

这个问题的解恰好是

$$
\Delta_t = -\frac{1}{L}\nabla f(x_t),
$$

也就是我们熟悉的梯度下降。但如果改变第二项 $\frac{L}{2}\|\Delta\|^2$ 中的范数，那么我们对“一步更新有多大”的定义也随之改变，因此最优的 $\Delta_t$ 自然也会发生变化。

换句话说，**梯度本身没有变，变的是我们如何定义“一步走多远”；而一旦空间的几何发生改变，所谓的“最陡下降方向”也就随之改变。**

这便自然引出了最速下降。

## 最速下降

对于神经网络参数 $x$，根据前面对梯度下降的推导，我们最终需要解决的问题可以写成

$$
\arg\min_{\|\Delta\|\le \rho} \left\{ \langle \nabla f(x_t),\Delta\rangle +\frac{L}{2}\|\Delta\|^2 \right\} .
$$

记 $g_t=\nabla f(x_t)$。这个问题可以理解为：在参数空间给定的几何 $\|\cdot\|$ 下，寻找一步能够最大程度降低当前一阶近似、同时又不过度偏离当前位置的更新。关键在于，不同的范数会定义不同的“最快”。根据对偶范数的定义，

$$
\|g_t\|_*=\max_{\|v\|\le1} \langle g_t,v\rangle.
$$

因此，在线性项中，能够使下降幅度最大的单位方向由下列式子给出：

$$
v_t^\star \in \arg\max_{\|v\|\le1} \langle g_t,v\rangle .
$$

于是，最速下降更新可以直接写成

$$
\Delta_t = -\min\left\{ \frac{\|g_t\|_*}{L},\rho \right\} v_t^\star.
$$

而真正决定更新方向的，是参数空间采用了什么范数。

### $L_2$ 几何：Gradient Descent

如果参数空间采用欧氏范数（向量 $2$-范数或者矩阵 Frobenius 范数）

$$
\|\Delta\|=\|\Delta\|_2,
$$

那么它的对偶范数仍然是 $L_2$ 范数。由 Cauchy–Schwarz 不等式，

$$
\max_{\|v\|_2\le1} \langle g_t , v\rangle = \|g_t\|_2,
$$

最优方向为

$$
v_t^\star=\frac{g_t}{\|g_t\|_2}.
$$

因此在约束不活跃时，

$$
\Delta_t = -\frac{\|g_t\|_2}{L}\cdot \frac{g_t}{\|g_t\|_2} = -\frac{g_t}{L}.
$$

这就是我们熟悉的梯度下降。换句话说，负梯度之所以是“最速下降方向”，并不是因为梯度天然具有某种特殊地位，而是因为我们默认参数空间采用了欧氏几何。

### $L_\infty$ 几何：Sign Descent

如果改用

$$
\|\Delta\|_\infty,
$$

它的对偶范数为 $L_1$ 范数。此时方向问题变成

$$
\max_{\|v\|_\infty\le1} \langle g_t , v\rangle = \|g_t\|_1.
$$

由于每个坐标都满足 $|v_{t,i}|\le 1$，最优选择显然是

$$
v_{t,i}^\star = \operatorname{sign}(g_{t,i}),
$$

这正是 SignSGD 所采用的更新方向。于是在约束不活跃时，最速下降更新量为

$$
\Delta_t = -\frac{\|g_t\|_1}{L}\operatorname{sign}(g_t).
$$

### 谱范数几何：Orthogonalized Descent

当参数本身是矩阵时，还可以在矩阵空间中定义几何。设梯度矩阵 $G_t\in\mathbb{R}^{m\times n}$，并选择谱范数 $\|\Delta\|_{\mathrm{op}}=\sigma_{\max}(\Delta)$。谱范数的对偶范数是核范数：

$$
\|G_t\|_{\mathrm{nuc}}=\sum_i\sigma_i(G_t).
$$

此时最速下降方向满足

$$
V_t^\star \in \arg\max_{\|V\|_{\mathrm{op}}\le1} \langle G_t,V\rangle_F.
$$

对梯度进行 SVD：

$$
G_t=P_t\Sigma_tQ_t^\top.
$$

由 von Neumann trace inequality，

$$
\langle G_t,V\rangle_F \le \sum_i\sigma_i(G_t),
$$

而当

$$
V_t^\star=P_tQ_t^\top
$$

时恰好达到等号。因此谱范数几何下的最速下降方向也就是梯度矩阵的 polar factor。完整更新为

$$
\Delta_t = -\min\left\{ \frac{\|G_t\|_{\mathrm{nuc}}}{L}, \rho \right\} P_tQ_t^\top.
$$

如果只关注方向，则有

$$
\Delta_t\propto-P_tQ_t^\top,
$$

这正是 Muon 中 orthogonalized update 的核心形式。因此，SGD、SignSGD 与 Muon 可以放在同一个视角下理解：

| 参数空间几何 | 对偶范数 | 最速下降方向 |
| --- | --- | --- |
| $\|\cdot\|_2$ | $\|\cdot\|_2$ | $-g$ |
| $\|\cdot\|_\infty$ | $\|\cdot\|_1$ | $-\operatorname{sign}(g)$ |
| $\|\cdot\|_{\mathrm{op}}$ | $\|\cdot\|_{\mathrm{nuc}}$ | $-PQ^\top$ |

从这个角度看，所谓“梯度下降”其实只是一个更一般原则的特殊情况：

$$
v^\star \in \arg\max_{\|v\|\le1} \langle g,v\rangle.
$$

给定参数空间的几何，我们寻找单位球中与梯度最对齐的方向，再沿其反方向前进。因此更准确地说：**负梯度并不是天然的最速下降方向；只有在 $L_2$ 几何下，它才恰好是最速下降方向。** 改变参数空间的几何，最速下降方向也会随之改变。SGD、SignSGD 与 Muon，不过是这一原则在不同几何下的三个具体实例。

## 从参数空间到特征空间

到这里，我们实际上一直默认了一件事情：**一步更新到底有多大，是由参数本身的变化 $\Delta W$ 来衡量的。** 例如，对于一个矩阵参数 $W$，无论是 SGD、SignSGD 还是 Muon，我们讨论的都是

$$
\|\Delta W\|_F,\qquad \|\Delta W\|_\infty,\qquad \|\Delta W\|_{\mathrm{op}}
$$

这样的参数空间几何。但对于神经网络而言，参数本身并不是最终被使用的对象。参数之所以重要，是因为它作用在数据上产生了特征。

考虑最简单的一层线性映射

$$
H=WX,
$$

其中 $X\in\mathbb{R}^{n\times B}$ 表示输入特征，$W\in\mathbb{R}^{m\times n}$ 为参数。一次参数更新

$$
W\rightarrow W+\Delta W
$$

真正对网络产生的影响是

$$
\Delta H=\Delta W X.
$$

这立刻暴露出参数空间几何的一个问题：

> 两个大小完全相同的参数更新 $\Delta W$，作用在不同的特征 $X$ 上，可能产生完全不同大小的表示变化。

因此，也许我们真正应该约束的，并不是参数移动了多远，而是**网络的特征移动了多远**。这便从参数空间的最速下降，自然引出了特征空间的最速下降。

### Feature-space Steepest Descent

最简单地，我们可以用 Frobenius norm 衡量特征变化：

$$
\|\Delta W\|_X^2 \triangleq \frac{1}{B}\|\Delta W X\|_F^2.
$$

令输入特征的经验协方差为

$$
C_X=\frac{1}{B}XX^\top,
$$

那么

$$
\|\Delta W\|_X^2 = \operatorname{tr} \left( \Delta W C_X\Delta W^\top \right).
$$

于是原来的参数空间最速下降问题

$$
\min_{\Delta W} \left\{ \langle G,\Delta W\rangle_F + \frac{L}{2}\|\Delta W\|_F^2 \right\}
$$

变成

$$
\min_{\Delta W} \left\{ \langle G,\Delta W\rangle_F + \frac{L}{2B}\|\Delta W X\|_F^2 \right\}.
$$

对 $\Delta W$ 求导，有

$$
G+L\Delta W C_X=0.
$$

如果 $C_X$ 可逆，那么

$$
\Delta W^\star = -\frac{1}{L}G C_X^{-1}.
$$

更一般地，可以写成

$$
\Delta W^\star = -\frac{1}{L}G C_X^\dagger.
$$

一个非常有意思的东西就这样出现了：

$$
\text{Feature-space steepest descent} \quad\Longrightarrow\quad G(XX^\top)^\dagger.
$$

也就是说，一旦我们不再要求“参数变化尽可能小”，而是要求“参数所造成的特征变化尽可能小”，输入特征的协方差便会自然进入优化器。如果

$$
XX^\top\propto I,
$$

也就是当前特征已经近似 isotropic，那么

$$
G(XX^\top)^{-1}\propto G,
$$

特征空间最速下降就退化回普通的梯度下降。反过来，当不同特征方向具有完全不同的尺度或相关性时，普通梯度下降实际上是在参数空间中一视同仁地更新这些方向；而特征空间最速下降会利用 $XX^\top$ 对这些方向重新缩放。

因此，参数空间与特征空间最速下降的区别可以浓缩成一句话：

> **参数空间最速下降问的是“怎样改变参数最划算”，而特征空间最速下降问的是“怎样改变网络表示最划算”。**

更一般地，设网络中的某个表示为

$$
h(\theta),
$$

那么在当前位置附近

$$
\Delta h \approx J_\theta\Delta\theta,
$$

其中 $J_\theta=\frac{\partial h}{\partial\theta}$ 是参数到特征的 Jacobian。如果我们直接在特征空间中使用欧氏几何，那么对应的参数空间代价就是

$$
\|J_\theta\Delta\theta\|_2^2 = \Delta\theta^\top J_\theta^\top J_\theta \Delta\theta.
$$

于是最速下降变成

$$
\Delta\theta^\star = \arg\min_{\Delta\theta} \left\{ \langle g,\Delta\theta\rangle + \frac{L}{2} \Delta\theta^\top J_\theta^\top J_\theta\Delta\theta \right\},
$$

从而形式上得到

$$
\Delta\theta^\star = -\frac{1}{L} (J_\theta^\top J_\theta)^\dagger g.
$$

所以所谓的“特征空间最速下降”，本质上并不是跳出了参数空间。它实际上做的是：

> 先在 feature space 定义几何 $\longrightarrow$ 再通过 Jacobian 将这个几何 pull back 到 parameter space。

这与前面的参数空间最速下降形成了一个非常清楚的对照：

$$
\begin{aligned}
\text{Parameter-space:}\quad &\|\Delta\theta\| \\[3pt]
\text{Feature-space:}\quad &\|J_\theta\Delta\theta\|.
\end{aligned}
$$

前者直接规定参数应该怎样移动；后者先规定网络的表示应该怎样移动，再反推出参数应该怎样更新。而这也留下了一个更有意思的问题：**既然参数空间中可以选择 $L_2$、$L_\infty$、谱范数等不同几何，那么特征空间中是否也可以选择不同的几何？**

答案当然也是可以的。于是，最速下降的设计空间便从

$$
\|\Delta W\|
$$

进一步扩展为了

$$
\|\Delta W X\|_{\mathcal F},
$$

其中 $\|\cdot\|_{\mathcal F}$ 描述我们希望如何衡量一次更新所造成的 feature movement。这便是从**参数空间最速下降**走向**特征空间最速下降**的核心一步。

## 参考文献

- 苏剑林 (2026). [*为什么我们偏爱各向同性？基于最速下降的理解*](https://www.spaces.ac.cn/archives/11549). 科学空间 Blog.
- David E. Carlson, Edo Collins, Ya-Ping Hsieh, Lawrence Carin, Volkan Cevher (2015). [*Preconditioned Spectral Descent for Deep Learning*](https://papers.neurips.cc/paper_files/paper/2015/hash/f50a6c02a3fc5a3a5d4d9391f05f3efc-Abstract.html). NeurIPS 2015.
- Jeremy Bernstein, Laker Newhouse (2024). [*Old Optimizer, New Norm: An Anthology*](https://arxiv.org/abs/2409.20325). arXiv:2409.20325.
