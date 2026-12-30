---
title: "Hyperball 引发的思考"
slug: "2026-09-01-hyperball-effective-lr"
date: "2026-09-01"
created: "2026-09-01 11:13:24"
updated: "2026-09-01 12:12:22"
category: "optimization"
lang: "zh"
summary: "对比 MuonWD 与 Hyperball（MuonH）的范数约束，推导单步角度变化与 small-angle angular effective learning rate，并联系 ELR collapse 现象。"
---

记梯度为 $G_t$，动量为 $M_{t+1}=\beta M_t+(1-\beta)G_t$，并将经过 Nesterov 动量与 Newton–Schulz 正交化后的 Muon 更新统一记为

$$
D_t=\operatorname{Muon}(G_t,M_t).
$$

则标准 MuonWD 的更新为

$$
W_{t+1} = (1-\eta_t\lambda)W_t-\eta_tD_t.
$$

而 [Wen et al. (2026)](https://arxiv.org/abs/2606.16899) 提出的 Hyperball（MuonH）首先将更新量归一化到当前参数的 Frobenius norm，再将更新后的参数投影回同一 Frobenius sphere：

$$
\begin{aligned}
\widetilde W_{t+1} &= W_t-\eta_tD_t\frac{\|W_t\|_F}{\|D_t\|_F},\\
W_{t+1} &= \widetilde W_{t+1} \frac{\|W_t\|_F}{\|\widetilde W_{t+1}\|_F}.
\end{aligned}
$$

因此，两者使用的更新方向 $D_t$ 完全一致，核心区别只在于：MuonWD 通过 weight decay 间接控制参数范数，而 Hyperball 直接约束 $\|W_t\|_F$ 保持不变。

## 为什么同时约束 Update Norm 与 Parameter Norm？

那么，一个自然的问题是：**Hyperball 为什么要同时约束 update norm 和 parameter norm？**

直觉上，它想消除参数尺度变化对实际优化步长的干扰。对于普通 MuonWD，即使 nominal learning rate $\eta_t$ 不变，$\|W_t\|_F$ 与 $\|D_t\|_F$ 仍会随训练发生变化，因此同样的 $\eta_t$ 未必对应同样强度的参数方向变化。Hyperball 则显式固定 $\|W_t\|_F$，并将每一步更新缩放到与 $\|W_t\|_F$ 同一尺度，从而试图让 learning rate 更直接地控制参数在 Frobenius sphere 上的运动。

## 角度步长与 Effective Learning Rate

这也自然引出了 [Xiao et al. (2026)](https://arxiv.org/abs/2607.22444) 这篇论文关心的量：**真正有效的学习率，究竟应该由 nominal learning rate 决定，还是应该由参数实际发生的 angular motion 决定？**

记一步更新前后的夹角为

$$
\Delta\phi_t=\angle(W_t,W_{t+1}).
$$

考虑统一的更新形式

$$
W_{t+1}=\alpha_tW_t-\eta_tU_t,
$$

其中 $\alpha_t=1-\eta_t\lambda$ 可以包含 weight decay。进一步记参数与更新方向的余弦相似度为

$$
c_t= \frac{\langle W_t,U_t\rangle_F}{\|W_t\|_F\|U_t\|_F}.
$$

将 $U_t$ 分解为沿 $W_t$ 的径向分量和与其正交的切向分量，则

$$
\|U_t^\perp\|_F = \|U_t\|_F\sqrt{1-c_t^2}.
$$

因此一步更新后，沿原参数方向的分量为

$$
\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F,
$$

而真正导致参数发生旋转的正交分量大小为

$$
\eta_t\|U_t\|_F\sqrt{1-c_t^2}.
$$

于是有

$$
\tan\Delta\phi_t = \frac{\eta_t\|U_t\|_F\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

在单步旋转较小，即 $\Delta\phi_t\ll1$ 时，利用 $\tan \Delta\phi_t\approx\Delta\phi_t$，得到

$$
\Delta\phi_t \approx \frac{\eta_t\|U_t\|_F\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

[Xiao et al. (2026)](https://arxiv.org/abs/2607.22444) 进一步定义 small-angle angular effective learning rate：

$$
\eta^{\phi}_{\mathrm{eff},t} := \frac{\Delta\phi_t}{\|U_t\|_F} \approx \frac{\eta_t\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

这个定义可以理解为：**单位 optimizer update magnitude 最终带来了多大的参数角度变化。**

特别地，当更新与参数近似正交，即 $c_t\approx 0$ 时，

$$
\Delta\phi_t \approx \frac{\eta_t\|U_t\|_F}{\alpha_t\|W_t\|_F}, \qquad \eta^{\phi}_{\mathrm{eff},t} \approx \frac{\eta_t}{\alpha_t\|W_t\|_F}.
$$

这也说明 Hyperball 为什么同时控制 parameter norm 和 update norm：如果进一步使 $\|U_t\|_F$ 与 $\|W_t\|_F$ 保持同一尺度，并且没有额外的 weight decay，即 $\alpha_t=1$，那么便近似有 $\Delta\phi_t\approx\eta_t$。

换句话说，Hyperball 试图让 nominal learning rate $\eta_t$ 尽可能直接地对应参数真正发生的 angular step。

## 从 Hyperball 到 ELR Collapse

于是，更进一步地，一个意料之外但又情理之中的问题是：**假如不同优化方法产生的更新量、参数范数甚至 nominal learning rate 都存在巨大差异，但它们的 effective learning rate 保持一致，那么它们的 loss dynamics 是否也会趋于一致？**

最近的工作 [Liu et al. (2026)](https://arxiv.org/abs/2608.24814) 正面研究了这个问题。作者发现了一个相当显著的 **ELR collapse** 现象：当不同训练 run 的 effective learning rate 被匹配后，即使它们对应的 learning rate 与 parameter norm 轨迹明显不同，训练 loss 仍然可以高度重合；这一现象在不同 optimizer、model architecture、dataset 与 model scale 下均具有较强稳定性。

换句话说，许多表面上截然不同的优化策略，可能并不是通过完全不同的机制影响 loss，而是在以不同方式塑造同一个更底层的动力学量——effective learning rate。

## 参考文献

- Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, Percy Liang (2026). [*Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*](https://arxiv.org/abs/2606.16899). arXiv:2606.16899.
- Yihao Xiao, Jialong Sun, Zitian Gao, Zeming Wei, Chutian Wang, Ran Tao, Jiaye Teng, Bryan Dai (2026). [*Hyperball May Not Be a Free Lunch*](https://arxiv.org/abs/2607.22444). arXiv:2607.22444.
- Zihan Liu, Ruiheng Zheng, Shaobo Zhang, Changxin Tian, Kunlong Chen, Zhiqiang Zhang, Lei Wu (2026). [*Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining*](https://arxiv.org/abs/2608.24814). arXiv:2608.24814.
