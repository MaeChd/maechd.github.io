---
title: "Reflections on Hyperball Optimization"
slug: "2026-09-01-hyperball-effective-lr"
date: "2026-09-01"
created: "2026-09-01 11:13:24"
updated: "2026-09-01 12:12:22"
category: "optimization"
lang: "en"
summary: "Comparing norm control in MuonWD vs. Hyperball (MuonH), deriving the per-step angular motion and small-angle angular effective learning rate, and connecting them to ELR collapse."
---

Let $G_t$ denote the gradient, $M_{t+1}=\beta M_t+(1-\beta)G_t$ the momentum, and denote the Muon update after Nesterov momentum and Newton–Schulz orthogonalization compactly by

$$
D_t=\operatorname{Muon}(G_t,M_t).
$$

Standard MuonWD updates weights via

$$
W_{t+1} = (1-\eta_t\lambda)W_t-\eta_tD_t.
$$

By contrast, Hyperball (MuonH), proposed by [Wen et al. (2026)](https://arxiv.org/abs/2606.16899), first rescales the update to match the current parameter's Frobenius norm, and then projects the updated parameter back onto the same Frobenius sphere:

$$
\begin{aligned}
\widetilde W_{t+1} &= W_t-\eta_tD_t\frac{\|W_t\|_F}{\|D_t\|_F},\\
W_{t+1} &= \widetilde W_{t+1} \frac{\|W_t\|_F}{\|\widetilde W_{t+1}\|_F}.
\end{aligned}
$$

Both methods therefore share the exact same update direction $D_t$. The key difference lies purely in norm control: MuonWD regulates the parameter norm indirectly through weight decay, whereas Hyperball explicitly holds $\|W_t\|_F$ constant.

## Why Constrain Both Update Norm and Parameter Norm?

A natural question follows: **why does Hyperball constrain both the update norm and the parameter norm simultaneously?**

Intuitively, it aims to eliminate interference from drifting parameter scales on the actual optimization step size. In ordinary MuonWD, even when the nominal learning rate $\eta_t$ is fixed, $\|W_t\|_F$ and $\|D_t\|_F$ evolve over training, so the same $\eta_t$ need not produce the same amount of directional change in the weights. Hyperball explicitly fixes $\|W_t\|_F$ and scales each update to the same magnitude as $\|W_t\|_F$, attempting to make the learning rate govern motion on the Frobenius sphere directly.

## Angular Motion and Effective Learning Rate

This leads directly to the central quantity studied by [Xiao et al. (2026)](https://arxiv.org/abs/2607.22444): **should the truly effective learning rate be characterized by the nominal learning rate, or by the actual angular motion experienced by the parameters?**

Let the rotation angle induced by one update step be

$$
\Delta\phi_t=\angle(W_t,W_{t+1}).
$$

Consider the unified update form

$$
W_{t+1}=\alpha_tW_t-\eta_tU_t,
$$

where $\alpha_t=1-\eta_t\lambda$ may absorb weight decay. Let the cosine similarity between the parameter and the update direction be

$$
c_t= \frac{\langle W_t,U_t\rangle_F}{\|W_t\|_F\|U_t\|_F}.
$$

Decomposing $U_t$ into its radial component along $W_t$ and its orthogonal tangential component gives

$$
\|U_t^\perp\|_F = \|U_t\|_F\sqrt{1-c_t^2}.
$$

After one step, the component along the original parameter direction has magnitude

$$
\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F,
$$

while the orthogonal component responsible for rotating the parameter has magnitude

$$
\eta_t\|U_t\|_F\sqrt{1-c_t^2}.
$$

Hence

$$
\tan\Delta\phi_t = \frac{\eta_t\|U_t\|_F\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

When the per-step rotation is small ($\Delta\phi_t\ll 1$), using $\tan \Delta\phi_t\approx\Delta\phi_t$ yields

$$
\Delta\phi_t \approx \frac{\eta_t\|U_t\|_F\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

[Xiao et al. (2026)](https://arxiv.org/abs/2607.22444) further define the **small-angle angular effective learning rate**:

$$
\eta^{\phi}_{\mathrm{eff},t} := \frac{\Delta\phi_t}{\|U_t\|_F} \approx \frac{\eta_t\sqrt{1-c_t^2}}{\alpha_t\|W_t\|_F-\eta_tc_t\|U_t\|_F}.
$$

This quantity can be interpreted as: **how much angular change in the parameters is produced per unit of optimizer update magnitude.**

In particular, when the update is nearly orthogonal to the weights ($c_t\approx 0$),

$$
\Delta\phi_t \approx \frac{\eta_t\|U_t\|_F}{\alpha_t\|W_t\|_F}, \qquad \eta^{\phi}_{\mathrm{eff},t} \approx \frac{\eta_t}{\alpha_t\|W_t\|_F}.
$$

This explains why Hyperball controls both parameter norm and update norm: if we keep $\|U_t\|_F$ matched to $\|W_t\|_F$ with no separate weight decay ($\alpha_t=1$), then $\Delta\phi_t\approx\eta_t$.

In other words, Hyperball seeks to make the nominal learning rate $\eta_t$ correspond as directly as possible to the actual angular step taken by the weights.

## From Hyperball to ELR Collapse

Taking this one step further brings up an unexpected yet natural question: **if different optimization methods have vastly different update magnitudes, parameter norms, or even nominal learning rates, yet share the same effective learning rate, will their loss dynamics converge to the same trajectory as well?**

Recent work by [Liu et al. (2026)](https://arxiv.org/abs/2608.24814) investigates this directly and uncovers a striking **ELR collapse** phenomenon: once the effective learning rate is matched across training runs, their training loss curves align closely—even when their nominal learning rate and parameter norm trajectories differ substantially. Moreover, this collapse holds consistently across optimizers, model architectures, datasets, and model scales.

Put differently, many outwardly distinct optimization recipes may not influence the loss through completely different mechanisms, but rather by shaping the same underlying dynamical quantity—the effective learning rate—in different ways.

## References

- Kaiyue Wen, Xingyu Dang, Kaifeng Lyu, Tengyu Ma, Percy Liang (2026). [*Fantastic Pretraining Optimizers and Where to Find Them II: Hyperball Optimization*](https://arxiv.org/abs/2606.16899). arXiv:2606.16899.
- Yihao Xiao, Jialong Sun, Zitian Gao, Zeming Wei, Chutian Wang, Ran Tao, Jiaye Teng, Bryan Dai (2026). [*Hyperball May Not Be a Free Lunch*](https://arxiv.org/abs/2607.22444). arXiv:2607.22444.
- Zihan Liu, Ruiheng Zheng, Shaobo Zhang, Changxin Tian, Kunlong Chen, Zhiqiang Zhang, Lei Wu (2026). [*Effective Learning Rate Governs Loss Dynamics in Language Model Pretraining*](https://arxiv.org/abs/2608.24814). arXiv:2608.24814.
