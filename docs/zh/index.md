<div class="profile" markdown="block">

<figure class="profile-photo" markdown="block">

![昌达](../img/me_v2.jpg)

<figcaption><em>2024 年，在西藏林芝的快乐时光</em></figcaption>
</figure>

<div class="profile-heading" markdown="block">

# 昌 达 <small>Da Chang</small>

**中国科学院深圳先进技术研究院 · 三年级博士候选人**

</div>

<div class="profile-details" markdown="block">

我的导师是 [Huihui Zhou](https://scholar.google.com/citations?user=c2mrU24AAAAJ&hl=en) 研究员。我与 [Ganzhao Yuan](https://scholar.google.com/citations?user=-mDAbWQAAAAJ&hl=en) 副教授合作。我的研究主要围绕大模型训练展开，一方面从更新几何、曲率结构与训练动力学等角度理解优化算法的内在机制，另一方面关注 GPU/NPU 集群上的高性能训练，通过底层算子、计算图与分布式执行优化提升训练效率。

<span class="research-label">研究方向</span> 大模型训练动力学 · 算子优化 · 分布式训练系统

<p class="profile-links" markdown="span">
[简历](../pdf/da_chang_cv.pdf)
[GitHub](https://github.com/MaeChd)
[Google Scholar](https://scholar.google.com/citations?user=glTBszIAAAAJ&hl=zh-CN)
[changda24@mails.ucas.ac.cn](mailto:changda24@mails.ucas.ac.cn)
</p>

</div>
</div>

## 教育经历

<dl class="education-list">
  <div>
    <dt>
      <strong><a href="https://www.siat.ac.cn/">中国科学院深圳先进技术研究院</a></strong>
      <span class="education-date">2024.9 – 至今</span>
    </dt>
    <dd>模式识别与智能系统（PRIS）博士在读 · <a href="https://www.pcl.ac.cn/">鹏城实验室</a>联合培养（2025.7 至今）</dd>
  </div>
  <div>
    <dt>
      <span><strong>中南大学</strong>，自动化学院</span>
      <span class="education-date">2020.9 – 2024.6</span>
    </dt>
    <dd>智能科学与技术 · 工学学士</dd>
  </div>
</dl>

---

## 动态 / News {#news}
- **2026-12** — *Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts* 入选 **ICLR 2027**。
- **2026-08** — 卓驭（原大疆车载）训练与推理实习生，深圳（2026 年 8 月至 2027 年 2 月）。
- **2026-07** — 研究报告 *Muse: Representation Geometry of Muon Beyond Normalized Momentum* 发布。
- **2026-03** — 预印本 *MuonEq: Balancing Before Orthogonalization with Lightweight Equilibration* 发布。
- **2026-01** — *KG-SAM: Injecting Anatomical Knowledge into Segment Anything Models via Conditional Random Fields* 入选 **ICASSP 2026 Oral**。
- **2025-11** — *Calibrating and Rotating: A Unified Framework for Weight Conditioning in PEFT* 入选 **AAAI 2026**。 
- **2025-09** — 预印本 *On the Convergence of Muon and Beyond* 发布。  
- **2025-09** — *MGUP: A Momentum-Gradient Alignment Update Policy for Stochastic Optimization* 入选 **NeurIPS 2025 Spotlight**。
- **2025-07** — 我开始了博士第二年在鹏城实验室的学习。
- **2024-09** — 我开启了博士第一年在中国科学院大学雁栖湖校区的学习。  
- **2024-08** — 本科毕业设计*Mixed Text Recognition with Efficient Parameter Fine-Tuning and Transformer* 入选 **ICONIP 2024**。
- **2024-06** — 我从中南大学自动化学院毕业.
- **2024-06** — 我的本科毕业论文获得优秀论文评价。
---

## 项目经验

<div class="pub-list">

<div class="pub-item">
  <strong>Distributed Muon-based Training on a SuperPod(128 NPUs)</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>
  </div>
  <div>
    基于 Megatron 和 MindSpeed 将 Muon 接入 MoE 专家并行。
    <strong>(i) 优化专家更新与正交化内核</strong>，按专家重组张量并行分片，以单个专家的矩阵尺寸缩放学习率，并批量执行 Newton–Schulz 正交化。
    FuseMuon 用 Triton 融合矩阵乘、缩放和残差加法，支持 Gram 矩阵三角分块与镜像写回，并交替复用两块迭代缓冲区。
    <strong>(ii) 重构 Muon ZeRO 分片与通信</strong>，在数据并行组内以完整参数为单位分片，用 ReduceScatter 聚合梯度，由持有参数的 rank 完成正交化，再用 AllGather 同步更新后的参数。
    在 32 张 NPU 上完成 120 亿 token 的 Muon ZeRO 预训练验证。相比逐元素分片，优化器内部更新耗时从 194.93 ms 降至 10.19 ms，单步训练耗时下降约 6.4%。
  </div>
</div>

</div>

## 代表论文

### 近期研究 {#recent-research}

<div class="pub-list">

<div class="pub-item">
  <strong>MuonEq: Balancing Before Orthogonalization with Lightweight Equilibration</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>, Qiankun Shi, Lvgang Zhang, Yu Li, Ruijie Zhang, Yao Lu, Yongxiang Liu, Ganzhao Yuan
  </div>
  <span class="meta">
    Under review · arXiv 2026.3 ·
    <a href="https://arxiv.org/pdf/2603.28254" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/MaeChd/muon-eq" target="_blank" rel="noopener">Code</a>
  </span>
  <div class="summary">
    （OpenAI 创始成员、Anthropic 预训练研究员 Andrej Karpathy 在 <a href="https://github.com/karpathy/nanochat/commit/4e014d31b1d57a6c7f38c5db578a2292bc7c3429" target="_blank" rel="noopener">nanochat</a> 中采用了我们的<span class="text-red">先行均衡，再正交化的 MuonEq-R 方法</span>。）
  </div>
</div>

<div class="pub-item">
  <strong>On the Convergence of Muon and Beyond</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>, Yongxiang Liu, Ganzhao Yuan
  </div>
  <span class="meta">
    Under review · arXiv 2025.9 ·
    <a href="https://arxiv.org/pdf/2509.15816" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/MaeChd/MUON-MVR" target="_blank" rel="noopener">Code</a>
  </span>
</div>

</div>

### 已发表论文 {#published-papers}

<div class="pub-list">

<div class="pub-item">
  <strong>Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts</strong>
  <div class="authors">
    Di He, Pengxiang Li, <span class="author-me">Da Chang</span>, Qingyan Meng, Lu Yin, Shiwei Liu
  </div>
  <span class="meta">
    <span class="text-blue"><i>ICLR 2027</i></span> ·
    <a href="https://arxiv.org/pdf/2610.01153" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/hed-ucas/LOOM" target="_blank" rel="noopener">Code</a>
  </span>
</div>

<div class="pub-item">
  <strong>KG-SAM: Injecting Anatomical Knowledge into Segment Anything Models via Conditional Random Fields</strong>
  <div class="authors">
    Yu Li, <span class="author-me">Da Chang</span>, Xi Xiao
  </div>
  <span class="meta">
    <span class="text-blue"><i>ICASSP 2026 Oral</i></span> ·
    <span class="text-yellow"><i>CCF B</i></span> ·
    <a href="https://arxiv.org/abs/2509.21750" target="_blank" rel="noopener">PDF</a>
  </span>
</div>

<div class="pub-item">
  <strong>Calibrating and Rotating: A Unified Framework for Weight Conditioning in PEFT</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>, Peng Xue, Yu Li, Yongxiang Liu, Pengxiang Xu, Shixun Zhang
  </div>
  <span class="meta">
    <span class="text-blue"><i>AAAI 2026</i></span> ·
    <span class="text-red"><i>CCF A</i></span> ·
    <a href="https://arxiv.org/pdf/2511.00051" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/MaeChd/SORA" target="_blank" rel="noopener">Code</a>
  </span>
</div>

<div class="pub-item">
  <strong>MGUP: A Momentum-Gradient Alignment Update Policy for Stochastic Optimization</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>, Ganzhao Yuan
  </div>
  <span class="meta">
    <span class="text-blue"><i>NeurIPS 2025</i></span> ·
    <span class="text-red"><i>Spotlight (Top 3%)</i></span> ·
    <span class="text-red"><i>CCF A</i></span> ·
    <a href="https://openreview.net/pdf?id=TDFSKAspoQ" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/MaeChd/MGUP" target="_blank" rel="noopener">Code</a>
  </span>
</div>

<div class="pub-item">
  <strong>Mixed Text Recognition with Efficient Parameter Fine-Tuning and Transformer</strong>
  <div class="authors">
    <span class="author-me">Da Chang*</span>, Yu Li*
  </div>
  <span class="meta">(*: Equal contribution)</span>
  <span class="meta">
    <strong>Undergraduate Graduation Project</strong> /
    <span class="text-blue"><i>ICONIP 2024</i></span> ·
    <span class="text-green"><i>CCF C</i></span> ·
    <a href="https://arxiv.org/pdf/2404.12734" target="_blank" rel="noopener">PDF</a> ·
    <a href="https://github.com/MaeChd/DLoRA-TrOCR" target="_blank" rel="noopener">Code</a>
  </span>
</div>

</div>

---
## 研究报告

<div class="pub-list">
<div class="pub-item">
  <strong>Muse: Representation Geometry of Muon Beyond Normalized Momentum</strong>
  <div class="authors">
    <span class="author-me">Da Chang*</span>, Qiankun Shi*, Lvgang Zhang*, Di He, Yaoshuai Ma, Ganzhao Yuan, Yongxiang Liu
  </div>
  <span class="meta">
    研究报告 · arXiv 2026.7 ·
    <a href="https://arxiv.org/pdf/2607.14536" target="_blank" rel="noopener">PDF</a>
  </span>
</div>
</div>

---
## 学术服务

同行评审机制面临困境，但仍有人认真对待每一次审稿。

- **会议审稿人：** ICML ’27、ICLR ’27、AAAI ’27、NeurIPS ’26、ICML ’26
- **期刊审稿人：** TPAMI（2025、2026）

---

## 荣誉与奖励

- 第八届全国大学生生物医学工程创新设计竞赛 **二等奖**，2023  
- 第九届全国大学生统计建模竞赛 **三等奖**，2023  
- **中南大学二等优秀奖学金（前 15%）**，2023  
- **“山河智能奖学金”二等奖学金（前 5%）**，2022  
- **中南大学一等奖学金（前 5%）**，2022

---

## 科研之外 {#fun-facts}

- 我喜欢《三体》，一直记得里面这句话：“失去人性，失去很多；失去兽性，失去一切。” ![](../img/three-suns.svg){ .interest-icon }
- 平时喜欢听许嵩的歌。 ![](../img/music-notes.svg){ .interest-icon }
- 我喜欢大自然，尤其是高山和一眼望不到头的草原。 ![](../img/mountain-meadow.svg){ .interest-icon }

---

## 访客

<!-- <div id="visit-map"></div> -->
<!-- <a href="https://mapmyvisitors.com/web/1c0fh"  title="Visit tracker"><img src="https://mapmyvisitors.com/map.png?d=GJ-YeVhSXGG7UloYgc5FBWrsxNV1Nq0n-gAWy_7wmvU&cl=ffffff" /></a> -->
<figure class="vis-center">
  <a href="https://mapmyvisitors.com/web/1c0fh" title="Visit tracker">
    <img src="https://mapmyvisitors.com/map.png?d=GJ-YeVhSXGG7UloYgc5FBWrsxNV1Nq0n-gAWy_7wmvU&cl=ffffff" alt="Visitors map">
  </a>
  <figcaption style="opacity:.75; font-size:.9em; margin-top:.25rem;">
    Visitors map (powered by mapmyvisitors.com)
  </figcaption>
</figure>
