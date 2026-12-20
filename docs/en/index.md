<div class="profile" markdown="block">

<figure class="profile-photo" markdown="block">

![Da Chang](../img/me_v2.jpg)

<figcaption><em>Happy times in Nyingchi, Tibet, 2024</em></figcaption>
</figure>

<div class="profile-heading" markdown="block">

# Da Chang

**Third-year PhD candidate, Shenzhen Institute of Advanced Technology, Chinese Academy of Sciences**

</div>

<div class="profile-details" markdown="block">

My advisor is Professor [Huihui Zhou](https://scholar.google.com/citations?user=c2mrU24AAAAJ&hl=en). I collaborate with Associate Professor [Ganzhao Yuan](https://scholar.google.com/citations?user=-mDAbWQAAAAJ&hl=en). I study optimization in large-model training through update geometry, curvature structure, and training dynamics. I also optimize compute kernels, computation graphs, and distributed execution to speed up training on GPU and NPU&nbsp;clusters.

<span class="research-label">Research</span> Large-model training dynamics · Kernel optimization · Distributed training systems

<p class="profile-links" markdown="span">
[CV](../pdf/da_chang_cv.pdf)
[GitHub](https://github.com/MaeChd)
[Google Scholar](https://scholar.google.com/citations?user=glTBszIAAAAJ&hl=en)
[changda24@mails.ucas.ac.cn](mailto:changda24@mails.ucas.ac.cn)
</p>

</div>
</div>

## Education

<dl class="education-list">
  <div>
    <dt>
      <span><strong><a href="https://www.siat.ac.cn/">Shenzhen Institute of Advanced Technology</a></strong>, Chinese Academy of Sciences</span>
      <span class="education-date">2024.9 – Present</span>
    </dt>
    <dd>PhD candidate in Pattern Recognition and Intelligent Systems · Joint training with <a href="https://www.pcl.ac.cn/">Pengcheng Laboratory</a> since 2025.7</dd>
  </div>
  <div>
    <dt>
      <span><strong>Central South University</strong>, School of Automation</span>
      <span class="education-date">2020.9 – 2024.6</span>
    </dt>
    <dd>B.Eng. in Intelligent Science and Technology</dd>
  </div>
</dl>

---

## News {#news}
- **2026-12** — *Looping Beyond Twice: A Scalable Recipe for Looped Mixture-of-Experts* accepted at **ICLR 2027**.
- **2026-08** — Training & Inference Intern at ZYT (formerly DJI Automotive), Shenzhen (Aug 2026–Feb 2027).
- **2026-07** — Research report *Muse: Representation Geometry of Muon Beyond Normalized Momentum* posted.
- **2026-03** — Preprint *MuonEq: Balancing Before Orthogonalization with Lightweight Equilibration* posted.  
- **2026-01** — *KG-SAM: Injecting Anatomical Knowledge into Segment Anything Models via Conditional Random Fields* accepted —— Accepted at **ICASSP 2026 Oral**. 
- **2025-11** — *Calibrating and Rotating: A Unified Framework for Weight Conditioning in PEFT* accepted —— Accepted at **AAAI 2026**. 
- **2025-09** — Preprint *On the Convergence of Muon and Beyond* posted.  
- **2025-09** — *MGUP: A Momentum-Gradient Alignment Update Policy for Stochastic Optimization* —— Accepted at **NeurIPS 2025 Spotlight**.  
- **2025-07** — I started my second year of doctoral study in Pengcheng Laboratory.
- **2024-09** — I started my first year of doctoral study in Chinese Academy of Sciences.
- **2024-04** — Undergraduate graduation Project *Mixed Text Recognition with Efficient Parameter Fine-Tuning and Transformer* —— Accepted at **ICONIP 2024**.
- **2024-06** — I graduated from the School of Automation of Central South University.
- **2024-06** — I won the **outstanding undergraduate thesis** of Central South University.
---

## Projects

<div class="pub-list">

<div class="pub-item">
  <strong>Distributed Muon-based Training on a SuperPod(128 NPUs)</strong>
  <div class="authors">
    <span class="author-me">Da Chang</span>
  </div>
  <div>
    Integrated Muon with MoE expert parallelism in Megatron and MindSpeed.
    <strong>(i) Optimized expert updates and orthogonalization kernels</strong> by reassembling tensor-parallel shards for each expert, scaling learning rates according to each expert's matrix dimensions, and batching Newton–Schulz orthogonalization.
    FuseMuon uses Triton to fuse matrix multiplication, scaling, and residual addition. It supports triangular tiling with mirrored write-back for Gram matrices and alternates between two reusable buffers across iterations.
    <strong>(ii) Reworked Muon ZeRO sharding and communication</strong> by assigning whole parameters to ranks within each data-parallel group. ReduceScatter aggregates gradients at the owning ranks for orthogonalization, and AllGather synchronizes the updated parameters.
    A 12-billion-token pretraining benchmark on 32 NPUs validated Muon ZeRO. Compared with element-wise sharding, inner optimizer step time fell from 194.93 ms to 10.19 ms, and end-to-end training step time fell by about 6.4%.
  </div>
</div>

</div>

## Selected Publications

### Recent Research {#recent-research}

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
    (This work introduced <span class="text-red">MuonEq-R for row equilibration before orthogonalization</span>, a method OpenAI founding member and Anthropic pretraining researcher Andrej Karpathy adopted in <a href="https://github.com/karpathy/nanochat/commit/4e014d31b1d57a6c7f38c5db578a2292bc7c3429" target="_blank" rel="noopener">nanochat</a>.)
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

### Published Papers {#published-papers}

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

For the full list of publications, please see my [Google Scholar](https://scholar.google.com/citations?user=glTBszIAAAAJ&hl=en).

## Research Reports

<div class="pub-list">
<div class="pub-item">
  <strong>Muse: Representation Geometry of Muon Beyond Normalized Momentum</strong>
  <div class="authors">
    <span class="author-me">Da Chang*</span>, Qiankun Shi*, Lvgang Zhang*, Di He, Yaoshuai Ma, Ganzhao Yuan, Yongxiang Liu
  </div>
  <span class="meta">
    Research report · arXiv 2026.7 ·
    <a href="https://arxiv.org/pdf/2607.14536" target="_blank" rel="noopener">PDF</a>
  </span>
</div>
</div>

---
## Academic Service

The peer review mechanism is breaking down, but conscientious peer review endures.

- **Conference Reviewer:** ICML ’27, ICLR ’27, AAAI ’27, NeurIPS ’26, ICML ’26
- **Journal Reviewer:** TPAMI (2025, 2026)

---

## Honors and Awards

- Second prize, 8th National Biomedical Engineering Innovation Design Competition for College Students, China, **2023**.  
- Third prize, 9th National Statistical Modeling Competition for College Students, China, **2023**.  
- **Second Class Scholarship, CSU (Top 15%)**, **2023**.  
- **"ShanHe Excellent Student" Second Class Scholarship, CSU (Top 5%)**, **2022**.  
- **First-Class Scholarship, CSU (Top 5%)**, **2022**.

---

## Fun Facts

- I’m a fan of Liu Cixin’s *Three-Body* trilogy. One line has stayed with me. In my own words, losing our humanity means losing a great deal, but losing our animal instincts means losing everything. ![](../img/three-suns.svg){ .interest-icon }
- I like listening to Xu Song’s music. ![](../img/music-notes.svg){ .interest-icon }
- I love being outdoors, especially in the mountains or on grasslands that stretch to the horizon. ![](../img/mountain-meadow.svg){ .interest-icon }

---

## Visitor Map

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
