---
title: "[Curated Reading] On Research Taste"
slug: "2026-10-25-on-research-taste"
date: "2026-10-25"
created: "2026-10-25 22:50:22"
updated: "2026-10-25 22:50:22"
category: "essays"
lang: "en"
summary: "[Curated Reading] A saved and translated essay originally found on Xiaohongshu: why good research taste is neither SOTA chasing nor clever gap-filling, broken down into five dimensions and six daily habits."
---

> **Disclaimer (Not Original Work):** This post is a personal archive and English translation of an insightful essay on research taste originally encountered on Xiaohongshu. It was not written by me, and I unfortunately did not record the original author's name when saving it. It is shared here strictly for personal study and reference. If you are the original author, please reach out at [changda24@mails.ucas.ac.cn](mailto:changda24@mails.ucas.ac.cn) so I can add full attribution and a link to your work, or remove it immediately upon request.

In *An Opinionated Guide to ML Research*, John Schulman divides research into two modes. One is reading the literature to find incremental places to improve. The other is choosing a goal you genuinely want to achieve, and working backward from that goal to design experiments. He advocates the second mode because it generates genuine originality: when you truly care about an objective, you inevitably wander into territory no survey paper has mapped out.

As for taste, people often treat it as an innate gift. To me, it looks much more like a muscle. Before running any experiment, write down your prediction of the outcome; read only the method of a paper and predict its results; record which papers published this year you expect to still matter two years later, and check your predictions afterward. Predictions are not a definitive scorecard for taste—they are simply low-cost feedback that exposes where we are systematically overconfident and which intuitions reality keeps overturning. What, then, is good taste? Is it chasing SOTA? Is it cleverly spotting an unoccupied niche and planting a flag before anyone else? Neither, I think. Below, I try to trace what research taste actually is and how we can train it.

## Taste Is Not Looking Like Research

Research taste is closer to the skill of allocating attention under uncertainty: which problem deserves years of effort, which anomaly is worth chasing, which experiment genuinely reduces uncertainty, which result is mere coincidence, when to press forward, and when to stop and pivot. Neel Nanda's characterization of research taste sits close to this view: it governs not only initial problem selection, but every judgment call inside a project without a textbook answer—which anomalies merit digging into, which experiments yield decisive evidence, and when to abandon a line of attack. He describes taste as a body of intuitions and heuristics learned through experience rather than a mysterious innate trait. That also explains why taste cannot be learned straight off a reading list of classic papers. You may know which problems proved important in hindsight without seeing why they were worth choosing at the time; you may recite a classic paper's contribution without yet being able to tell whether the next similar paper advances knowledge or merely replays a proven formula.

Ultimately, research taste manifests as intimacy with your subject matter. You know its historical baggage, technical boundaries, familiar pitfalls, and truly hard bottlenecks. When a number appears, you do not just see a score—you ask: what did this number change? Under what conditions does it hold? If we swap the dataset, model scale, or evaluation metric, does it still survive? Can someone else build cleanly on top of this?

## Good Taste Does Not Equal SOTA

SOTA (state of the art) measures the best current number on a specific task and metric. Of course it has value: when the goal itself is better system performance, lower cost, or real-world deployment, surpassing existing baselines can be the direct objective. Treating SOTA as synonymous with research value, however, confuses means with ends.

Yingyi Qian distinguishes three levels of academic pursuit: publishing papers, publishing in top venues, and working on important problems to make original contributions. The first two are visible evaluation outcomes; only the third touches the purpose of research itself. Papers and journals are instruments for dissemination and assessment, not substitutes for problem significance or originality. His essay reinforces the idea that top-venue papers and SOTA scores may be byproducts of good research, yet should never become a researcher's sole objective.

Recent critiques of SOTA-chasing do not oppose pursuing stronger performance; they warn against reducing research to leaderboard digits. Church and Kordoni point out the danger of numbers climbing while insight shrinks, warning that leaderboard culture can crowd out reproducibility, interdisciplinary work, error analysis, and mechanistic explanation. They do not reject optimization—they reject scorekeeping without lasting value.

SOTA also carries a practical technical trap: different papers routinely differ in preprocessing, data splits, hyperparameter budgets, random seeds, and evaluation protocols. Without confidence intervals and repeated trials, a gap like 95.09% versus 95.01% may be indistinguishable from noise; a baseline number copied from another paper may not even match your experimental protocol. Apparent SOTA gains are sometimes nothing more than artifacts of evaluation conditions, tuning budgets, or statistical variance.

Good taste presses further: Is this improvement stable? Does it explain *why* it works? Does it transfer to other tasks? Does it make the next step easier for those who follow? If none of these questions are answered, temporarily topping a table is insufficient evidence of enduring value.

Conversely, a work that sets no leaderboard record can still matter enormously. It might expose a long-overlooked failure mode, show that a popular assumption holds only in a narrow regime, or turn vague folklore into a testable principle. Performance is one kind of outcome; understanding, explanation, and reusability are outcomes too.

As AI tools make coding, literature search, annotation, plotting, and benchmarking dramatically faster, this distinction becomes even sharper. Cheap implementation does not make "what is worth implementing" any easier. A project can boast clean data, models, benchmarks, and visualizations while still failing to clarify what problem it actually solved. Hanbo Xie breaks research into three layers—value, evaluation, and implementation—reminding us that strong implementation does not automatically address an important question, nor does a benchmark score automatically validate the evaluation itself. His diagnostic checklist is practical: what is the real problem, why does it matter, what counts as solving it, what shortcuts could create an illusion of success, and does the evaluation rule out those shortcuts?

## Good Taste Is Not Clever Gap-Filling Either

Scanning the literature solely for "what hasn't been tried yet" easily produces a narrow brand of originality: others used A, so we swap in B; others tested dataset X, so we run dataset Y; others reached 70%, so we push to 71%. Such work can be useful and publishable, yet it does not necessarily grow out of genuine problem awareness.

The point of Schulman's goal-driven research is not ignoring the literature, but first asking a sharper question: what capability, tool, or understanding do I wish existed in the world? If it does not exist yet, what is the minimal viable version, and what experiments would validate it? Starting from a real objective gives you a vantage point distinct from community consensus. Starting from existing methods tends to funnel everyone toward the same cluster of local tweaks; starting from a concrete, authentic goal leads you onto paths the literature has not yet covered. As Schulman notes, the goal should be specific—something like "making X work for the first time"—rather than echoing a whole subfield's slogan.

Originality is therefore not merely being first to name an idea; it includes formulating a goal nobody else posed, noticing constraints nobody else saw, and opening a research trajectory others can extend.

Nor does every researcher need a grand lifelong vision. A worthy goal can be modest: making a model reliable under realistic noise, making an experimental result reproducible, or turning an intuitive heuristic into an explainable principle. What matters is that the goal belongs to *you*, rather than temporarily borrowing relevance from today's leaderboard, reviewer preferences, or social-media buzz.

## Five Components of Research Taste

I prefer breaking research taste down into five capabilities.

### 1. Judging Importance

Importance is neither what everyone is talking about nor what top conferences currently favor. It is a counterfactual question: if this problem remains unsolved five years from now, what will fail to happen? If it is solved, who will actually use it, build on it, or change their actions because of it? In *You and Your Research*, Richard Hamming emphasizes actively choosing important problems instead of waiting for major work to strike by luck—noting that "luck" is usually built on sustained preparation, independent thought, and persistent focus. Uri Alon frames problem choice as balancing value, interest, feasibility, and personal voice, reminding us that spending an extra week choosing the right problem can save months or years downstream.

### 2. Seeing the Core of a Problem

Nick Feamster calls this the **intellectual nugget**: can the core worth keeping be stated in a single sentence? Does it change how we understand the problem? Does it offer a clean, deep, transferable idea rather than a pile of local tricks? His criteria are plain and demanding: is the problem important, what is the core idea, do the conclusions matter, and does the evidence genuinely support them?

This does not demand superficial simplicity everywhere—complex systems sometimes genuinely require complex methods. Simplicity here means knowing exactly what each piece of complexity serves. If you peel off components one by one and find no irreplaceable core underneath, the research probably has not yet taken shape.

### 3. Understanding the Boundaries of Evidence

Good taste is not merely excited by pretty results; it stays skeptical of them. What does an experiment support, and what does it *not* support? Is a correlation being misread as causation? Does a gain stem from the proposed mechanism, or from data leakage, tuning budget, or evaluation quirks? All of these belong to taste.

Many readers look at a paper and ask only whether the results look good, never whether the claims outrun the evidence. In fact, some of the most valuable moments of judgment happen when results disappoint: did a failed experiment rule out an important hypothesis? Did a negative result reveal the boundary of applicability? Did an inconclusive comparison show that the metric itself is ill-suited to the problem?

### 4. Knowing When to Persist and When to Stop

Because research unfolds over long horizons, taste includes knowing how to cut losses. The longer you invest in a direction, the easier it becomes to mistake sunk cost for future value. In his *Research Taste Exercises*, Chris Olah suggests periodically asking: if I were starting from scratch today, would I still choose this direction? Where does my judgment diverge from my community's? He also warns against searching prematurely for a "perfect problem" before building domain familiarity and research intimacy.

Stopping is not failure. Real failure is finishing a long sequence of experiments without knowing what you learned. A well-run project prioritizes experiments that cut uncertainty the fastest, rather than starting with whichever experiments are easiest or yield the nicest plots first.

### 5. Forming Your Own Value Structure

Taste is inevitably personal. Some researchers prize theoretical unity, others care deeply about real systems, some prioritize reusable tools, and others are willing to spend a decade unpacking one fundamental question. No single universal ranking governs these preferences.

When discussing Chen-Ning Yang's scientific taste, Bangfen Zhu describes it as a union of preference for certain classes of problems with insight into structural elegance and trade-offs: different researchers resonate with different questions, and that resonance shapes how they pose, solve, and extend problems. Reading that interview made me realize that "taste" is not just about what you like—it is about what you are able to *see*.

Yet personal taste is not arbitrariness. Your preferences must face reality: do the directions you value actually generate cumulative knowledge? Do the explanations you find elegant survive counterexamples? Do you dislike a line of work on its merits, or merely because it lies outside your own training background?

Taste is thus both personal judgment and learning within a community. Learn from people with strong taste without blindly copying their preferences; learn your field's language and standards while preserving the independence to notice its blind spots. Research taste is a navigation instrument, not truth itself.

Even trickier, taste can mistake *familiarity* for *importance*. Researchers spend years immersed in high-impact classics filtered by history, making it easy to dismiss genuinely novel ideas as immature simply because they do not look like those classics. That is the heart of Scott Lawrence's *(Weakly) Against Scientific Taste*: when aiming to open a new field or shift a paradigm, relying too heavily on existing taste can become an obstacle, so one must deliberately reserve exploration space for ideas that initially look like "bad taste." His essay does not argue for abandoning judgment—it reminds us that mature judgment must include skepticism toward one's own training distribution.

## How to Train Your Taste

I believe much more in deliberate training than in waiting for sudden enlightenment.

### 1. Write Down Predictions Before Experiments

Before launching an experiment, write down: what I expect to happen, roughly how large the effect will be, where it is most likely to fail, and how I will interpret the opposite outcome. When reading a paper, try reading only the problem, method, and setup first, predict the results, and only then check the results section.

Predictions must be written down—never merely held in your head—otherwise memory quietly rewrites hindsight into "I knew that all along." Reviewing the gap between predictions and outcomes over time reveals where you are overconfident and where you consistently underestimate an approach.

### 2. Keep a Long-Horizon Impact Log

Each year, pick ten papers you believe will still be actively discussed two years later, and record *why*: what problem each solves, its core contribution, and what conditions might cap its reach. Two years later, go back not just to tally your hit rate, but to diagnose your misses.

Being wrong is not the problem. The real value lies in separating three cases: strong results on an unimportant problem; an important problem whose method failed to create a cumulative path; and work that looked unremarkable at release yet later became foundational. That third category is especially instructive because it trains you to spot value before consensus forms.

### 3. Sample Broadly, Always With Evaluation

Feamster calls taste-building *aggressive sampling*: exposing yourself to classics, fresh preprints, adjacent disciplines, failed projects, and approaches you initially dislike. Volume alone does not build taste, however. After every paper, force yourself to answer:

- What problem does it truly solve?
- If only one idea could be kept, what is it?
- Do the results actually support the authors' claims?
- Two years from now, what will remain: a method, a dataset, an explanation, or just a single number?

Do not collect only great papers. Weak papers and outdated methods matter just as much—they sharpen your eye for schemes that are convoluted, brittle, non-reusable, or valid only in narrow settings. Taste grows through contrast; only after seeing enough mediocrity does genuine clarity stand out immediately.

### 4. Shorten Feedback Loops Through Advisors and Peers

Early in a research career, a strong advisor or collaborator can help you quickly rule out ninety-five dead ends out of a hundred candidate ideas. As Bojie Li observes when writing about research taste, a PhD student's judgment is heavily shaped by their advisor and environment—yet the goal of this stage is not permanent dependence, but gradually internalizing those implicit standards into your own. As he notes, what truly matters is whether a researcher can spot trends ahead of time, not mere publication count.

In discussions, do not ask only whether a paper is good; ask *why* the other person thinks it is good. Asking them to unpack intuition into problem importance, mechanistic plausibility, evidence quality, transferability, and time horizon teaches you how to judge rather than merely memorizing verdicts.

### 5. Maintain a Research Log

A research log should record more than code and hyperparameters—it should record your reasoning at the time: why you chose the problem, why you believed an experiment would work, when doubts crept in, and what evidence made you pivot. Every week or two, review and compress scattered notes into updated takeaways. This does two things: it shows whether you are deepening one question or endlessly hopping between methods, and it turns taste from vague self-assessment into an auditable history of decisions. Personally, I keep all thinking for a project—daily tasks, every discussion with collaborators, and every prompt—inside a single Feishu document.

### 6. Anchor to the Problem Before the Method

A failed idea does not mean the problem is not worth solving; a working method does not mean it answered an important question. Binding yourself to the problem rather than a favorite technique or a pretty result allows you to keep searching for new routes when experiments fail.

Concretely, state a clear uncertainty first; turn that uncertainty into a research question; turn the question into hypotheses; and let the hypotheses dictate the experiments. Prioritize experiments that reduce uncertainty the fastest and expose wrong turns early. Research is not exhaustively sweeping every combination—it is acquiring discriminative evidence as quickly as possible under finite resources.

## Closing: Taste as a Revisable Commitment

I do not believe there is one single "correct" research taste for everyone. Treating one community's preferences as the sole valid taste quickly turns into casual dismissal of other problems, methods, and careers. Taste helps pre-filter under finite resources, yet it neither decrees truth nor guarantees that an elegant direction will succeed.

I prefer to view good taste as a **revisable commitment**: being willing to invest time in problems you truly consider important, willing to expose your predictions before experiments run, willing to let reality overturn your intuition, willing to learn from both classics and failures, and willing to stop when a direction ceases to yield knowledge.

Good taste, then, means being more likely to ask questions worth answering before anyone knows the answers. It is neither SOTA, nor claiming an empty niche, nor simply being cleverer than others. It is a trained form of judgment—able to see the question behind the question, to recognize knowledge beyond numbers, and to turn a goal you genuinely care about into understanding others can build upon.

In the end, scientific aesthetics is not about how fancy a piece of work looks, but whether it is honest, clear, necessary, and leaves a path open for whoever walks next.

## References

- John Schulman, *An Opinionated Guide to ML Research*
- Nick Feamster, *Cultivating Your Research Taste*
- Neel Nanda, *My Research Process: Understanding and Cultivating Research Taste*
- Chris Olah, *Research Taste Exercises*
- Uri Alon, *How to Choose a Good Scientific Problem*
- Richard Hamming, *You and Your Research*
- Kenneth Church and Valia Kordoni, *Emerging Trends: SOTA-Chasing*
- Bojie Li, *How to Cultivate Research Taste? (《如何培养 Research Taste？》)*
- Scott Lawrence, *(Weakly) Against Scientific Taste*
- Bangfen Zhu (朱邦芬), *《有利学者培养科研品味的环境尚待形成》*
- Yingyi Qian (钱颖一), *《学术研究的品味》*
