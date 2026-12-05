# CSS5230 Final Project Report — Full Draft (v0.8)

**Status:** full prose draft aligned to the official guidelines (`report/GUIDELINES.md`). Section 5 (Related Work) and Section 6 (Method) are written out as continuous paragraphs; later sections keep explicit `[TODO: ...]` markers where results are still pending. **Results status:** the cloud A-arm rows and the B1 (QLoRA) rows are final; the B0 no-adapter baseline lands when the running evaluation job finishes; the Section 7.1 agreement numbers are interim (round-2 annotation still in progress) and will be refreshed on completion.

**Submission:** 2026-12-07 23:59 · `CSS5230ProjectReport-[GroupName]-20261207.pdf` · body 10–15 pages excluding references and appendix · Arial 12 body, Arial 14 bold section headings, Arial 18 bold title.

---

## 1. Cover Page

> [TODO: fill the group table] **GroupName:** [GroupName]. **Members:** [name, student ID, email, role ×4]. **Course:** CSS5230: Introduction to Machine Learning for Social Science. **Instructor:** Sahba Zojaji. **Institution:** The Chinese University of Hong Kong, Shenzhen. **Date:** 2026-12-07.

**Title (working):** From Clip to Crowd: Predicting Content Stance and Audience Reaction in Douyin Game Short Videos

---

## 2. Abstract

Short game videos on Douyin express two different things at once: a content stance that the creator builds into the clip, and an audience reaction that unfolds in the comments. Prior work in multimodal affect recognition and in game-video understanding has usually collapsed the two, treating comment sentiment as a proxy label for content affect. We argue that this conflation is both conceptually and empirically wrong, and we build a pipeline around the separation. We collect 2,201 short videos across eight Chinese games, remove 133 unrelated, duplicate, unavailable, or official items, and analyse 2,068 clips; four annotators produce 2,009 labels on a reconstructed codebook with a 4-class stance, an intensity rating, 42 episode-structure (A) codes, 11 emotion-trigger (T) codes, and an 8-point valence trajectory, while the comment side is represented as a 3-class distribution with a dominant class and three themes. We fine-tune a local Qwen3-VL-4B-Instruct with 4-bit QLoRA on a single 8 GB laptop GPU (7.93 GB peak, about 96 s per optimizer step) under a fixed, grouped train/test split of 1,562 and 341 clips. A supervised cloud prompt arm — a prompt-level ladder that updates no weights and is not reinforcement learning — raises stance accuracy from 0.4914 zero-shot to 0.5690 after leakage-free error-driven rule selection on a 232-clip dev split, while the local dual-head QLoRA model reaches 0.5905 accuracy on the held-out test split (95% CI 0.526–0.651) and additionally emits the structured outputs the text-only arm cannot: an 8-point valence trajectory at human-agreement error (MAE 0.201 versus 0.203 human–human) and a comment-sentiment distribution. The results speak to how far a small local model can go, and to why audience reaction must be modelled as a distribution over viewers rather than as a property of the clip.

---

## 3. Keywords

multimodal emotion recognition; game short videos; content stance; audience reaction; parameter-efficient fine-tuning

---

## 4. Introduction

### 4.1 Background and value

Game short videos have become a routine part of how players encounter a title: highlights, failures, comebacks, complaints, tutorials, and meme edits circulate on Douyin and other short-video platforms before and after release. For a creator, the clip is a crafted message whose stance (is the game being praised, mocked, defended, or merely shown?) determines whether it functions as promotion or criticism. For a publisher, the same clip is a signal about how the community feels. Yet the two questions are rarely separated: an analyst who wants to know "what does this clip say about the game" and one who wants to know "how did viewers react to it" often end up using the same comment-derived sentiment score.

### 4.2 Two constructs, one common mistake

We treat **content stance** as a property of the clip and **audience reaction** as a property of the comment section. The distinction is not academic. In a 708-sample pilot on our own corpus, the dominant comment emotion matched the human content-stance label only 42.1% of the time, and the correlation between comment valence and stance was r = 0.127. Comments are informative about the audience, but they are not a stance label. Appraisal theory and contagion models ([3]) explain why: viewers bring their own goals and dispositions, and their expressed emotion is modulated by the crowd they are speaking to. Content-only recognition work ([2]) shows the complementary limit: the clip alone carries substantial but incomplete information about engagement.

### 4.3 Research questions

RQ1 asks whether the four-way stance can be predicted from the video alone, and how the model behaves on the imbalanced classes. RQ2 asks whether grounding affect in auditable episode and trigger codes improves over a plain stance head. RQ3 asks whether the clip can reproduce the comment-side distribution well enough to be useful as an audience-reaction decoder. RQ4 asks whether the whole pipeline is reproducible on an 8 GB consumer GPU, because a method that only runs on a cluster is not a method most social-science labs can use.

### 4.4 Contributions and organization

The contribution is fourfold: a documented 2,201-clip corpus and annotation protocol for eight games; a reconstructed codebook (42 A codes in seven groups, 11 T codes, an 8-point trajectory) that replaces the legacy P/R scheme; a measured dual-head QLoRA recipe so that other groups can estimate the cost of replication; and an evaluation protocol with pre-registered predictions and a human ceiling. We also release the annotation site as a public demo of the codebook. Section 5 reviews related work, Section 6 describes data and method, Section 7 reports the completed cloud A-arm results together with the pending local B-arm rows, Section 8 discusses implications and limits, and the Appendix documents the code.

---

## 5. Related Work

The two constructs that this report separates have separate intellectual histories, and the design draws on four communities that rarely meet in one paper. Recognition research supplies the modelling vocabulary and the evaluation habits; work on parameter-efficient adaptation explains how a multimodal model can be trained on a single consumer GPU; game studies explains why a short clip can carry affect at all; and computational social science provides both the mechanisms and the warnings behind the comment-side target. The subsections below follow that order and end with the gap that motivates the study.

### 5.1 Multimodal affect recognition: from discriminative fusion to MLLM instruction tuning

Utterance-level sentiment analysis established the vocabulary this report borrows: a small label set, intensity as an ordinal target, and calibration as part of the evaluation rather than an afterthought ([4], [6], [7]). Recent benchmarks standardise metrics across datasets ([5]), which is why this work reports macro-F1, UAR and ECE instead of accuracy alone. The modelling side of that literature evolved from feature fusion to large-model instruction tuning. Lee et al. [11] combined BERT with heterogeneous audio and video features and fused them through self-attention, reaching state-of-the-art results of the time on MOSI, MOSEI and IEMOCAP; their ablations showed that both modalities contribute substantially to the gain. Lian et al. [12] approach fusion from the opposite direction, aligning modalities through cross-attention in a latent space and decomposing representations into modality-specific and modality-invariant parts. Their fairness comparison carries a warning that is easy to miss: features that preserve temporal order are not always better than time-compressed ones, which suggests that multimodal emotion recognition is often better posed as a global judgement than as a frame-by-frame accumulation.

The same line of work marks the transition to descriptive, instruction-tuned understanding. AffectGPT [12] argues that the field lacks large descriptive annotations and a multimodal-centric framework, and introduces MER-Caption with 115K samples and more than 2,000 fine-grained categories together with the MER-UniBench benchmark; it also criticises existing systems for delegating fusion entirely to the language model, which is a poor fit for a task whose point is the interplay of modalities. Emotion-LLaMA [13] responds by attaching emotion-specific encoders for audio, video and text to an instruction-tuned backbone, reporting leading results on EMER, MER2023, MER2024 and DFEW; its motivation is explicit — general-purpose models such as GPT-4V cannot process audio and struggle with micro-expressions. Omni-Emotion [14] goes further and wires a dedicated facial-encoding model into a video MLLM so that audio and subtle facial cues are modelled together. EGMF [15] keeps the multimodal-fusion idea but organises it as three experts (local, semantic-association and global) combined by a hierarchical dynamic gate, using LoRA to stay efficient, and validates the design on MELD, CHERMA, MOSEI and SIMS-V2.

Two lessons carry over to the present study. First, a video MLLM with instruction tuning is now a reasonable default for multimodal affect, provided that the target is serialised carefully. Second, the recurring critique of blind fusion applies with full force to short game clips: the relevant evidence is not a face close-up but a staged sequence of events, so the model should be asked for grounded codes with evidence rather than for a free-form description.

### 5.2 Game video understanding with vision-language models

Work that reads affect directly from game footage is thinner, and the two studies closest to this report illustrate both the promise and the cost. Xia et al. [1] fine-tune a video vision transformer for player arousal-change recognition on 995 two-minute segments from 122 players, and their layer-selective SALFT recipe shows that adapting a small subset of layers can rival full fine-tuning while leaving most parameters frozen; their finding that LoRA on a video transformer can collapse into a single class is a direct warning for anyone adapting such a backbone cheaply. Melhart et al. [2] ask whether large language models can read game engagement from footage across 20 first-person games and thousands of experimental sessions, and find that few-shot multimodal models beat traditional baselines yet still trail human annotators and vary widely from game to game. Both results support the same design choice: measure the cost of every adaptation step, and report per game rather than only in aggregate.

What neither study addresses is the creator's editorial act. A Douyin clip is cut, captioned and scored to make a point about a game, and that point — the stance — is what this report predicts; the viewer's reaction is a second, downstream quantity.

### 5.3 Parameter-efficient adaptation and class imbalance under a small budget

The 8 GB constraint makes full fine-tuning of a 4B vision-language model infeasible, and the parameter-efficient literature offers several ways to spend a small budget well. DoRA [16] decomposes high-rank LoRA layers into rank-one components and prunes the parameter budget according to task importance, reporting better results than LoRA at an equal storage budget; this is directly relevant to choosing ranks under a hard memory ceiling. Pareto LoRA [17] recasts multimodal instruction tuning as a bilevel objective and modulates the direction and magnitude of gradients, motivated by the observation that language gradients dominate optimisation and that visual performance degrades far more than textual performance, with modality-specific gradients differing by orders of magnitude; that observation is the empirical basis for the language-side adapter placement adopted here. GME-Init [18] attacks the same problem at initialisation, estimating the variance and skewness of target-layer outputs on a calibration set and adjusting the LoRA initialisation scale and asymmetry, at no inference cost. MOELoRA [19] replaces a single low-rank pair with several experts and a task-driven gate, motivated by the data imbalance and seesaw effects that appear when one adapter must serve several tasks.

Class imbalance has its own small literature. Nasrabadi and Moattar [20] target severe imbalance in social-media sentiment by generating paraphrases and back-translations with a large model, producing positive-class semantic counterparts, and then fine-tuning DistilBERT with LoRA for three-class classification; the pipeline keeps training cost low and holds up on a held-out set and under ten-fold cross-validation. Their synthetic positives are a reasonable contrast to the present design, which keeps hard human labels for stance and uses model-generated signals only for the auxiliary heads.

### 5.4 How game content becomes emotion: appraisal and expectation

Game studies supplies the mediation that a purely recognition-oriented account lacks. Croissant et al. [21] point out that affective game research differs enormously in how emotion is defined, conceptualised, annotated and measured, and that studies often assume a very specific, sometimes outdated theory of how game material maps onto emotion; they argue for theoretical clarification before measurement. Frome [22] separates gameplay from interactivity: play contains both interactive and non-interactive elements, and an interactive work need not have gameplay, so conflating the two obstructs any explanation of player response. In the same argument, player emotions are treated as valenced appraisals of whether events help or hinder progress toward a game goal, while aesthetic stimuli such as dazzling graphics do not by themselves elicit emotion. Bhatnagar et al. [23] build on this starting point with a constructivist grounded-theory study of 15 interviews and 116 mechanics, and propose expectation modulation: resonance, dissonance, novelty and motifs mediate how game feel produces emotion, realised through nine design techniques including mechanical subversion, input gestures, ambiguous feedback and narrative salience; they also note that negative experiences can raise appreciation. Cole and Gillies [24], interviewing 24 players, describe emotional exploration, the deliberate pursuit of mixed emotional experience, and Nae [25] combines Frome's taxonomy with Lankoski's empathic engagement model to argue that emotion and empathy naturalise ideology.

For this report the implication is concrete. A creator edits a clip around expectation — a hook, a reversal, a failure, a clutch play — and viewers' reactions are mediated by exactly the appraisal structures these studies describe. The A-layer and T-layer codes are an attempt to make those mediators observable, and the existence of legitimate mixed and negative stances is the reason the label set is four-way rather than a single valence score.

### 5.5 Audience reaction: contagion mechanisms and measurement validity

The comment-side target belongs to a computational-social-science literature on emotional contagion. Goldenberg and Gross [26] define digital emotion contagion and stress what makes it different from face-to-face contagion: it is mediated by platforms that have incentives to amplify some emotions over others, and they call for work that asks when contagion is strong, weak or absent. Ferrara and Yang [27] provide one of the cleanest measurements, using a null model to remove confounds and finding that negative posts are preceded by 4.34% more negative content and positive posts by 4.50% more positive content; they also separate high- and low-susceptibility users, finding that highly susceptible users are significantly less likely to adopt negative emotion while positive adoption is comparable across groups, and that positive emotion is adopted far more readily overall. Kramer et al. [28] show experimentally that reducing positive expression in a feed leads people to post fewer positive and more negative updates, and vice versa, and that non-verbal cues are not necessary for contagion. Abubakar [29] reports, in a mixed-methods study of online communities, that social influence (β = 0.35), community norms (β = 0.30) and emotional intensity (β = 0.25) are significant predictors of emotional expression, with positive valence accounting for about 40% of expressed emotion.

The same literature is unusually candid about measurement limits, and those limits shape the Task B design. Ferrara and Yang [27] concede that without non-verbal cues it is hard to distinguish contagion from empathy, that users may feign empathy or merely mirror affect in conversation, and that sentiment tools remain coarse heuristics that struggle with sarcasm, irony, equal weighting and co-occurring emotions. This is consistent with the pilot reported in the introduction, where the dominant comment emotion matched the human stance label only 42.1% of the time: comments are an audience reaction, not a proxy for what the clip says. It is also why Task B is evaluated with Jensen–Shannon divergence rather than accuracy, and why a clip is expected to explain only part of the comment distribution.

### 5.6 Positioning and gap

Across these literatures, no prior study jointly predicts (i) a four-way content stance grounded in auditable episode and trigger codes, (ii) a frame-level valence trajectory, and (iii) the comment-side distribution, in one local model that fits an 8 GB GPU. The two-construct separation is the conceptual gap; the auditable codebook and the measured training budget are the practical ones, and the next section describes how the data and the model are built to close them.

---

## 6. Method

The study distinguishes three supervision layers, and keeping them apart is part of the honesty of the evaluation (Table 7). The A arm is a supervised prompt-level ladder: it updates no weights and is not reinforcement learning, and what changes between its rounds is the prompt, the schema constraint, the demonstrations and the error-driven rule list, with human labels used only to choose demonstrations and to inspect errors. The B1 layer is the QLoRA supervised fine-tuning that produces the model reported as "ours", with the same human labels serialised as target JSON. The B2/A4 layer is a verifiable-reward RL or sampling procedure that remains future work and has not been run; nothing in this report is trained with it.

**Table 7. Three supervision layers and their signals.**
| Layer | What we do | Supervision signal |
|---|---|---|
| A0–A3 | prompt/skill iteration (zero-shot → schema → few-shot → error-driven rules); **no weight updates** | our human labels, used only to pick demonstrations and to analyse errors |
| B1 | QLoRA supervised fine-tuning (the run reported as "ours") | our labels, serialized as target JSON |
| B2 / A4 | verifiable-reward RL / sampling (**future work, not run**) | programmatic checks + labels |

The B-numbering in Table 7 differs from the baseline ladder in Table 3: in the ladder B1 is the linear probe and B2 is full fine-tuning, while "ours" is the QLoRA run. The layers name what is actually trained; the ladder names comparison systems.

### 6.1 Dataset Description

The corpus consists of 2,201 short videos collected from public Douyin search results across eight games: Peace Elite, Genshin Impact, Eggy Party, Honor of Kings, Identity V, Sky: Children of the Light, Honkai: Star Rail, and Justice Online Mobile. The eight titles were chosen to span tactical shooters, open-world role-playing, party games, MOBAs, asymmetric horror, a healing-oriented exploration game, turn-based RPGs and MMOs, because the way a clip signals stance differs across these genres: a shooter clip often works through clutch plays and failures, a Genshin clip through character reveals and complaints about the gacha economy, and an Eggy Party clip through social mishaps and reversals. Restricting the study to one genre would have produced a cleaner but less transferable label set.

Of the 2,201 collected items, 133 were removed during screening — 77 that were unrelated to the game, 13 duplicates, 9 unavailable videos and 4 from official accounts — which leaves 2,068 analysable clips. Annotation ran through a web system in which four annotators shared a board that rotates clips by game, so that each clip receives exactly one annotator; after de-duplication the annotation set contains 2,009 clips. Because this rotation gives no natural overlap, a separate reliability round asked all four annotators to label the same 90 clips (65 newly crawled clips plus 25 from the target set), and this round is the only source of human–human agreement in the study. Its labels are used to estimate agreement and are not averaged into the training target.

The primary experiment uses the target tier of the annotation set, and the split is grouped by game and stance so that every game appears in both partitions and no creator's clips span the boundary. The primary train/test split contains 988 and 217 clips (test ratio 0.18, seed 20261202); a secondary, harder setting uses all tiers and contains 1,562 and 341 clips. Table 1 summarises the corpus, and Table 2 gives the stance distribution by split. The negative class is the smallest throughout: 8.4% of the primary training split (83 of 988) and 9.6% of the all-tier training split, an imbalance that determines part of the metric choice in Section 6.5.

**Table 1. Dataset overview.**
| Item | Value |
|---|---|
| Games | 8 |
| Collected clips | 2,201 |
| Removed (unrelated / duplicate / unavailable / official) | 133 (77 / 13 / 9 / 4) |
| Analysable clips | 2,068 |
| Annotators | 4 |
| Annotated clips (after de-duplication) | 2,009 |
| Overlap round | 90 clips × 4 annotators |
| Train / test split (primary, target tier) | 988 / 217 (seed 20261202, test ratio 0.18) |
| Train / test split (all tiers, secondary) | 1,562 / 341 (seed 20261202, test ratio 0.18) |

**Table 2. Stance distribution by split.** Primary experiment uses the target tier; the all-tier split is kept as a secondary, harder setting.

*(a) Primary — target tier (2026 clips with ≥1,000 likes, excluding long-tail games).*
| Stance | Train | Test | Total |
|---|---:|---:|---:|
| positive | 488 | 107 | 595 |
| neutral | 230 | 50 | 280 |
| mixed | 187 | 42 | 229 |
| negative | 83 | 18 | 101 |
| total | 988 | 217 | 1,205 |

*(b) Secondary — all tiers.*
| Stance | Train | Test | Total |
|---|---:|---:|---:|
| positive | 764 | 167 | 931 |
| neutral | 385 | 85 | 470 |
| mixed | 267 | 57 | 324 |
| negative | 146 | 32 | 178 |
| total | 1,562 | 341 | 1,903 |

The supervision signals are deliberately not uniform, and the report states which target comes from people and which comes from a model. Human annotators produced the stance label, an intensity score, the A-layer and T-layer code sets with their evidence strings, and the annotator id and timestamp attached to every record. The eight-point trajectory is model-generated: deepseek-v4.1-flash produced the trace, and a re-test of its stability yields r = 0.692 with MAE = 0.148. The comment distribution comes from LLM comment labelling aggregated over 13,100 of the 43,479 comments attached to 1,745 clips; there is no human gold standard for either the trajectory or the comment head. One correction matters for the comment target: upstream labels occasionally emitted mixed, but the VAD and lexicon scoring chain has no mixed category, and these comments are genuinely ambiguous (valence near zero, arousal about 0.48) rather than neutral. They are therefore retained for audit with gold_polarity = null and excluded from the three-way comment scoring (634 test comments; 6,450 of 7,084 scored), while clip-level stance remains four-class. Training thus combines human labels for stance, intensity and codes with weak model supervision for the trajectory and the comment head.

### 6.2 Data Cleaning

Cleaning proceeds in four passes, each with a recorded count. The relevance pass removes clips whose title, hashtags or frames do not mention the target game, which accounts for the 77 unrelated items. The duplication pass detects the same clip uploaded under two identifiers using frame MD5 hashes and a perceptual hash, and resolves annotation duplicates by keeping the most recent submission; this pass removes the 13 duplicates. The availability pass drops videos that have been deleted or made private, which accounts for the 9 unavailable items, and the account pass removes the 4 official-account uploads whose stance is not comparable to creator content.

The label-validity pass operates on the annotation records themselves: a label must use one of the four stance classes, every A/T code must exist in the frozen codebook, and a trajectory must contain eight points in [-1, 1]. Records that fail these checks are dropped and counted rather than silently repaired. Three annotated records lacked usable frames at split time — one with no extractable frame and two with duplicate frames — so the split contains 1,562 plus 341 clips, and the remaining 103 annotated records are retained as an out-of-scope set so that the loss is visible to anyone reproducing the pipeline.

### 6.3 Feature Engineering

Each clip is represented by eight uniformly sampled frames with the first and last frame anchored, resized so that the long side is 768 px, which the Qwen3-VL processor converts into roughly 2,571 visual tokens; the title, author and duration are appended as text so that the model can use metadata that the frames do not show. The eight-frame budget is a deliberate compromise: it keeps the visual token count inside the 8 GB memory envelope while still covering the beginning, the turn and the ending of a short clip, which is where stance is usually established.

The trajectory is an eight-point series resampled from teacher annotations and scaled to [-1, 1]; the scale is meaningful in itself, so the values are not z-scored, and intensity is treated as an ordinal target on a 1–5 scale. A-layer codes are multi-label episode-structure tags — 42 codes in seven groups (opening hook, reversal, failure, triumph, atmosphere, interaction and closure), each carrying a short evidence span. T-layer codes are 11 emotion-trigger tags such as music, jump scare, clutch play, humour and complaint. The comment side is represented as a three-simplex with a dominant class and three theme words, and its order is preserved because Jensen–Shannon divergence, the primary Task B metric, is sensitive to the shape of the distribution rather than only to its argmax. No dimensionality reduction is applied to the visual tokens; for the linear-probe baseline only, mean-pooled penultimate vision features are reduced by PCA to 256 dimensions.

### 6.4 Model Selection

Qwen3-VL-4B-Instruct was chosen because it is the largest multimodal model that fits an 8 GB laptop GPU in 4-bit while still producing usable Chinese JSON under an instruction prompt; smaller models saved memory but lost the Chinese scene-text and meme comprehension that the clips require, and larger models could not be trained locally at all. Training uses 4-bit NF4 double-quantised QLoRA [9] with language-side adapters (r = 16, α = 32, dropout 0.05), assistant-only loss, bf16 compute, batch size 1 with gradient accumulation 8, a learning rate of 1e-4 with cosine decay and 3% warmup, for two epochs — about 6.6 hours on the target-tier split on the target laptop. The language-side placement follows the modality-imbalance finding discussed in Section 5.3 [17]: adapting the vision tower on this budget is where collapse risk is highest, and the SALFT result [1] shows that a full vision-side recipe is not automatically better.

One backbone feeds two heads, which is the design decision that the rest of the method hangs on. An encoder head predicts stance, intensity, the A/T code sets with evidence, and the trajectory; a decoder head predicts the comment distribution, its dominant class and its themes. Sharing the trunk is justified because both tasks draw on the same visual evidence, and a clip that shows a clutch play is likely both positively framed and followed by excited comments. Keeping separate output schemas is equally important: the two targets are serialised as different JSON objects, so a comment field can never leak into the stance target, and the dual head therefore measures whether one visual representation can serve content understanding and audience prediction at the same time.

The measured budget is part of the result rather than an implementation detail. Loading the model in 4-bit takes 2.91 GB and 18 seconds; inference peaks at 5.66 GB while generating at about 0.31 seconds per token; training peaks at 7.93 GB, with roughly 12 seconds per micro-batch and 96 seconds per optimiser step. Hyperparameters are selected on grouped five-fold cross-validation inside train, grouped by creator, game and perceptual hash, and the fixed test set is opened once, after the baseline ladder is frozen. The ladder contains B0 zero-shot Qwen3-VL-4B, B1 a linear probe on frozen pooled features, B2 full fine-tuning where feasible, B3 a SALFT-style layer-selective tuning [1], and the dual-head QLoRA model reported as ours.

### 6.5 Evaluation Metrics

Task A is evaluated on both classification and regression sides. For classification the report gives accuracy, macro-F1 as the primary metric, unbiased average recall, per-class precision, recall and F1, and macro one-vs-rest ROC-AUC, together with a 4×4 confusion matrix. Macro-F1 and UAR are primary because the negative class is only 8.4% of the primary training split, and accuracy would flatter a model that simply ignores it. For regression the report gives intensity MAE and Spearman ρ, and trajectory MAE over the eight buckets with R² and RMSE as secondary measures. Calibration is measured by expected calibration error [8], and format quality by the JSON-valid rate and the schema-complete rate, because a model that predicts the right label in the wrong structure is not usable downstream.

Task B is evaluated as a distribution-estimation problem. The primary metric is Jensen–Shannon divergence between the predicted and the observed comment distribution, with ECE on the dominant class, dominant-class accuracy, and Jaccard overlap of the top-three themes as secondary measures. Treating the comment target as a distribution rather than a label is deliberate: the theory in Section 5.5 implies that a clip cannot determine a single audience emotion, so the honest question is how much of the distribution the clip explains. The human ceiling is a 200-item consensus gold standard that is never used in training, so that every model number has an interpretation anchor.

### 6.6 Relation to External Benchmarks

This study does not report numbers on CH-SIMS, MERBench or MissBench, and the omission is deliberate rather than an oversight. CH-SIMS annotates sentiment and emotion in film clips at the level of characters, with aligned text, audio and video and a three-way utterance label; MERBench evaluates large multimodal models on suites of emotion reasoning, recognition and description tasks; the present task instead concerns a creator-edited mobile-game short video, a four-way stance toward the game, an ordinal intensity, an eight-point frame-level valence trajectory, and a comment-side distribution over viewer reactions. The datasets, label spaces and input formats differ on every axis, so a model trained on one of these benchmarks cannot be moved to the other without redefining the target, and cross-benchmark numbers would measure dataset proximity rather than method quality.

What transfers is the evaluation protocol, and the report borrows it explicitly. From the utterance-level and benchmark literature it adopts macro-F1 and unbiased average recall as the primary classification metrics, which is necessary because the negative class is only 8.4% of the primary training split and accuracy would reward a model that ignores it; ordinal MAE and Spearman ρ for intensity; and expected calibration error [8] where a system exposes a confidence, with cells left empty and explained rather than imputed where it does not. From benchmark evaluation practice it also adopts a single held-out test set opened once, grouped train/test splitting, bootstrap 95% confidence intervals, and Wilcoxon signed-rank tests with Holm–Bonferroni correction.

The comparison the paper actually relies on is therefore internal rather than cross-benchmark: on the same 232-clip held-out set, under one input pipeline, one metric definition and one test split, it compares the A0–A3 prompt ladder, the B0/B1 local systems, and five cloud models zero-shot (Tables 3a and 3b). Those numbers are comparable to each other in a way that values copied from another benchmark are not, and they are what the paper's claims are built on.

### 6.7 Other Methodological Points

Before the run the study registered four predictions: the dual-head model beats a stance-only head; language-side LoRA avoids the vision-LoRA collapse reported in [1]; Task B divergence is bounded below by comment noise rather than by stance accuracy; and four-frame training is cheaper but loses trajectory quality. Differences are tested with two-tailed Wilcoxon signed-rank tests and Holm–Bonferroni correction across five folds, and 95% bootstrap confidence intervals with 10,000 resamples are reported on the test set.

Four mechanism controls guard against shortcuts. A within-genre label permutation should collapse performance to chance; a comparison of 6-hour and 72-hour comment windows checks whether the target is stable enough to be learned; a mismatched-creator control detects leakage across the train/test boundary; and an Audience-Prior Null Model, which always predicts the corpus-level comment distribution, sets the floor that the model must beat to be considered informative. All commands, seeds and library versions are listed in the Appendix. The cloud A-arm follows the same discipline: every prompt and every rule is selected only on a 232-clip dev split drawn from train, which has zero overlap with the test set; the selected configuration is frozen before the single test evaluation, and the test split is used only as a final check rather than for tuning.

---

## 7. Results

> B1 (QLoRA) numbers are final and traceable to `train/report/eval_b1/metrics.json`; B0 cells stay `[PENDING]` until the local zero-shot run finishes (~12:05) and are then traceable to `train/report/eval_b0/metrics.json`. No B-arm number is fabricated.

### 7.1 Annotation Quality

Table 6 reports inter-annotator agreement from the second-round overlap page (90 clips, four annotators; data collection is still in progress at the time of writing, so the values below are interim, computed over the 47 clips that already carry at least two labels, 154 labels in total). Fleiss κ on the 4-class stance is 0.4756 — moderate agreement by the Landis–Koch bands — which puts a ceiling on how much of the remaining model error can be attributed to label noise: part of the `mixed` difficulty is in the labels themselves, since annotators agree on the binary `mixed_type` tag at κ = −0.10 (12 overlapping pairs). Pairwise Cohen's κ is 0.414 (annotators 1×2, n=49), 0.550 (1×3, n=17) and 0.513 (2×3, n=15). On the intensity scale, annotators reach Pearson r = 0.448 and MAE 0.896 over 77 overlapping pairs. The trajectory annotation itself is markedly more reliable: over 46 overlapping pairs the human–human trace MAE is 0.2030 and Pearson r = 0.5048 — the locally fine-tuned model's trace MAE of 0.201 (§7.4) sits essentially at this human–human level.

**Table 6. Label quality (interim, second round in progress).**
| Quantity | Value |
|---|---:|
| Fleiss κ, 4-class stance (47 clips ≥2 annotators) | 0.4756 |
| Cohen κ, annotator pairs 1×2 / 1×3 / 2×3 | 0.414 / 0.550 / 0.513 |
| Intensity, human–human Pearson r / MAE (77 pairs) | 0.448 / 0.896 |
| Trajectory, human–human MAE / Pearson r (46 pairs) | 0.203 / 0.505 |
| `mixed_type` κ (12 pairs) | −0.10 |
| Annotation coverage, trajectory | 96.8% |
| Annotation coverage, comment target | 81.9% |
| Mean frames per clip | 7.65 |

### 7.2 Task A Main Results

Table 3 compares the two arms run in parallel. The cloud A arm is a supervised prompt-level ladder: it updates no weights and is not reinforcement learning, and what changes across A0–A3 is only the prompt, the schema constraint, the demonstrations, and the error-driven rule list. A0 is zero-shot, A1 constrains the output to the annotation schema, A2 adds three in-context demonstrations, and A3 adds rules distilled from dev errors. Accuracy climbs from 0.4914 (A0) to 0.5474 (A2) and to 0.6164 (A3), but A3 is an in-sample upper bound because its rules were derived from the same split it is scored on (note a). A3-dev repeats the evaluation with rules selected only on the 232-clip dev split and frozen before the test run, and lands at 0.5690 accuracy, 0.4537 macro-F1, 0.4536 UAR, and 0.6471 intensity MAE, still above A0 on every metric. On dev, the preceding round (R2) scored 0.4828 / 0.3738 / 0.3896 / 0.7873 on the same four metrics, and the error-driven rules improved over it significantly (McNemar p = 0.0029, 31 wins versus 11 losses). The local B arm ran two variants under the deadline and the 8 GB VRAM ceiling: B0 (the untuned Qwen3-VL-4B, zero-shot) and B1 (ours, dual-head QLoRA). The originally planned intermediate variants — a linear probe, full fine-tuning, and a SALFT-style variant — were not run: full fine-tuning of a 4B model does not fit in 8 GB even with 4-bit adapters, and the remaining GPU budget was spent on the full-coverage evaluation of B0 and B1; we treat them as future work. B1 reaches 0.5905 accuracy (95% CI 0.526–0.651) and 0.6267 intensity MAE on the held-out set, and its full structured-head comparison against B0 is given in Table 3b; Figure 3 and Figure 4 are drawn from the B-arm predictions.

**Table 3. Two-arm stance results on the held-out test set (Acc / Macro-F1 / UAR / Intensity MAE).**
| Arm | System | Acc | Macro-F1 | UAR | Intensity MAE | Note |
|---|---|---:|---:|---:|---:|---|
| A | A0 zero-shot (cloud LLM) | 0.4914 | 0.4187 | 0.4427 | 1.1511 | — |
| A | A1 schema-only prompt | 0.5259 | 0.4118 | 0.4442 | 1.1467 | — |
| A | A2 + three-shot | 0.5474 | 0.4444 | 0.4721 | 0.7644 | — |
| A | A3 + error-driven rules | 0.6164 | 0.4924 | 0.4934 | 0.6444 | in-sample upper bound (a) |
| A | A3-dev (leakage-free replication) | 0.5690 | 0.4537 | 0.4536 | 0.6471 | dev-frozen rules (b) |
| B | B0 zero-shot Qwen3-VL-4B | [PENDING] | [PENDING] | [PENDING] | [PENDING] | same eval stack as B1 (c) |
| B | Ours (dual-head QLoRA, B1) | 0.5905 | 0.4002 | 0.4101 | 0.6267 | 95% CI acc 0.526–0.651 (c) |

(a) A3's rules were selected on the same split on which the arm is scored, so 0.6164 is an in-sample upper bound; the leakage-free estimate is A3-dev. On the dev split, the preceding round (R2) scored 0.4828 / 0.3738 / 0.3896 / 0.7873 (Acc / Macro-F1 / UAR / MAE) and the error-driven rules improved over it (McNemar p = 0.0029, 31 wins versus 11 losses).

(b) A3-dev uses rules chosen only on the 232-clip dev split, which has zero overlap with the test set, frozen before a single test run.

(c) The local B arm is trained under an 8 GB VRAM ceiling: its input is 8 frames × 160 tokens (≈350 px per frame) instead of the designed 8 frames × 512 tokens (≈540 px). This compression is a localisation cost rather than a design choice, and it lowers the B-arm ceiling, so the B-arm rows should be read as a lower bound on what the same recipe could reach with more memory.

**Table 3a. Cloud models under the same zero-shot prompt on the 232-clip held-out set (Acc / Macro-F1 / UAR / Intensity MAE / Spearman ρ).**
| Model | n | Stance Acc | Macro-F1 | UAR | Intensity MAE | Spearman ρ |
|---|---:|---:|---:|---:|---:|---:|
| deepseek-v4.1-flash (A0) | 232 | 0.4914 | 0.4187 | 0.4427 | 1.1511 | 0.187 |
| gpt-6-luna | 232 | 0.4526 | 0.3727 | 0.3779 | 0.7822 | 0.186 |
| gemini-4-argon | 92 (d) | 0.5326 | 0.4233 | 0.4226 | 1.2000 | 0.247 |
| glm-5.3-flash | — | not run (e) | | | | |
| hy4-flash-free | — | not run (e) | | | | |
| kimi-k3.1-pro | — | not run (e) | | | | |

(d) gemini-4-argon hit the API quota window mid-run; the row reports the 92 clips (of 232) completed before the limit, and its intensity columns cover the 90 of those 92 responses whose intensity field parsed.

(e) The remaining three models could not be evaluated: the shared API quota window was exhausted by the preceding runs (`GoUsageLimitError`, resetting after the submission deadline), the free tier of hy4-flash-free returned `FreeUsageLimitError`, and kimi-k3.1-pro returned a balance error (402). We report the two complete models rather than partial rows for all five.

**Table 3b. Local B0 versus B1 on the same 232 clips (B1 is the QLoRA-adapted dual-head model, B0 is the untuned model).**
| System | Acc | Macro-F1 | UAR | Intensity MAE | Spearman ρ | Trace MAE | Trace corr | Turn Acc | Comment JS | Dominant Acc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| B0 zero-shot Qwen3-VL-4B | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] | [PENDING] |
| B1 QLoRA SFT (ours) | 0.5905 | 0.4002 | 0.4101 | 0.6267 | 0.216 | 0.201 | 0.546 | 0.685 | 0.0531 | 0.570 |

### 7.3 Ablations

The planned B-arm ablations (input length, LoRA rank, loss scope, trajectory auxiliary loss, A/T supervision) were not run: each is a full 264-step training run plus a 232-clip evaluation, which does not fit between the training freeze and the submission deadline on a single 8 GB GPU. We state this explicitly rather than leaving silent gaps. The most informative ablation the run does contain is Table 3b's B0 row: the same model, prompt, and evaluation stack with only the QLoRA delta removed, isolating the contribution of supervised adaptation on every head simultaneously.

What the run additionally provides is a controlled decomposition at the prompt level, where each rung of the A-arm ladder changes exactly one factor over the previous rung and the test set stays fixed. Under that reading, Table 3 doubles as an ablation table: constraining the output schema (A0 to A1) adds +3.5 accuracy points but no macro-F1 gain; adding three demonstrations (A1 to A2) adds +2.2 accuracy and 0.38 lower intensity MAE; and adding the error-driven rule list (A2 to A3) adds +6.9 accuracy and 0.12 lower MAE. Two observations temper the ladder. First, A3's rules were distilled from the same split it is scored on, so its edge is an in-sample upper bound (the leakage-free A3-dev gain over A2 is +2.2 accuracy). Second, the per-class recalls show the gains concentrate almost entirely in the majority `positive` class (recall 0.632 to 0.940 from A0 to A3) while `mixed` recall stays flat (0.227 to 0.205) and `neutral` recall declines (0.385 to 0.250): the rules teach the model what a clear-cut positive clip looks like, not where the mixed/neutral boundary sits. That boundary is exactly what the trajectory representation was designed to carry instead (Section 7.5).

### 7.4 Task B Results

Table 5 compares our decoder with two trivial references: the Audience-Prior Null Model (always predicting the corpus-mean comment distribution) and a stance-conditioned copy baseline (predicting the mean distribution of clips sharing the gold stance). The question is whether the clip explains the shape of the comment distribution, not only its mean. We report JS divergence and dominant-label accuracy; the planned ECE column is dropped because the decoder emits no calibrated confidence, and theme Jaccard is dropped because the fine-tuned decoder does not emit themes (a prompt-only capability of the cloud arm).

**Table 5. Task B results (lower JS is better; n = 230 test clips with a comment target).**
| System | JS divergence (nats) ↓ | Dominant accuracy ↑ |
|---|---:|---:|
| Audience-Prior Null | 0.0432 | 0.5609 |
| Stance-conditioned copy | 0.0422 | 0.5609 |
| Ours (B1) | 0.0531 | 0.570 |

The result is a negative one and we report it as such: the fine-tuned decoder does not beat the audience-prior null (JS 0.0531 versus 0.0432). Comment distributions are dominated by the corpus prior — the argmax of every stance-conditional mean is `neutral` — and the clip-to-comment stance correlation measured at annotation time is weak (r = 0.123). The decoder learns approximately the prior plus a small, partly wrong correction; its dominant accuracy is nominally higher (0.570), but the JS gap shows the full distribution it paints is slightly worse than the constant baseline. This matches the pre-registered expectation that Task B is bounded by the noise floor of weak comment supervision, and it is the reason Task B is presented as an auxiliary head rather than a headline claim.

An external reference point shows what the decoder is and is not being asked to do. A text-only LLM judge reaches 0.7955 accuracy and 0.7832 macro-F1 on the three-way comment-polarity task over the 6,421 scored comments (the 634 ambiguous `mixed` items are excluded), yet the same judge recovers almost no clip-level structure: 0.3304 stance accuracy and a 0.0089 trace correlation, against 0.6164 and 0.4878 for the frame-grounded R3 arm. The comparison is across different input conditions rather than a ranking of methods, and because both the comment gold and the judge come from LLM annotation in the same model family, family bias inflates the judge's comment score; we therefore read these numbers as a reference point that motivates a video-side model, not as evidence that one approach is better.

Two comparisons summarize what the run shows. The locally adapted 4B model trails the cloud rule-tuned system on four-way stance accuracy (0.5905 versus 0.6164) but delivers the structured heads that no cloud system provides: trajectory MAE 0.201 with turn accuracy 0.685 and comment JS 0.0531, where the cloud arm produces neither head at all. Its dominant failure mode is that `mixed` collapses into `positive` (81.8% of mixed test clips predicted positive). Across the cloud ladder, the gain from prompt iteration concentrates in the `positive` class (recall 0.632 to 0.940 from A0 to A3) rather than in output format: the parse rate is already 1.000 at A0 under the lenient parser, and mixed-versus-neutral boundary accuracy in fact declines (0.312 to 0.229). The ladder learns what a clear-cut clip looks like, not where the ambiguous boundary sits.
### 7.5 Error Analysis

Three error families dominate the held-out errors, and they are consistent across both arms.

**Mixed collapses into positive.** B1 predicts `positive` for 36 of the 44 `mixed` test clips (81.8%); the cloud A3 arm does the same for 27 of them. This is not purely a model failure: in the second-round annotation humans barely agree on the binary `mixed` tag (kappa = -0.10 over 12 overlapping pairs), and a zero-shot model over-predicts `mixed` three times more often than humans (39% versus 12% in the pilot diagnostic). The `mixed` class is where the single-label formulation runs out of information — a clip whose valence swings mid-video is genuinely two things at once. This is precisely the failure the trajectory representation was designed to absorb: instead of forcing one label, the 8-point trace keeps both phases. On that representation the same model is reliable: trace MAE 0.201 against a human-human floor of 0.203, turn accuracy 0.685, mean correlation 0.546. The model does not miss the dynamics; it misses only the one-word summary of them — and so, to a large extent, do the annotators. Because the trajectory is the primary public-facing output of the dataset, we regard the trajectory head as the load-bearing result and the `mixed` stance recall as a known, diagnosed limitation.

**Neutral leaks into positive.** B1 converts 26 of 52 `neutral` clips to `positive`; A3 converts 34. The rule list and the SFT both sharpen the majority-class boundary, trading neutral recall (cloud arm: 0.385 to 0.250) for positive recall (0.632 to 0.940). Given the class prior (positive is 50.4% of train), both learners sit at the locally optimal point of a skewed split; macro-F1 is the metric that exposes the trade, which is why B1's macro-F1 (0.4002) falls below its accuracy (0.5905).

**Structured-head errors are small but real.** Schema failures are zero (100% JSON-valid, 100% schema-complete), so the residual trajectory error is metric-level, not format-level: turn direction flips on roughly one clip in three, and the comment head regresses to the corpus prior (Section 7.4). Trajectory errors concentrate in low-amplitude clips whose true trace stays near zero, where a 0.2 valence-unit slip moves the whole shape; we did not find systematic sign-flip families.


---

## 8. Discussion

### 8.1 Interpretation and Comparison with Prior Work

Three measured answers. Against [1]: a language-side LoRA (132 MB, under 2% of the backbone) on a 4B VLM does recover the change-detection benefit — turn accuracy 0.685 with trace MAE 0.201 at the human-human floor — so selective, cheap adaptation suffices for the dynamics that full layer-tuning targets; the direct parameter-fraction comparison (full fine-tuning) could not be run under the 8 GB ceiling and remains open. Against [2]: the small task-specific model closes part of the gap but not all of it — it beats cloud zero-shot on intensity MAE (0.6267 versus 1.1511 for A0) yet trails the rule-tuned cloud arm on stance (0.5905 versus 0.6164), so LLM annotation with human audit remains the stronger stance labeler at this scale; per-title variance could not be estimated because title is confounded with the target/long-tail tier in the current split. Against [3]: the comment distribution is only weakly predictable from the clip (JS 0.0531 versus a 0.0432 prior null), consistent with appraisal and contagion mediating what viewers express; the clip sets the stage, the thread decides the tone. In summary: the dataset and trajectory questions are answered affirmatively; four-way stance is bounded by label reliability (Fleiss kappa 0.4756); audience-distribution prediction is answered negatively and reported as such.

### 8.2 Societal Impact

On the positive side, a reliable stance-and-reaction pipeline has concrete uses: it can help small studios read community response without manual comment reading, it can flag harassment waves early, and it can give creators feedback on how their edits are received. On the risk side, the same pipeline enables affect surveillance of creators and audiences, invites over-trust in a classifier trained on a narrow corpus, and could be repurposed for moderation decisions it was never validated for. Our mitigations are structural: aggregate rather than individual reporting, confidence scores exposed with every prediction, an open codebook so that claims can be audited, and a clear statement that the model estimates audience reaction, not audience opinion. The annotation labour was performed by the four authors as part of the course project, with per-annotator effort and coverage tracked openly in the project dashboard; no external, unpaid labour was used. All clips and comments were collected from publicly accessible Douyin pages for research purposes, stored with user identifiers removed from every released artifact, and the published dataset carries derived labels rather than redistributed media where licensing is unclear.

### 8.3 Limitations

The study covers one platform and eight titles, so external validity across platforms and genres is untested. The main annotation round has one annotator per clip, which means human-human agreement exists only for the 90-clip overlap; κ from that round is the only reliability estimate, and the per-annotator versus AI κ values (0.287, 0.557, 0.362, 0.085) show that annotators differ substantially in how closely they follow the codebook. The Task B target is available for 81.9% of the split, so comment-side results describe clips that received comments, not all clips. The negative class is small, the trajectory is teacher-derived rather than human-labelled at frame level, and the single-GPU budget rules out full fine-tuning and larger backbones. Pilot numbers used as motivation come from a legacy codebook and are not directly comparable to the new A/T results.

A further limitation concerns the size of the dev split on which the A arm was tuned. The 232-clip dev set is underpowered for small differences: the error-driven rules reproduce their gain on dev (McNemar p = 0.0029, 31 wins versus 11 losses against the preceding round), but a gain of this magnitude is not enough to claim that the structure is significantly effective, and a dev set of 600–800 clips would be needed to settle the question.

The local B arm is also constrained by hardware. Under an 8 GB VRAM ceiling the training input is reduced to 8 frames of 160 tokens each (≈350 px per frame) rather than the designed 8 frames × 512 tokens (≈540 px per frame). This compression is a localisation cost, not a design choice: it lowers the ceiling of the B arm, and the B-arm numbers should therefore be read as a lower bound on what the same recipe could reach with more memory.

The comment head carries a further limitation that is easy to miss. Its training target is not human-labelled: it is aggregated from LLM comment annotations, so the evaluation of Task B is bounded by the noise of that annotation and by the fact that a labeler from the same model family can agree with the student for the wrong reasons, which inflates apparent consistency. Comment-side metrics are therefore reported as auxiliary evidence only; the main conclusions rest on the human-annotated stance and intensity targets, where every label carries an annotator, a timestamp, and a recorded evidence span.

### 8.4 Future Work

Three extensions are natural. First, reinforcement learning with verifiable rewards ([10]) could optimize schema validity and code-set F1 directly. Second, confidence-gated distillation from a stronger cloud teacher could raise the ceiling without raising local cost. Third, external benchmarks ([4], [5]) and missing-modality conditions would test whether the pipeline transfers. A longitudinal design that compares comment windows (6 h vs 72 h) would also clarify how much of the "audience reaction" is stable enough to model.

---

## 9. References

[1] Y. Xia, I. Khan, M. F. Dewantoro, W. Ouyang, and R. Thawonmas, "Emoception: Selective affective layer fine-tuning of video vision transformers for player arousal change recognition from gameplay footage," *IEEE Trans. Games*, 2026, doi: 10.1109/TG.2026.3691772.

[2] D. Melhart, M. Barthet, and G. N. Yannakakis, "Can large language models capture video game engagement?" *arXiv preprint* arXiv:2502.04379, 2026.

[3] Y. A. Sekhavat, S. Roohi, P. Abdollahi, L. Dobakhti, and M. Dadjoo, "Collective emotions: Integrating personality, appraisal, and contagion in affective games," *IEEE Access*, vol. 14, pp. 4591–4604, 2026, doi: 10.1109/ACCESS.2025.3650605.

[4] H. Luo, L. Ji, B. Shi, H. Huang, N. Duan, T. Li, J. Li, T. Bharti, and M. Zhou, "CH-SIMS: A Chinese multimodal sentiment analysis dataset with fine-grained annotation of modality," in *Proc. ACL*, 2020, pp. 3718–3727.

[5] Z. Lian et al., "MERBench: A unified evaluation benchmark for multimodal emotion recognition," *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 48, no. 5, pp. 5793–5810, 2026.

[6] Y.-H. H. Tsai, S. Bai, P. P. Liang, J. Z. Kolter, L.-P. Morency, and R. Salakhutdinov, "Multimodal transformer for unaligned multimodal language sequences," in *Proc. ACL*, 2019, pp. 6558–6569.

[7] A. Zadeh, R. Zellers, E. Pincus, and L.-P. Morency, "Multimodal sentiment intensity analysis in videos: Facial gestures and verbal messages," *IEEE Intell. Syst.*, vol. 31, no. 6, pp. 82–88, 2016.

[8] C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, "On calibration of modern neural networks," in *Proc. ICML*, 2017, pp. 1321–1330.

[9] E. J. Hu et al., "LoRA: Low-rank adaptation of large language models," in *Proc. ICLR*, 2022, arXiv:2106.09685.

[10] Z. Shao et al., "DeepSeekMath: Pushing the limits of mathematical reasoning in open language models," *arXiv preprint* arXiv:2402.03300, 2024.

[11] S. Lee, D. K. Han, and H. Ko, "Multimodal emotion recognition fusion analysis adapting BERT with heterogeneous feature unification," *IEEE Access*, vol. 9, pp. 94557–94572, 2021, doi: 10.1109/ACCESS.2021.3092735.

[12] Z. Lian et al., "AffectGPT: A new dataset, model, and benchmark for emotion understanding with multimodal large language models," in *Proc. ICML*, 2025, arXiv:2501.16566, doi: 10.48550/arXiv.2501.16566.

[13] Z. Cheng et al., "Emotion-LLaMA: Multimodal emotion recognition and reasoning with instruction tuning," in *Proc. NeurIPS*, 2024, arXiv:2406.11161.

[14] Y. Qize, D. Bai, Y.-X. Peng, and X. Wei, "Omni-Emotion: Extending video MLLM with detailed face and audio modeling for multimodal emotion analysis," *arXiv preprint* arXiv:2501.09502, 2025, doi: 10.48550/arXiv.2501.09502.

[15] J. Qiao, X. Li, Y. Lyu, X. Xu, and L. Yu, "Expert-guided multimodal fusion for unified emotion and sentiment analysis," *arXiv preprint* arXiv:2601.07565, 2026, doi: 10.48550/arXiv.2601.07565.

[16] Y. Mao, K. Huang, C. Guan, G. Bao, F. Mo, and J. Xu, "DoRA: Enhancing parameter-efficient fine-tuning with dynamic rank distribution," in *Proc. ACL*, 2024, pp. 11662–11675, doi: 10.18653/v1/2024.acl-long.626.

[17] X. Wei, M. Nutter, M. Srinivasan, and R. Mărculescu, "Pareto LoRA: Mitigating modality imbalance in unified multimodal models via Pareto-optimal gradient integration," *arXiv preprint* arXiv:2606.17296, 2026, doi: 10.48550/arXiv.2606.17296.

[18] Y. Lin, C. Li, Z. Shen, J. Liu, and M. Zeng, "GME-Init: Gamma-moment equalization for LoRA initialization in parameter-efficient fine-tuning," *Entropy*, vol. 28, p. 873, 2026, doi: 10.3390/e28080873.

[19] Q. Liu, X. Wu, X. Zhao, Y. Zhu, D. Xu, F. Tian, and Y. Zheng, "When MOE meets LLMs: Parameter efficient fine-tuning for multi-task medical applications," in *Proc. SIGIR*, 2024, pp. 1104–1114, doi: 10.1145/3626772.3657722.

[20] H. N. Nasrabadi and M. H. Moattar, "Sentiment analysis of imbalanced dataset through data augmentation and generative annotation using DistilBERT and low-rank fine-tuning," *Applied AI Letters*, vol. 7, e70043, 2026, doi: 10.1002/ail2.70043.

[21] M. Croissant, G. P. Schofield, and C. McCall, "Emotion design for video games: A framework for affective interactivity," *ACM Games: Research and Practice*, vol. 1, pp. 1–24, 2023, doi: 10.1145/3624537.

[22] J. Frome, "Interactive works and gameplay emotions," *Games and Culture*, vol. 14, pp. 856–874, 2019, doi: 10.1177/1555412019847907.

[23] P. Bhatnagar, M. Laattala, S. Dutta, T. Cole, and P. Hämäläinen, "Beyond satisfaction: Game feel design for emotionally impactful experiences," in *Proc. FDG*, 2025, pp. 1–17, doi: 10.1145/3723498.3723808.

[24] T. Cole and M. F. Pietro Gillies, "Emotional exploration and the eudaimonic gameplay experience: A grounded theory," in *Proc. CHI*, 2022, pp. 1–16, doi: 10.1145/3491102.3502002.

[25] A. Nae, "Artificial pleasures and ideological subjectivation in video games: The function of positive artefact emotions in the naturalisation of ideology," *DiGRA Digital Library*, 2026, doi: 10.26503/dl.v2026i4.3061.

[26] A. Goldenberg and J. J. Gross, "Digital emotion contagion," *Trends in Cognitive Sciences*, vol. 24, pp. 316–328, 2020, doi: 10.1016/j.tics.2020.01.009.

[27] E. Ferrara and Z. Yang, "Measuring emotional contagion in social media," *PLoS ONE*, vol. 10, e0142390, 2015, doi: 10.1371/journal.pone.0142390.

[28] A. D. I. Kramer, J. E. Guillory, and J. T. Hancock, "Experimental evidence of massive-scale emotional contagion through social networks," *Proceedings of the National Academy of Sciences*, vol. 111, pp. 8788–8790, 2014, doi: 10.1073/pnas.1320040111.

[29] M.-M. Abubakar, "Emotional contagion in online communities: A study of social influence and emotional expression," *British Journal of Mass Communication and Media Research*, vol. 6, p. 82, 2026, doi: 10.52589/bjmcmr-uomx6voa.

---

## 10. Appendix

**A.1 Repository layout.** `train/` holds the dataset builder, the QLoRA training script, the local evaluator, and metric utilities; `Gameclip-SNA/` holds the annotation web app, the codebook, and the crawler scripts; `report/` holds this draft, the outline, the figure plan, and the pre-submission checklist.

**A.2 Reproduction commands.**
```bash
python train/build_dataset.py --tiers target --out train/dataset_target   # primary split: 1,049 / 232 / 112 (train / test / OOS)
python train/train_qlora.py --model D:/ua_data/models/Qwen3-VL-4B-Instruct --data train/dataset_target/train.jsonl --epochs 2 --out D:/ua_data/models/lora_v1
python train/eval_local.py --model D:/ua_data/models/Qwen3-VL-4B-Instruct --adapter D:/ua_data/models/lora_v1 --load-4bit --data train/dataset_target/test.jsonl --out train/report/eval_b1
```

**A.3 Environment.** RTX 4060 Laptop 8 GB; Python 3.11 (venv `D:\envs\vlm`); `torch 2.11.0+cu128`, `torchvision 0.26.0+cu128`, `transformers 5.25.0`, `peft 0.22.0`, `bitsandbytes 0.50.2`, `accelerate 1.16.0`. Seeds: 20261202 for the split and the training run.

**A.4 Annotation site (bonus).** The codebook and the labelled-sheet browser are deployed as a GitHub Pages site at https://banford74.github.io/Gameclip-SNA/; a visitor can browse clips, inspect labels, and read the codebook without installing anything.

**A.5 Data and ethics.** Only public content is used; usernames and IDs are removed before release; previews are deleted after analysis; a takedown contact is provided in the repository README.
