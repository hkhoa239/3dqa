# Code survey of 2025–2026 visual-token compression methods, and next moves for EMQ

*Survey date: 2026-11-27. All statements about the methods come from reading the code in `third_party/`, plus two papers in `ref/` for which no code is available. Numbers for our own runs are seed 0, full splits, paired against CoVeR on the same questions with an exact McNemar test.*

## 0. Our constraints, and why this survey

The goal is a method that beats CoVeR (arXiv 2609.08345) on ScanQA and SQA3D with LLaVA-OneVision-7B: 12 views, 8,748 tokens, budgets 14% (1,225) and 40% (3,499). The rules:

- **R1** Training-free.
- **R2** No LLM forward pass before the kept tokens are decided. A scene prefill or question probe counts as cheating.
- **R3** Question-free is preferred.
- **R4** The method must contain e-means and come with proofs.

Status: every question-free EMQ variant we ran ties CoVeR within noise. That covers about fifteen variants, among them `rp`, `bv`, OT, `tilt`, and the eight perspectives of §9.14. SigLIP text relevance (`rel=sgL`) also ties. The only clear win came from running the LLM before selection, which breaks R2.

| Our best LLM-free variants (EM, net vs CoVeR, p) | SQA3D 14% | SQA3D 40% | ScanQA 14% | ScanQA 40% |
|---|---|---|---|---|
| CoVeR (same run) | 50.92 | 51.38 | 27.49 | 29.09 |
| `sal=0.5` (question-free) | 51.32 (+14, 0.43) | 51.26 (−4, 0.81) | 27.79 (+14, 0.48) | 28.88 (−10, 0.52) |
| `bal` (question-free) | 49.70 (−43, 0.015) | 51.72 (+12, 0.39) | 27.21 (−13, 0.51) | 29.03 (−3, 0.88) |
| `rel=sgL` (SigLIP text, no LLM) | 50.33 (−21, 0.26) | 51.21 (−6, 0.69) | 27.96 (+22, 0.27) | 27.89 (−10, 0.49)* |

\*The `sgL` run had no CoVeR in its own job, so it is paired by question against the CoVeR of another job. ScanQA 40% uses the questions that job had finished when this pairing was computed.

**Ceiling fact.** On ScanQA, the full 8,748-token model is *not* better than CoVeR. On the 1,169-question subset the full model scores 29.17, against CoVeR's 29.77 at 14% and 29.60 at 40%. On a 500-question subset it scores 26.6 against CoVeR's 29.2 at 40%. The full model has **never been run on SQA3D**.

---

## 1. Summary table

| Method | Venue | Code checked | Backbone(s) | R1 training-free | R2 no LLM before selection | R3 question-free | Output to the LLM |
|---|---|---|---|---|---|---|---|
| **3DZip** | ECCV'26 | `3DZip/llava/model/multimodal_encoder/video_encoder.py` | LLaVA-3D | yes | yes | yes | **averaged** features (voxel means, then anchor merge) |
| **GeoGR** (GeoSemZip + GroupRoute) | arXiv 2610.13035 | `GeoGR/algorithm/Video-3D-LLM/llava/model/multimodal_compressor/voxel_vtc_post/compressor.py` | LLaVA-OV-7B, Video-3D LLM | **no** (2-stage LLM fine-tune) | GeoSemZip yes; GroupRoute **no** | GeoSemZip yes; GroupRoute **no** | voxel means plus a residual-merged context |
| **AnchorPrune** | ECCV'26 | `AnchorPrune/anchorprune/selection.py`, `llava.py`, `qwen.py` | LLaVA-1.5, Qwen2.5-VL (2D) | yes | yes | **no** (CLIP text, or LLM word embeddings) | original tokens |
| **AVIOT** | arXiv 2608.20473 | `AVIOT/aviot/modeling/temporal.py`, `multiscale.py` | video LLM (own checkpoint) | **no** (learned metric, compressor, LLM) | yes | **no** (learned question metric) | **OT barycentres** (averaged) |
| **Hi-Lo Prune** | CVPR'26 | `Hi-Lo_Prune/hilo_prune/selection.py`, `models/qwen3_vl/…` | Qwen3-VL (2D) | yes | selection yes; then 3K tokens run LLM layers 0–1 | yes | original tokens; 2K candidates removed at layer 2 |
| **HAP** | EMNLP'26 | `HAP/llava/llava/model/language_model/modeling_llama_hap.py` | LLaVA-1.5, Qwen-VL, InternVL | yes | **no** (prunes inside the LLM) | **no** | original tokens, pruned progressively |
| **ST-Pruner** | WACV'27 | `ST-Pruner/stpruner/pruner.py` | LLaVA-1.5/NeXT, Video-LLaVA | yes | yes | **no** (CLIP text) | original tokens |
| **DyMU** | 2025 | `dymu/src/open_clip/tome.py`, `dymu/LLaVA/…/llava_llama_w_exact_vtu_attn.py` | LLaVA-1.5, LLaVA-OV | yes (thresholds from data statistics) | yes | yes | **merged in the ViT**; the LLM sees a virtually unmerged full length |
| **SegPruner** | (patch) | `SegPruner/patches/0001-SeGPruner.patch`; GeoGR reimplementation in `spatial_selection/compressor.py` | LLaVA-OV | yes | yes | yes | original tokens |
| *ReMiC* (paper only) | arXiv 2611.28124 | `ref/2611.28124v1.pdf` | Video-3D LLM, Ross3D, GS-Reasoner | yes | yes | yes | original tokens |
| *Token routing for novel view synthesis* (paper only) | arXiv 2611.31156 | `ref/2611.31156v1.pdf` | LagerNVS | **no** (trained router plus LoRA) | yes (router) | **no** (per target view) | original tokens |

Only four methods satisfy R1–R3 together: 3DZip, Hi-Lo's selection stage, DyMU and SegPruner, plus ReMiC from paper. All four combine geometry, diversity and saliency, which is the same space EMQ already covers.

---

## 2. Method by method

### 2.1 3DZip: voxelize, DPP anchors, cosine merge

**Pipeline (`video_encoder.py`, `POOLING=3dzip`).**
1. Back-project patches to 3D and add LLaVA-3D's spatial position embedding to the features.
2. `scatter_mean` the features and coordinates inside 0.2 m voxels.
3. Run greedy DPP MAP on the cosine kernel $L = \hat F\hat F^\top$ of the voxel features. This is an incremental Cholesky: pick $\arg\max d_j$, update $d \leftarrow d - c_t^2$. It selects $k$ anchors.
4. Assign every other voxel to its cosine-nearest anchor, but only if the two are within `MERGE_CUTOFF = 5` voxel cells.
5. The anchor feature becomes $(f_a + \sum f_j)/(1 + n_a)$, and the anchor's xyz is kept.

**Objective.** Stage 3 maximizes $\log\det L_S$, the squared volume spanned by the selected features, which rewards diversity. Greedy MAP is a $1/e$-type heuristic. Stages 2 and 4 have no objective; they are averaging.

**Relevance to us.** It is question-free and training-free, but the LLM receives *averaged* tokens. That works for LLaVA-3D because its LLM was trained on voxel-pooled tokens. On frozen LLaVA-OV, averaging hurt us: 28.31 vs 28.91 for mean vs medoid emission on ScanQA at 14%, and the merged-pool family lost 4–7 EM on SQA3D. The DPP stage is a diversity objective, the $s\to\infty$ end of our seeding family. In ReMiC's Table 1, 3DZip vs CoVeR on SQA3D is −0.34 to +0.35, which is noise.

### 2.2 GeoGR: GeoSemZip (projector side) and GroupRoute (decoder side)

**GeoSemZip pipeline (`voxel_vtc_visionzip`).**
1. Average projector features inside 0.1 m voxels.
2. Score each voxel by the **max** SigLIP attention its patches *receive*: last layer of LLaVA-OV's tower, mean over query patches and heads, 2D-pooled.
3. Budget $M = \min(\#\text{voxels}, \lceil 0.3N\rceil)$.
4. The top-saliency voxels get `dominant_ratio` of $M$: 0.85 per the docs, 0.75 as the code default.
5. The rest are *contextual* anchors, taken at a constant stride along the **Morton (Z-order) curve** of the remaining voxels.
6. **Residual merge.** Every unselected voxel is assigned to a contextual anchor by cosine, and the anchor becomes `anchor + mean(assigned)`. That is a sum, not an average, so its scale is off-distribution unless the model is trained for it.
7. `grid_drop` serialization keeps the native order and frame association.

**GroupRoute.** Visual tokens enter at decoder layer 8 and leave at layer 24. At anchor layers 9 and 13, the final prompt token's attention ranks visual tokens; half run the following blocks and half skip them, and the groups are recomputed at the next anchor.

**Objective.** None explicit. It is a saliency top-k plus a space-filling-curve stride, and the merge is a heuristic.

**Relevance to us.** It needs **two fine-tuning stages** (stage I trains the projector and full LLM, stage II trains the LLM), so it is not comparable to training-free methods. GroupRoute uses the LLM and the question, which breaks R2. Its saliency signal is close to our `sal`, and its Morton stride is a cheaper stand-in for CoVeR's coverage. Other compressors in the repo:

| Compressor | What it does |
|---|---|
| `voxel_geosem_anchorprune` | linear score $0.45\,\text{attn} + 0.20\,\text{view support} + 0.15\,\text{heterogeneity} + 0.20\,\text{boundaryness}$ |
| `spatial_kcenter_merge` | attention seeds, then a 3D k-center greedy blended with saliency |
| `segpruner` | GeoGR's reimplementation of SegPruner (§2.9) |

These are geometry, saliency and boundary heuristics. EMQ's joint $[p; f]$ metric already allocates more where features vary.

### 2.3 AnchorPrune: protected relevance anchor, then importance-weighted novelty

**Pipeline (`selection.py`).**
1. **Stage 1, protected anchor.** Rank tokens by query relevance. Keep the top $K_{\min}$. Scan further relevance-ranked tokens up to $0.5K$, counting those whose cosine novelty $\Delta(i;A_{\min}) = \min_{j}(1-\cos(h_i,h_j))$ exceeds $\tau = 0.2$. Stop when the cumulative count reaches 3. No diversity penalty applies inside the anchor.
2. **Stage 2, expansion.** Greedy $\arg\max_i\ p_i\cdot\Delta(i;S)$: an importance-weighted farthest-point step in cosine space. $p_i$ is the CLS attention for LLaVA, or the attention received in the vision encoder for Qwen.
3. Restore native order.

**Relevance signals, which use no LLM forward:**
- **LLaVA:** the **negated** cosine between CLIP patch tokens passed through `post_layernorm` and `visual_projection`, and the CLIP text embedding. The sign flip matches the known "opposite visualization" of raw CLIP patch tokens.
- **Qwen:** $\max_t \cos(v_i, e_t)$ between *projected* visual tokens (the LLM's input space) and the question's **LLM input word embeddings** (`get_input_embeddings()(q_ids)`). That is an embedding-table lookup with zero transformer layers.

**Objective.** None global. Stage 2 is the greedy step for weighted k-center, i.e. weighted FPS.

**Relevance to us.** It is question-aware (R3), but satisfies R1 and R2. Two things are new to us:
- the *protected anchor*, which keeps diversity from displacing the most relevant tokens. EMQ uses relevance only as soft weights.
- the *word-embedding relevance in the LLM's own input space*, which needs no forward pass. We tested SigLIP text relevance through the MaskCLIP value path (parity). We never tested the word-embedding version, or the sign-flipped version. The flip may not apply to the MaskCLIP path, whose sign is normally correct.

### 2.4 AVIOT: entropic optimal transport onto compact supports (trained)

**Pipeline (`temporal.py`, `multiscale.py`).**
1. **Learned metric.** Cost $C_{ij} = \|\phi(x_i)\odot h_\theta(q) - \phi(y_j)\odot h_\theta(q)\|^2$, where $\phi$ and $h_\theta$ are small MLPs and $q$ is the question.
2. **Log-domain unbalanced Sinkhorn** between uniform source weights (frames) and uniform target weights (supports). The KL relaxations $\rho_s, \rho_t$ appear as damped dual updates.
3. **Barycentric update** $y_j = \sum_i P_{ij}x_i / \sum_i P_{ij}$, repeated for a few rounds. This is entropic soft k-means, i.e. a Wasserstein barycentre.
4. **Segment budgets.** For each temporal segment, transport to a single pilot support. Allocation logits are the non-uniformity of the transport profile, $\text{mean}|P_{\cdot 1}/\sum - 1/n|$, plus a relevance prior. The softmax at temperature $T$ is rounded to integer budgets.
5. **Multi-scale.** Temporal plans are computed per spatial region at several block sizes, then fused by a *learned* gate.

**Objective.** The entropic OT distortion $\sum_{ij}P_{ij}C_{ij}$, which is also the training loss term.

**Relevance to us.** It is trained, question-aware, and outputs averaged supports. Its OT core is what our §9.10 OT e-means tried (balanced semi-discrete OT); that lost on SQA3D, and we dropped it. Its budget rule (more supports where one support transports poorly) is what k-means distortion already does.

### 2.5 Hi-Lo Prune: diversity at two levels, then fusion before pruning

**Pipeline (`selection.py`, `modeling_hilo_qwen3_vl.py`).**
1. **Low level.** Greedy diversity on **raw RGB pixels** of each merged 32×32 patch ($3\cdot32\cdot32$ dims). The update is $r \leftarrow r - K_{:,j}^2/K_{jj}$ using only the newest pivot, an approximation of greedy DPP. It keeps $3K$ candidates.
2. **High level.** The same greedy on the *projected* tokens of the candidates keeps $K$. The other $2K$ candidates form the "fusion set".
3. **PA-Fusion.** In LLM layers 0–1, all $3K$ tokens are present. For retained-token and text queries, attention logits to fusion-set keys that are both in the top 10% and have probability > 0.05 are scaled by $1+\lambda$, with $\lambda = 0.3$. This boosts information transfer into the retained tokens.
4. The fusion set is removed at layer 2.

**Objective.** A diversity heuristic, i.e. approximate log-det. The fusion step has none.

**Relevance to us.** The selection is question-free and happens before the LLM. But $3K$ tokens run the first two layers, so budgets are not comparable token-for-token, and the fusion is a hand-tuned attention edit. The useful idea is that **kept tokens should absorb information from the dropped ones before the dropped ones disappear**. §4 proposes a principled, feature-preserving version of that.

### 2.6 HAP: head-adaptive pruning inside the LLM

**Pipeline (`modeling_llama_hap.py`).**
1. During the LLM forward, collect text-to-visual attention per head.
2. Score each head's prompt-grounded quality: PAQ $=$ MI(text rows; bins of 9 visual tokens) $/$ $H$(visual marginal).
3. Aggregate heads with $\text{softmax}(\text{PAQ}/T)$ weights.
4. Prune to group budgets $N/(g+1)^2$ at chosen layers.

**Relevance to us.** It runs the LLM with the question before pruning, so it breaks R2. We already implemented PAQ (`_paq_scores` in `llava_qwen.py`) in an earlier method.

### 2.7 ST-Pruner: spectral saliency times negated text similarity

**Pipeline (`pruner.py`).** Per view, with ViT features $Z\in\mathbb R^{N\times d}$:
1. Randomized SVD at rank $R = N/8$ (`svd_lowrank`, `niter=2`).
2. Spectral saliency $\bar s_i = \sum_{k\le R}\sigma_k^{1/2}U_{ik}^2$: a $\sqrt\sigma$-weighted leverage score, i.e. how much token $i$ spans the dominant subspace.
3. Relevance $r = \text{minmax}(-\rho)$, with $\rho$ the CLIP patch–text cosine.
4. Score $g = \text{minmax}(\bar s)\cdot r$, then top-K per view.

**Objective.** None. Leverage scores are, however, the sampling probabilities of coreset and sketching theory for low-rank approximation.

**Relevance to us.** It is question-aware. The spectral part is a question-free importance weight in the same family as our `sal`, which led only at SQA3D 14%. The negated-similarity convention is shared with AnchorPrune and specific to raw CLIP patch tokens.

### 2.8 DyMU: dynamic merging in the ViT, virtual unmerging in the LLM

**Pipeline.**
1. **DToMe (`tome.py`).** In every ViT block, bipartite soft matching merges token pairs whose key similarity exceeds a per-layer threshold. The thresholds are running averages over a large image set; no weights are trained. Merging is size-weighted (`merge_wavg`), and the ViT uses **proportional attention**, adding $\log s$ (group size) to the attention logits.
2. **VTU in the LLM.** The LLM attends *as if* every merged token sat at all of its original positions.
   - The exact kernel (`vtu_atten_kernal`, LLaVA-1.5, eager mode only) gathers $Q$ and $K$ through `mapping_indices` and applies RoPE at the original positions. Outputs are re-merged by `scatter_mean`.
   - For LLaVA-OV, `repeat_merged_tokens` simply repeats each merged token at its original positions. The LLM sequence is then full length, so LLM FLOPs are not reduced.

**Objective.** None for the merge; it is threshold matching. VTU is an *exactness* device: if merged tokens equal their members, attention equals full-sequence attention.

**Relevance to us.** It is question-free and training-free, and it is the only method here that tries to make the LLM's attention **match the full sequence** while feeding merged content. The key mechanism, $\log s$ attention bias (proportional attention), works without averaging any features fed to the LLM. Our CorrMerge code has this hook (`_make_key_bias_hook`); it was only ever used together with merged features.

### 2.9 SegPruner: saliency top-k plus geometry-aware diversity

Per frame: keep the top `important_ratio` tokens by SigLIP attention, then fill with a farthest-point step on $\lambda\cdot$(semantic distance) $+(1-\lambda)\cdot$(3D distance), with $\lambda = 0.5$. This is CoVeR's FPS with appearance mixed in. It is question-free and training-free, and is covered by EMQ's joint metric.

### 2.10 Papers without code

- **ReMiC.** Minimax (k-center) hierarchical clustering on $d = \lambda(1-\cos) + (1-\lambda)\log_2(1+\hat d_x)$.
  - 196 Morton-order regions; minimax trees built per region; one joint cut over all of them using the no-inversion property; one reassignment and constrained reselection.
  - Question-free and training-free.
  - Its own tables show SQA3D vs CoVeR of +0.08 to +0.29 on Video-3D LLM and **−0.79 / −0.91** on Ross3D / GS-Reasoner at 10%. ScanQA gains are +0.3 to +1.0.
  - Its objective is the $r\to\infty$ end of our `rp` family, which lost on SQA3D (−56 / −24).
- **Token routing for novel view synthesis (2611.31156).**
  - A *trained* router predicts the decoder's attention mass per target viewpoint.
  - It is supervised with soft non-maximum suppression over cross-attention profiles: $\gamma_i = a_i(1-\max_{j\in S}\langle\pi_i,\pi_j\rangle)$.
  - The transferable insight is that redundancy should be judged by what a token *contributes*, not by its feature, because views encode the same surface with dissimilar tokens. Our coverage prior and CoVeR's voxel coverage already handle most cross-view duplication.

---

## 3. Cross-cutting findings

1. **Four signal families, all already in our design space.**
   - geometry and coverage: voxels, FPS, Morton order (CoVeR, 3DZip, GeoGR, SegPruner, ReMiC)
   - feature diversity: DPP, k-center, cosine novelty (3DZip, Hi-Lo, AnchorPrune stage 2, ReMiC)
   - saliency: encoder attention, spectral leverage (GeoGR, AnchorPrune, SegPruner, ST-Pruner)
   - question relevance (AnchorPrune, ST-Pruner, AVIOT, HAP, GroupRoute)

   EMQ's joint $[p; f]$ e-means with a coverage prior already spans the first three. Our eight-perspective study varied them and found nothing outside noise.
2. **Few methods state a global objective.** 3DZip (log-det), ReMiC (minimax radius), AVIOT (entropic OT) and EMQ (weighted k-means distortion with proofs) are the exceptions; the rest are greedy heuristics. Theory is a strength of EMQ, not a gap.
3. **Merging only works when the LLM has adapted to it.** GeoGR and AVIOT train for it, and 3DZip's LLaVA-3D was trained on pooled tokens. On frozen LLaVA-OV, merged features hurt us. Training-free methods on frozen models either prune (AnchorPrune, ST-Pruner, SegPruner) or merge *inside the ViT* with proportional attention (DyMU).
4. **Making the kept tokens carry the dropped ones is a recurring theme:** 3DZip and GeoGR merge, Hi-Lo uses PA-Fusion, DyMU uses proportional attention and VTU. The only version that changes neither the features nor the sequence length at the LLM interface is the $\log(\text{mass})$ attention bias.
5. **Every big win needs training or the question.** AVIOT and GeoGR train. AnchorPrune, ST-Pruner and HAP use the question, and they are evaluated on 2D image benchmarks where relevance matters more than coverage. Question-free 3D methods (3DZip, ReMiC, GeoSemZip, SegPruner) are within about ±0.3 EM of CoVeR on SQA3D in published tables, which is the same plateau we measure.
6. **Our plateau is very likely a ceiling, not a weakness of e-means.** On ScanQA the full-token model is no better than CoVeR. Any question-free method whose aim is a *more faithful* summary of the scene is bounded by the full model. That includes ReMiC, merging, mass-aware attention and footprint-based redundancy.

---

## 4. Suggested next moves (ranked)

### Move 0: measure the ceiling on SQA3D (decision gate, about 2 h GPU)

Run the **unpruned** 8,748-token model on all 3,519 SQA3D test questions: plain full prompt, seed 0, CoVeR at 40% in the same job. This is a reference, not a method; no selection happens.

- **If full ≤ CoVeR 40% + 0.5 EM:** no question-free fidelity method can beat CoVeR significantly on SQA3D. That rules out ReMiC-type, merge-type and Move 1. Skip to Move 2 or Move 4.
- **If full ≥ CoVeR 40% + 1 EM (about 35 net questions):** there is headroom for Move 1.

**Outcome (run 2026-11-27, `results/emq/full/sqa_full.jsonl`).** The full 8,748-token model scores **51.61** on SQA3D test, against CoVeR 40% at 51.38 in the same job (+8 net, $p = 0.66$) and CoVeR 14% at 50.92 (+24 net, $p = 0.25$). That is below the +0.5 EM line, so there is no measurable headroom. Move 1 is not justified by the gate.

### Move 1 (if the gate shows headroom): mass-aware attention for e-means prototypes

*Taken from:* DyMU's proportional attention and VTU, Hi-Lo's PA-Fusion, and the GeoGR/3DZip merges, made training-free and feature-preserving.

**Mechanism.** EMQ already produces clusters $C_k$ with medoids $m_k$ and raw member counts $n_k$. Keep exactly the same $K$ tokens. In every attention layer, add $\log n_k$ to the logit of key $m_k$, and 0 for text tokens. The hook exists (`_make_key_bias_hook`, sdpa backend).

**Proposition A (exact case).** Suppose every member of $C_k$ has the key and value of $m_k$ at a layer. Then for every query $q$ and head,

$$\frac{\sum_k n_k e^{q\cdot k_{m_k}}v_{m_k} + T(q)}{\sum_k n_k e^{q\cdot k_{m_k}} + Z_T(q)} = \frac{\sum_{i=1}^N e^{q\cdot k_i}v_i + T(q)}{\sum_{i=1}^N e^{q\cdot k_i} + Z_T(q)},$$

where $T$ and $Z_T$ are the text-token terms. So the visual-vs-text balance is also exact.

*Proof:* group the full sums by cluster. ∎

Plain pruning instead shrinks the visual part of every denominator by about $N/K$, roughly 7× at 14%.

**Proposition B (bound).** With within-cluster deviations $\delta k_i$ and $\delta v_i$, let $\varepsilon = \max_i |q\cdot\delta k_i|$. Then

$$\|A_{\text{full}}(q) - A_{\text{mass}}(q)\| \le \sum_i a_i\|\delta v_i\| + (e^{2\varepsilon}-1)\max_k\|v_{m_k}\|,$$

with $a_i$ the full attention weights. At layer 0, $\delta k$ and $\delta v$ are linear images of the token deviation $\delta x$. So the error is controlled by within-cluster distortion, which e-means minimizes and CoVeR's FPS does not. This gives a falsifiable prediction: EMQ+mass > CoVeR+Voronoi-mass > CoVeR.

**Coreset view.** The bound holds *for all queries*, so it is question-free by construction. The kept set with weights $n_k$ is a weighted coreset for the attention kernel.

**Fairness.** Same $K$ tokens and the same sequence length; no question and no LLM before selection; selection unchanged. The required ablation is CoVeR with each token assigned to its nearest kept CoVeR token in the same metric, and the same bias.

**Pre-checks, before any QA run:**
1. Unit test of Proposition A: a duplicated-token sequence vs the bias, at layer 0, with positions held equal.
2. A label-free fidelity check on 7 scenes: the KL divergence of the first answer token, full model vs pruned, with and without the bias, for EMQ and for CoVeR+mass. The LLM runs only after selection, for measurement. Go only if EMQ+mass lowers the KL clearly more than CoVeR+mass.

**Risks.**
- Members sit at different RoPE positions, and deeper layers mix context, so Proposition A holds only approximately.
- On ScanQA, pruning beats the full model. Re-spreading attention could *hurt* ScanQA even if it helps SQA3D.

### Move 2 (needs your decision on R3): LLM-free question relevance, done as AnchorPrune does it

This is only for the case where the gate shows no headroom. Then the only remaining fair lever is question relevance computed **without an LLM forward pass**.

**Mechanism.**
1. Relevance $r_i = \max_t \cos(\tilde v_i, e_t)$, where $\tilde v_i$ is LLaVA-OV's *projected* visual token and $e_t$ are Qwen2 input word embeddings of the question. This is an embedding-table lookup with zero transformer layers, as in AnchorPrune-Qwen.
2. A **protected anchor**: the top-relevance tokens, sized by AnchorPrune's novelty-patience rule. They are frozen as fixed centroids, which `e_means(fixed=…)` already supports.
3. Question-free e-means for the rest of the budget.

**Why it differs from what failed.** `sgL` used soft weights and SigLIP's text tower. This variant uses the LLM's own input space and a hard protected set. Neither has been tested.

**Pre-check (label-free for selection).** On ScanQA, use the annotated answer `object_ids` and ScanNet instance masks to measure how often the top-relevance tokens hit the referenced objects, against SigLIP `sgL` and the opposite sign. The annotations are used only for this diagnostic.

**Fairness note.** It uses the question (R3) and the LLM's embedding table, but no LLM layer. CoVeR is question-free, so the comparison must say so explicitly.

**Risk.** 3D questions are spatial and situated, and word-level matching ignores relations. `sgL` reached only parity.

### Move 3 (independent engineering): Morton-region e-means for speed

From ReMiC and GeoGR: split tokens into about 200 Morton-order regions, run e-means per region in parallel with one shared budget, and do one global reassignment. Our selection costs 233 ms at 14% against CoVeR's 45 ms; this should close most of that gap. Pre-check: the k-means distortion and selected-set proxies must match the global run within a tolerance. This removes a weakness but does not change accuracy.

### Move 4 (if Moves 0–2 close the door): write up parity honestly

The defensible claim: *a training-free, question-free, LLM-free weighted e-means with proofs matches CoVeR, and 2026 question-free SOTA does no better on SQA3D.* Support it with the ceiling measurement from Move 0, and add Move 3's speed.

### Not recommended (and why)

| Idea | Reason |
|---|---|
| Feature merging (3DZip, GeoGR residual, AVIOT barycentres) | measured harm on frozen LLaVA-OV; works only with training |
| HAP, GroupRoute, any in-LLM question attention | breaks R2 |
| GeoGR / AVIOT training recipes | break R1 |
| More question-free weights (spectral leverage, boundaryness, view support, saliency variants) | we ran eight such perspectives; all within noise, and capped by the full-model ceiling |
| ReMiC-style minimax / k-center objectives | our `rp=4` and `tilt` lost on SQA3D; ReMiC's own SQA3D margins are noise |
| Hi-Lo PA-Fusion | runs LLM layers on $3K$ tokens (budget not comparable); hand-tuned attention edit; no e-means role |

---

## 5. Where to look in the code

| Mechanism | File:function |
|---|---|
| DPP greedy MAP + cosine merge | `third_party/3DZip/llava/model/multimodal_encoder/video_encoder.py`, `RGBDVideoTower.forward` (`3dzip` branch) |
| Saliency + Morton + residual merge | `third_party/GeoGR/algorithm/Video-3D-LLM/llava/model/multimodal_compressor/voxel_vtc_post/compressor.py`, `VoxelVTCVisionZipCompressor.compress`, `_select_contextual_indices` |
| GeoGR SigLIP saliency | `third_party/GeoGR/algorithm/LLaVA-NeXT/llava/model/llava_arch.py` (`encode_images`, `get_2dPool_scores`) |
| Protected anchor + weighted novelty | `third_party/AnchorPrune/anchorprune/selection.py`, `adaptive_relevance_anchor`, `importance_weighted_expansion` |
| Word-embedding relevance | `third_party/AnchorPrune/anchorprune/qwen.py` (`q_tok = get_input_embeddings()(q_ids)`, `sim.max`) |
| Unbalanced Sinkhorn + barycentres + budgets | `third_party/AVIOT/aviot/modeling/temporal.py`, `unbalanced_sinkhorn`, `ot_consolidate_segment`, `allocate_segment_budgets` |
| Hi→Lo greedy + PA-Fusion | `third_party/Hi-Lo_Prune/hilo_prune/selection.py`; `models/qwen3_vl/modeling_hilo_qwen3_vl.py`, `_apply_prune_fusion` |
| PAQ head weighting | `third_party/HAP/llava/llava/model/language_model/modeling_llama_hap.py`, `HAP_group` / `HAP_head` |
| Spectral saliency | `third_party/ST-Pruner/stpruner/pruner.py`, `spectral_score` |
| Proportional attention / VTU | `third_party/dymu/src/open_clip/tome.py`, `ToMEAttention.forward`; `third_party/dymu/LLaVA/llava/model/language_model/llava_llama_w_exact_vtu_attn.py`, `vtu_atten_kernal` |
| Our existing log-mass hook | `LLaVA-NeXT/llava/model/language_model/llava_qwen.py`, `_make_key_bias_hook` |
