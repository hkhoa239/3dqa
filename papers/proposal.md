# Visibility–Depth Allocation (VDA): a proposal for beating CORA on ScanQA and SQA3D

**Status:** candidate proposal, written 2026-12-13. Nothing in this document is a result of the method. Every claim about VDA is a hypothesis, to be tested by the gated plan in §8.

**Backbone:** LLaVA-OneVision-7B, with 12 views and 8,748 visual tokens.

**Budgets:**

| Dataset | Budgets | K (tokens) |
|---|---|---|
| ScanQA | 4.5% / 9% | 394 / 787 |
| SQA3D | 4% / 8% | 350 / 700 |

**Rules carried over from our project:**
- The main table uses one method and one configuration for every dataset and budget.
- Other methods' numbers come only from their published tables.
- No seed selection.
- Math is proved before anything is run.
- The question-free variant must not run the LLM before selection. The in-LLM variant belongs to the user-approved two-level track (approved 2026-12-03).

---

## 0. Summary

**The problem.** Every 3D token pruner we know of makes one decision per token: whether it enters the LLM, and for the in-LLM methods (CORA, FastV, PDrop), at which layer it leaves. Under that model, coverage and relevance compete for the same tokens. Our experiments show the two datasets want different things:
- **SQA3D wants coverage.** On SQA3D 8%, 3D coverage beats our pool + CORA's cut by 41 net questions (p = 0.03).
- **ScanQA wants relevance.** On ScanQA, the same coverage method loses by 26 and 32 net questions (p = 0.03 and p < 0.01).
- **No single token set has served both.**

**Proposal: add a second axis, depth.**
- **Three per-token states.** A token can be dropped, *visible but frozen*, or *active*:
  - *Frozen* means the token keeps the hidden state it had at layer e. At every later layer it still supplies keys and values, so the question can still read it, but it gets no FFN, no Q and no O projection.
  - *Active* means the token gets the full computation.
- **Cost.** In Qwen2-7B a frozen token costs **1.6%** of an active one per layer (§6.3).
- **What this buys.** At the FLOPs CORA itself uses, the visible pool can be **1.6–2.6× CORA's**, while a relevance-chosen subset still gets full depth.

**Slogan:** *coverage needs visibility, relevance needs depth.*

**Why this could work** (three supports, none of them proof):
1. **Information-flow studies.** Question tokens take in whole-image context in the lower layers, then question-specific objects in the middle layers. Deep layers barely use visual tokens. Sources: Cross-modal Information Flow (CVPR 2025), VisiPruner, VTW, DyVTE.
2. **ShortV (ICCV 2025).** It freezes all visual tokens in about 60% of the layers with almost no loss.
3. **Our own dev data.** On the dev splits at the small budgets, a *random* half cut at layer 16 already lowers KL to the full model compared with our single-stage method. So keeping more tokens visible through layers 0–15 helps even without a relevance signal (§3, E3).

**Theory (§5).**
- **Proposition 1:** exact single-query identities for the attention-output error of dropping versus freezing a token. Both errors scale with the token's attention weight α_j. Freezing beats dropping whenever the logit drift satisfies |δ_j| < ln(2/(1+ρ_j)), where ρ_j is the relative staleness of the token's value.
- **Proposition 2:** under the first-order surrogate built from Proposition 1, the optimal allocation makes tokens visible first and spends full depth on the highest-attention tokens.
- **The premise is measurable.** Proposition 2 needs freezing to be cheaper in error than dropping. G1 tests that directly, with a kill rule.

**Main risk.** Two papers argue that deep FFN updates of visual tokens matter: V-Skip, and SPIDER, which reports that skipping the FFN hurts far more than skipping attention. If they are right for LLaVA-OV, freezing is too lossy and VDA collapses to plain pruning. G1 measures this before any test run.

---

## 1. Where we stand (full test splits)

| EM | ScanQA 4.5% | ScanQA 9% | SQA3D 4% | SQA3D 8% |
|---|---|---|---|---|
| CoVeR (published) | 22.91 | 27.10 | 45.27 | 48.60 |
| **CORA (published)** | **25.58** | **27.81** | 47.57 | **50.75** |
| Our single-stage method, question-free (3 seeds) | 24.73 ± 0.71 | 26.99 ± 0.20 | 47.60 ± 0.20 | 49.94 ± 0.21 |
| Our pool + CORA's cut (3 seeds) | 25.52 ± 0.22 | 27.71 ± 0.12 | **48.45** ± 0.09 | 49.58 ± 0.34 |
| mmc, seed 0 (abandoned) | loses (partial run) | loses (partial run) | 48.62 | 50.36 |
| Full 8,748-token model | 29.17 (1,169-question subset) | | 51.61 | 51.61 |

Our best methods tie CORA on ScanQA (−0.06 and −0.10), beat it at SQA3D 4% (+0.88), and lose at SQA3D 8% (−0.81 to −1.17). Being clearly stronger needs about +0.5 on ScanQA and about +1 on SQA3D 8%, from a single method.

---

## 2. Review of existing approaches

All PDFs are in this directory (`papers/`). File names begin with the arXiv ID.

### 2.1 Token axis: which tokens enter the LLM (one decision per token)

| Method | File | Main idea | What it shows for us |
|---|---|---|---|
| CoVeR | `2609.08345_CoVeR.pdf` | Spatial coverage, voxels | The question-free baseline of our main table |
| CoverPrune | `2608.13226v1.pdf` | Coverage as optimal transport with a feature–space–time cost | Coverage objectives plateau within noise of CoVeR (our earlier survey) |
| ReMiC | `2611.28124v1.pdf` | Minimax hierarchical clustering | Minimax coverage. Our own minimax method (mmc) shows coverage alone fails on ScanQA |
| SMVP (Dec 2026) | `2612.06846_SMVP.pdf` | Cross-view anchors, deduplication, coverage. 16 views, InternVL3-8B and Qwen2.5-VL-7B | Not comparable to our table (different backbones). Like everyone else, it decides only in or out |
| CDPruner | `2506.10967_CDPruner.pdf` | DPP conditioned on instruction relevance | Relevance times diversity in one objective. In our setting relevance must come from the LLM (SigLIP relevance fails on SQA3D), and a separate probe costs about 35% of the tokens (mmc) |
| TOPS | `2606.27161_TOPS.pdf` | Mutual-information chain rule I(S;V,Q) = I(S;Q) + I(S;V\|Q) | The framing we used for mmc |
| Query-aware vs query-agnostic study | `2611.25537_QueryAwareVsAgnosticVideoPruning.pdf` | 21 pruning principles on one backbone (video) | "Preserve visual coverage by default." Query-aware selection helps evidence-specific tasks at tight budgets. This is our ScanQA / SQA3D split, in video |

Earlier surveys in `docs/sota_code_survey.md` and `docs/attention_proxy_survey.md` cover 3DZip, GeoGR, AnchorPrune, AVIOT, Hi-Lo Prune, HAP, ST-Pruner, DyMU, SegPruner, SeGPruner, Geo3DPruner, HiSC and MAP. All of them decide only whether a token is in or out.

### 2.2 In-LLM cuts (two depths: dropped at layer ℓ or kept to the end)

| Method | File | Main idea | What it shows for us |
|---|---|---|---|
| CORA | `CORA.pdf` | Geometry-aware pool (FPS + facility location) for layers 0–15. Question-attention cut to M/2 at layer 16. Compute-matched: M = 28K/22 | The target. **Dropped tokens are invisible after layer 16, and kept tokens still pay full compute in layers 16–27**, where visual tokens are barely used (VTW) |
| VisiPruner | `2510.17205_VisiPruner.pdf` | Stage-aware pruning | Three stages: shallow layers treat visual tokens as passive sinks; fusion happens abruptly in middle layers through a few critical tokens; deep layers discard visual tokens |
| FastV, PDrop, SparseVLM | (surveyed earlier) | Attention-ranked cuts | Attention becomes reliable from about layer 8 on (LearnPruner, VisPruner) |

### 2.3 Depth axis: how much compute a visible token gets

| Method | File | Training-free | Granularity | What it does | Relation to VDA |
|---|---|---|---|---|---|
| **ShortV** (ICCV 2025) | `2504.00502_ShortV.pdf` | yes | per layer, all visual tokens | In about 60% of layers (chosen by a KL "layer contribution" score), visual tokens skip W_Q, W_O and the FFN. They keep K and V, so text can still attend to them | Same freeze mechanism. ShortV applies it to every token, does not reinvest the savings, and calls itself orthogonal to pruning |
| **SPIDER** (Sep 2026) | `2609.34977_SPIDER.pdf` | yes | **per token**, one sub-layer | After pruning, each kept token accumulates a score and then skips either attention or the FFN for the remaining layers. **Reports that skipping the FFN hurts far more than skipping attention** | Per-token skipping already exists. SPIDER uses it as a pure saving, after pruning. Its FFN finding is the strongest evidence against freezing (rival R1) |
| **V-Skip** (Jun 2026) | `2606.08511_VSkip_LookLessReasonMore.pdf` | yes (few-shot calibration) | blocks | Skips visual-to-visual self-attention in deep layers. Claims deep FFNs are "essential for projecting visual features into the evolving textual space" | Also evidence for R1 |
| RedundancyLens | `2501.19036_RedundancyLens.pdf` | yes | per layer | Probe-activated dynamic FFN and local "hollow" attention for visual tokens | Large, structured redundancy in visual-token compute |
| VTW (AAAI 2025) | `2405.05803_VTW.pdf` | yes | all tokens at one layer | Withdraws every visual token at a layer K chosen by a KL test (K = 16 of 32 in its LLaVA-1.5 setting) | Motivates withdrawal at layer d in VDA |
| DyVTE | `2411.19628_DyVTE.pdf` | no (cheap hypernetworks) | all tokens, dynamic layer | Visual tokens stop contributing once the text tokens have enough image information | Same message as VTW |
| p-MoD | `2412.04449_p-MoD.pdf` | no | per token, per layer | Mixture-of-depths routing for vision tokens | The trained counterpart of per-token depth |
| CALM | `2207.07061_CALM.pdf` | — | per token (language models) | Early-exited tokens propagate their last hidden state to compute keys and values in higher layers | The frozen-visible state in VDA is CALM's state propagation applied to visual tokens |

### 2.4 Mechanistic studies

- **Cross-modal Information Flow** (`2411.18620_CrossModalInformationFlow.pdf`, CVPR 2025). The authors block question-to-image attention ("knockout") layer by layer. The prediction probability drops sharply in layers about 0–4 (*general, whole-image* features move into the question) and again around layer 10 (*question-relevant objects* move in). Higher layers move the result to the last position. These numbers come from LLaVA-family models; the boundaries for LLaVA-OV have to be measured (G1).
- VisiPruner, VTW and DyVTE reach the same overall picture independently.

### 2.5 Positions

- `2602.03060_IVC-Prune.pdf` and `2609.23715_LayerAwarePositionEmbeddings.pdf` show a trade-off after pruning. Renumbering kept tokens contiguously keeps attention to visual tokens but breaks within-view 2D layout. Keeping the original positions keeps the layout, but large index gaps lower attention to visual tokens.
- Our two-level pipeline keeps the original positions, so a wider pool changes the gap pattern. This is a confound to control (R6).

### 2.6 The gap

Within the search boundary in §11, we did not find a method that:
1. allocates each visual token to one of three states (dropped, frozen-visible, active) under an explicit FLOPs budget;
2. **reinvests** the compute saved by freezing into a **wider visible pool**;
3. does this for multi-view 3D QA, with a coverage selector (DIEM) choosing the visible set and LLM attention choosing the deep set.

ShortV and SPIDER freeze or skip only to save compute, and treat pruning as a separate, orthogonal step. CORA and the 3D pruners only drop. Not finding such a method in this search does not show that none exists.

---

## 3. What our own experiments already say

| # | Observation | Source |
|---|---|---|
| E1 | **SQA3D is capped by fidelity to the full model.** The unpruned model scores 51.61. CORA at 8% is 0.86 below it; our best question-free method (single-stage, 49.94) is 1.67 below. | `results/emq/full/sqa_full.jsonl`, `docs/diem_results.md` |
| E2 | **ScanQA rewards removing tokens.** The full model scores 29.17 against CoVeR 14%'s 29.77 on 1,169 questions. | `docs/sota_code_survey.md` |
| E3 | **A wider pool in layers 0–15 lowers KL even without relevance** (300 dev questions per cell, KL of the first answer token against the full model). See the table below. | `results/two_level/phase1_summary.json` |
| E4 | **Coverage helps SQA3D and hurts ScanQA; a probe costs too much.** mmc (3D minimax coverage with a probe) gains +41 net at SQA3D 8% (p = 0.03) but loses −26 and −32 net on ScanQA. Its probe takes about 35% of the final tokens (K₂ ≈ 0.65K). | `docs/mmc_math.md` |
| E5 | **Relevance over the whole scene helps ScanQA only.** It reaches 28.09 against 27.21 for pool + CORA's cut at ScanQA 9% (3,506 questions), and gives no gain on SQA3D. It needs a full prefill. | `docs/mmc_math.md`, EMQ runs |
| E6 | **Changing the keys, values or features of kept tokens has hurt us before.** The log-mass bias raised KL from 0.319 to 0.435 (CoVeR at ScanQA dev 9%). Merged features and multigrid's coarse tokens also raised KL and produced chatty answers. | `results/iwaq/phase0_summary.json`, `docs/sota_code_survey.md` §3 |
| E7 | **Answer format drives a large share of EM differences.** Example: mmc versus single-stage at SQA3D 4% is +30 net, of which +33 is format and −3 is content. | `results/mmc/test_report.json` |
| E8 | **SigLIP text relevance finds the situation's landmarks, not the answer region.** It helps object questions and not situated ones. | `docs/new_method_proposals.md` |

E3 in detail (KL, lower is closer to the full model):

| Cell | Single-stage | Random half cut at 16 | Question top-half cut at 16 | Random half cut at 8 |
|---|---|---|---|---|
| SQA3D val, 4% | 0.237 | 0.189 | **0.151** | 0.371 |
| ScanQA dev, 4.5% | 0.399 | 0.320 | **0.292** | 0.352 |

At the larger budgets (SQA3D 8%, ScanQA 9%) the random cut at 16 still lowers KL, though by less: 0.119 vs 0.136, and 0.244 vs 0.217 on ScanQA, where it is slightly worse. The question-relevance cut lowers it further, and a random cut at layer 8 raises it on SQA3D. So the cut-at-16 gain has a relevance part and a visibility part, and tokens still matter between layers 8 and 16.

**What E1–E8 imply together:**
- SQA3D at small budgets needs more of the scene *visible*, because it is capped by fidelity (E1, E3, E4).
- ScanQA needs relevance-focused processing, and must not be flooded with distractors (E2, E5).
- Relevance from the LLM is only affordable if no extra pass is paid for it (E4).
- Anything that perturbs token states is risky (E6).
- Every comparison must separate format from content (E7).

---

## 4. Research question

At a fixed prefill FLOPs budget equal to CORA's (and to single-stage at K tokens), can LLaVA-OV-7B score higher on ScanQA and SQA3D at 4–4.5% and 8–9% if visibility and computation are allocated separately, compared with methods that allocate tokens only (CORA, our pool + CORA's cut, our single-stage)?

---

## 5. Hypothesis and theory

**H1 (candidate).** At small budgets, much of the accuracy lost to pruning comes from scene tokens being *invisible* during the integration layers, rather than from those tokens not being *updated* there. A token frozen at its layer-e state still supplies useful keys and values for layers e..d.

**Proposed mechanism.**
- In the lower layers, question tokens gather scene-wide context. This is the coverage path that SQA3D needs.
- In the middle layers, they gather question-specific objects. This is the relevance path that ScanQA needs.
- In the deep layers, visual tokens barely matter.

So visibility should be wide early, compute should be focused on relevant tokens in the middle layers, and visual tokens should be withdrawn at the end.

### 5.1 Proposition 1 (exact identities, one query and one head)

**Setting.**
- Logits s_j = ⟨q, k_j⟩/√d_h over the visible set V.
- Attention weights α = softmax(s) and output o = Σ_j α_j v_j.
- For a token j, o_{−j} is the output when j is removed.
- Freezing j changes its key and value to k̃_j and ṽ_j. The logit drift is δ_j = ⟨q, k̃_j − k_j⟩/√d_h, and w_j is the new attention weight of j.

**(a) Drop:**

  o − o_{−j} = α_j (v_j − o_{−j}),  so  ‖Δ_drop‖ = α_j D_j,  where D_j := ‖v_j − o_{−j}‖.

**(b) Freeze:**

  õ − o = w_j (ṽ_j − v_j) + (w_j − α_j)(v_j − o_{−j}).

**(c) Bounds:**
- |w_j − α_j| ≤ α_j(1 − α_j)(e^{|δ_j|} − 1)
- w_j ≤ α_j e^{|δ_j|}

So:

  ‖Δ_freeze‖ ≤ α_j F_j,  where F_j := e^{|δ_j|}‖ṽ_j − v_j‖ + (1 − α_j)(e^{|δ_j|} − 1) D_j.

**(d) When freezing beats dropping.** Let ρ_j := ‖ṽ_j − v_j‖/D_j. Freezing gives a smaller error than dropping whenever

  e^{|δ_j|}(1 + ρ_j) < 2,  that is,  |δ_j| < ln 2 − ln(1 + ρ_j).

**Proof.**

*(a)* Write o = (1 − α_j) o_{−j} + α_j v_j and rearrange.

*(b)* The frozen output is õ = (1 − w_j) o_{−j} + w_j ṽ_j, with w_j = α_j e^{δ_j}/(1 − α_j + α_j e^{δ_j}). Subtract (a)'s expression for o.

*(c)* Compute w_j − α_j = α_j(1 − α_j)(e^{δ} − 1)/(1 − α_j + α_j e^{δ}). The denominator is at least min(1, e^{δ}). In both cases (δ ≥ 0 and δ < 0), |e^δ − 1|/min(1, e^δ) = e^{|δ|} − 1, which gives the first bound. The bound on w_j follows from the same denominator.

*(d)* Using 1 − α_j ≤ 1, we get F_j ≤ D_j[e^{|δ|}(1 + ρ_j) − 1], and this is less than D_j exactly when the stated condition holds. ∎

**Numerical check.** Over 20,000 random trials (float64), both identities hold to 4·10⁻¹⁵ and the bound is never violated.

Multi-token, multi-head and multi-query versions follow by the triangle inequality. Summing the per-token bounds gives an upper-bound surrogate for the total error.

### 5.2 Proposition 2 (allocation under a FLOPs budget; first-order surrogate)

**Setting.** Give each token one of three options per layer:

| Option | Cost per layer | Surrogate error |
|---|---|---|
| drop | 0 | α_j D_j |
| freeze | c | α_j F_j |
| active | 1 | 0 |

The surrogate error comes from Proposition 1. In Qwen2-7B, c ≈ 0.016 (§6.3). The problem is to minimise Σ_j (error of j's option) subject to the total cost being at most B.

**Claim.**
1. **When freezing is worth having.** Freezing is on the lower convex hull of a token's options exactly when F_j ≤ (1 − c) D_j. This is the condition for freezing to belong in an optimal allocation at all.
2. **Greedy solves the relaxation.** The LP relaxation of this multiple-choice knapsack is solved by taking upgrades greedily in decreasing order of efficiency:

   | Upgrade | Efficiency |
   |---|---|
   | drop → freeze | α_j (D_j − F_j)/c |
   | freeze → active | α_j F_j/(1 − c) |

   At most one token ends up fractional.
3. **Visibility comes first when c is small.** For any token, the visibility upgrade beats its own depth upgrade by the factor (D_j − F_j)(1 − c)/(c F_j). With F_j = D_j/2 and c = 0.016, that factor is about 61. So the optimum first makes visible every token whose attention weight is not negligible, then gives full depth to the tokens with the largest α_j F_j.

**Proof sketch.** This is the standard LP result for the multiple-choice knapsack (Sinha & Zoltners 1979). Options not on the lower convex hull of an item's (cost, error) points are dominated. Along the hull, the optimal fractional solution takes increments in decreasing order of slope. The hull condition is the slope comparison (D_j − F_j)/c ≥ F_j/(1 − c), which simplifies to F_j ≤ (1 − c) D_j. ∎ (The full write-up goes into `docs/vda_math.md` before G2.)

**What the propositions do *not* cover.**
- The surrogate is per layer and first order. It ignores how errors propagate through later layers and the interactions between tokens, and α itself depends on which tokens are visible.
- It does not say that EM improves.
- Its premise (F_j small compared with D_j) is an *empirical* question that G1 measures directly: the per-token δ_j and ρ_j for frozen tokens in full-model runs.

**Which α each variant uses.**
- In the in-LLM variant, α_j is the measured question attention at layer e.
- In the question-free variant, α_j is replaced by a prior: DIEM's representativeness mass, or uniform.

---

## 6. Method: VDA

### 6.1 Three depth stages

1. **Before the LLM (question-free).** DIEM (our report's selector) picks a wide visible pool W.
2. **Layers [0, e).** All of W is active. This is where context is gathered.
3. **At layer e.** Choose the active set R ⊂ W with |R| = ρ|W|. Every other token in W is **frozen**: its hidden state stays h^e, and at each layer ℓ ≥ e its keys and values are W_K^ℓ·RMSNorm_ℓ(h^e) and W_V^ℓ·RMSNorm_ℓ(h^e), including biases and RoPE at its original position. The text and R can still attend to it.
4. **Layers [e, d).** R is active and the rest of W is frozen but visible. This is where question-relevant objects move into the question.
5. **Layer d.** Withdraw the frozen tokens. Optionally withdraw R too (the VTW-style variant). Layers [d, 28) then run on the text, plus R if it was kept.

The newline and system tokens are always active.

### 6.2 Two variants, one configuration across all datasets and budgets

- **VDA-Q (in-LLM track; the contender against CORA).** R is chosen by mean question attention at layer e: averaged over heads and question tokens, the same signal as EMQ and FastV. CORA's peak-plus-mean score is an ablation only. VDA-Q reuses none of CORA's stages: no FPS or facility-location pool, and no cut at 16.
- **VDA-0 (question-free; complies with the hard rule).** R is chosen by DIEM's own nested selection inside W. Every decision is made before the LLM runs. This is a candidate upgrade for the question-free report.

### 6.3 Compute model and operating points

`scripts/vda_flops.py` counts exact multiply-accumulates (MACs) for Qwen2-7B: d = 3584, d_ff = 18944, 28 heads, 4 KV heads, head dimension 128, causal attention.

**Per-row costs:**
- An active row costs **233.0 M MACs per layer**.
- A frozen row costs **3.67 M MACs** (K and V projections), plus its share of attention.
- c ≈ 0.016.

**Check:** CORA's matched pool (M = 28K/22) comes out at 0.999–1.001× single-stage FLOPs, which reproduces CORA's own compute matching.

Largest visible pool W at FLOPs ≤ CORA's:

| Configuration (e, d, ρ, after d) | ScanQA 4.5% | ScanQA 9% | SQA3D 4% | SQA3D 8% | KV memory vs CORA |
|---|---|---|---|---|---|
| CORA / pool + CORA's cut | M = 501 | 1,002 | 445 | 891 | 1.00× |
| e = 16, d = 28, ρ = 0.5, keep R (**freeze instead of drop**; isolation control) | 497 | 995 | 442 | 885 | 1.22–1.25× |
| e = 8, d = 28, ρ = 0.25, keep R | 826 | 1,645 | 733 | 1,463 | 1.9–2.0× |
| **e = 8, d = 20, ρ = 0.25, withdraw all** | **980** | **1,946** | **870** | **1,732** | 1.6–1.7× |
| e = 4, d = 20, ρ = 0.25, withdraw all | 1,325 | 2,621 | 1,178 | 2,335 | 2.2–2.3× |

The bold row's visible pool is **1.9–2.0× CORA's**: 19.8% of all tokens at SQA3D 8%, at the same FLOPs.

**Fairness of the accounting.**
- **FLOPs.** We match FLOPs exactly as CORA does, with frozen rows and attention charged honestly.
- **KV memory is higher** than CORA's. We will report it, together with measured prefill wall-clock time.
- **KV-matched variant.** We will also report a secondary row with W capped so that KV token-layers are at most CORA's. This pre-empts the objection that more tokens are visible than the budget allows.

### 6.4 Implementation (reusing our code)

**Code to reuse:**
- The manual decoder loop and per-layer cache in `LLaVA-NeXT/llava/model/two_level.py` (bit-identical to the model's forward in its pre-check).
- `question_attention` from the same file.
- DIEM.
- The fidelity harness in `scripts/check_two_level.py` (KL, top-1 agreement, answer agreement, word count, chatty rate on the 300-question dev cells).
- The paired-report pattern of `scripts/mmc_report.py`, with the format / content split.

**New files:**
- `llava/model/vda.py`. At each layer, active rows run the full block. Frozen rows contribute only K and V. Attention uses SDPA with an explicit causal mask over original positions, because frozen and active tokens are interleaved.
- `scripts/check_vda_unit.py`, `scripts/calib_vda.py`, `scripts/eval_vda.py`, `scripts/vda_report.py`, `docs/vda_math.md`.

---

## 7. Rival explanations and discriminating predictions

| Candidate | What it predicts in G1 / G2 | Result that would count against it |
|---|---|---|
| **H1** (visibility matters, depth matters only for a few tokens) | Freezing all visual tokens from e = 8 raises KL by ≤ 0.05. At least 80% of the attention mass on frozen tokens satisfies \|δ\| < ln(2/(1+ρ)). At matched FLOPs, VDA's KL is below pool + CORA's cut in at least 3 of 4 cells. SQA3D gains concentrate in spatial and direction questions. ScanQA is no worse than pool + CORA's cut. | Freezing raises KL by more than the cut gains in E3; or VDA's KL is ≥ pool + CORA's cut's |
| **R1: frozen tokens are stale** (V-Skip, SPIDER, E6) | KL rises sharply (> 0.1) when freezing from e ≤ 12. The freeze condition holds for < 50% of the attention mass. VDA ≤ dropping. | The H1 outcomes above |
| **R2: mixing depths is inconsistent** (active and frozen tokens of one scene at different depths) | Partial freezing is worse than both all-frozen-from-e and dropping, with the same visible set | Partial ≈ all-frozen |
| **R3: visible distractors hurt ScanQA** (E2) | In a W sweep at fixed R, ScanQA gets worse as W grows while SQA3D gets better | Both datasets flat or improving |
| **R4: the gain is relevance, not visibility** | The isolation control (freeze instead of drop at CORA's point) and VDA-0 do not lower KL compared with dropping and single-stage. E3's random-cut advantage shrinks with more questions. | The isolation control lowers KL |
| **R5: format artifact** (E7) | The EM gains are in the format part of the split; the chatty rate explains them | The content part carries the gain |
| **R6: position gaps** (2.5) | Wider W changes the index gaps. The effect flips when positions are renumbered. | The effect holds under both position rules |

**Controls (fixed in advance):**
- **Positive control.** With e = d = 28, VDA must reproduce the pool baseline bit-for-bit (U1).
- **Negative control.** Permute the *values* among frozen tokens and keep their keys. H1 predicts KL rises back toward dropping. If the benefit survives, it does not come from the frozen tokens' content (it would be an attention-sink or normalisation effect).
- **Isolation control.** Freeze instead of drop at CORA's operating point (first row of §6.3). This separates deep-layer visibility from early-layer width.

---

## 8. Experiment plan with gates

Everything below is fixed before it is run. Any deviation is logged with a date and a reason. The dev sets are `data/SQA/SQA_val_dev.json` (2,080 questions, 65 scenes) and `data/ScanQA/ScanQA_dev.json` (1,004 questions, 40 *train* scenes). Test labels are never used for calibration.

**G0: correctness (about half a day of coding, under 1 GPU-hour)**
- U1: with nothing frozen and e = d = 28, output is bit-identical to the two-level baseline (sel_hash and logits).
- U2: with e = 28, output equals single-stage on W.
- U3: frozen-row K and V match a hook-based ShortV-style reference on the full model (max abs difference ≤ 1e-3 in bf16).
- U4: no active query ever attends to a later position.
- U5: the FLOPs counter matches `vda_flops.py`, and at CORA's point it equals single-stage within 0.5%.

**G1: mechanism and calibration on dev (about 3–4 GPU-hours, label-free KL plus dev EM, the same 300-question cells as phase 1)**
- **G1a (withdrawal).** Withdraw all visual tokens of the full 8,748-token model at d ∈ {16, 20, 24, 28}.
  - *Rule:* d\* is the smallest d whose KL increase is ≤ 0.02 on both dev sets.
- **G1b (freezing).** Freeze all visual tokens from e ∈ {4, 8, 12}, keeping them visible until d\*.
  - *Rule:* e\* is the smallest e whose KL increase is ≤ 0.05 on both dev sets.
  - These thresholds are below the 0.04–0.08 KL gains the cut produced in E3.
- **G1c (premise of Proposition 2).** Per frozen token and layer, log δ_j and ρ_j. Report the attention-weighted share that satisfies the freeze condition.
- **G1d (matched FLOPs, 4 budget cells).** Compare VDA-Q, VDA-0, the isolation control, the negative control and pool + CORA's cut (the same as the "question top-half cut at 16" column in E3). Choose ρ ∈ {0.25, 0.5} by mean KL.
- **Go rule:** VDA-Q's KL < pool + CORA's cut's in at least 3 of 4 cells, the chatty rate is no more than 1 point above the baseline, and G1c's share is ≥ 0.8. **Otherwise stop** and write up the negative result. Proposition 1 still says why.

**G2: full test splits, seed 0 (about 11 GPU-hours, one stream at a time on the shared GPU)**
- Run VDA-Q and VDA-0 at all 4 budgets, with the single configuration fixed in G1.
- **Report:**
  - EM against CORA and CoVeR published numbers.
  - Paired comparisons (net, McNemar p, format / content split) against pool + CORA's cut and single-stage. Their 3-seed runs already exist and are not re-run.
  - ScanQA CIDEr and ROUGE-L.
  - Counted FLOPs, KV memory and wall-clock time.
  - SQA3D results by question type.
- **Go rule for G3:** VDA-Q ≥ CORA published at 3 or more of the 4 budgets, *and* paired net ≥ 0 against pool + CORA's cut at 3 or more of the 4.

**G3: seeds 1–2 (about 22 GPU-hours)**
- The DIEM seed is the only randomness.
- Report all 3 seeds and their mean ± standard deviation. No seed selection.

**What counts as what:**
- **Confirmatory:** G2 and G3 with the configuration frozen in G1.
- **Exploratory:** everything in G1, and any later per-question-type analysis.

---

## 9. Risks and limitations

1. **R1 is the main risk.** The literature is split: ShortV finds freezing safe in about 60% of layers, while V-Skip and SPIDER find deep FFNs essential. E6 says perturbations of token states have hurt us before. G1b and G1c decide this cheaply.
2. **Calibration transfer.** d\* and e\* are measured on LLaVA-OV with our 12-view inputs, on dev scenes. They may not transfer to other backbones. The method claims only what is measured.
3. **Memory.** KV memory is 1.6–2.3× CORA's at matched FLOPs. We report it, together with the KV-matched secondary row.
4. **Novelty.** Per-token skipping (SPIDER) and freezing (ShortV) both exist. What VDA would add is the three-state allocation that reinvests the saved compute into visibility, the allocation propositions, and the 3D-QA evidence. This must be re-checked against new arXiv listings before any write-up.
5. **ScanQA.** VDA-Q's relevance comes from layer e = 8, which is less reliable than layer 16 (E3: the question cut at 8 is weaker than at 16 on SQA3D). If G1 picks e\* = 4, relevance at layer 4 is unreliable. The fallback is to choose R at a later layer from the frozen keys at that layer: no extra pass is needed, because the frozen tokens are visible anyway.

---

## 10. Alternatives considered and not chosen as the main line

| Alternative | Why not now |
|---|---|
| CDPruner-style DPP of relevance × diversity with a probe | The probe costs about 35% of the tokens (E4). Inside VDA, relevance over W comes free at layer e, so a DPP choice of R is a possible later variant. |
| Keeping or adapting original RoPE positions (IVC-Prune, layer-aware PE) | A cheap ablation with low novelty. Kept as the controlled factor R6. |
| Retuning CORA's ℓ and r | Hyperparameter tuning of CORA. Rejected as weak by the user. |
| Log-mass bias, merging, coarse tokens | Failed our own fidelity checks (E6). |
| Learned predictors (MAP, LearnPruner, p-MoD) | Need training. Our earlier distilled predictor failed with about 25k questions. |
| 3D-only coverage (mmc) | Fails on ScanQA (E4). |

---

## 11. Search boundary

- **Date:** 2026-12-13.
- **Tools:** a general web search engine, plus the arXiv API (titles and dates checked for every downloaded ID). BGPT was not connected in this session, and its index is mainly biomedical.
- **Queries:**
  - ShortV and frozen visual tokens;
  - skipping visual-token compute while keeping keys and values;
  - cross-modal information flow;
  - 2026 3D-VLM multi-view token pruning on ScanQA and SQA3D;
  - per-token depth allocation and early exit;
  - V-Skip and block-wise attention skipping;
  - SMVP;
  - training-free mixture of depths;
  - visual token withdrawal;
  - three-way keep / freeze / drop allocation.
- **Also built on:** our earlier surveys, `docs/sota_code_survey.md` and `docs/attention_proxy_survey.md` (late November 2026).
- **How closely each paper was read:**
  - Read for mechanism details: ShortV (method, FLOPs formula), SPIDER (ASL-Skip), RedundancyLens (dynamic FFN), the information-flow paper (layer ranges), VTW, DyVTE (trained hypernetworks) and SMVP (backbones and setup).
  - Read at abstract level only: V-Skip, VisiPruner, the query-aware study, layer-aware PE and IVC-Prune.
- **Not verified:** the reported numbers of other papers, except where quoted.
- **Limits:** a single search engine, English only, no forward-citation search. "Not found" means not found within this boundary.

---

## 12. Reading list (this directory)

| Group | Files |
|---|---|
| 3D baselines and competitors | `CORA.pdf`, `2609.08345_CoVeR.pdf`, `2608.13226v1.pdf` (CoverPrune), `2611.28124v1.pdf` (ReMiC), `2612.06846_SMVP.pdf` |
| Depth axis | `2504.00502_ShortV.pdf`, `2609.34977_SPIDER.pdf`, `2606.08511_VSkip_LookLessReasonMore.pdf`, `2501.19036_RedundancyLens.pdf`, `2405.05803_VTW.pdf`, `2411.19628_DyVTE.pdf`, `2412.04449_p-MoD.pdf`, `2207.07061_CALM.pdf` |
| Mechanism | `2411.18620_CrossModalInformationFlow.pdf`, `2510.17205_VisiPruner.pdf` |
| Selection objectives | `2506.10967_CDPruner.pdf`, `2606.27161_TOPS.pdf`, `2611.25537_QueryAwareVsAgnosticVideoPruning.pdf` |
| Positions | `2602.03060_IVC-Prune.pdf`, `2609.23715_LayerAwarePositionEmbeddings.pdf` |
| Unrelated to pruning (novel-view synthesis) | `2611.31156v1.pdf` |

## References (methodology)

- Sinha, P., & Zoltners, A. A. (1979). The multiple-choice knapsack problem. *Operations Research*, 27(3), 503–515.
- Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026). Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents. arXiv:2609.00065. https://doi.org/10.48550/arXiv.2609.00065. Its hypothesis-generation procedure was used to structure §3, §5, §7 and §8.

---

## Outcome (2026-12-13): refuted at gate G1, stopped by the user

**Status.** The implementation passed every G0 unit test (`results/vda/unit.json`). Stage A of G1 then ran on 200 SQA3D dev questions from 10 scenes (`results/vda/calib.json`). The ScanQA dev part and stage B never ran.

**Results** (KL to the full model, with answer agreement):

| Change to the full 8,748-token model | KL | Answer agreement |
|---|---|---|
| Withdraw all visual tokens at layer 24 | 0.090 | 90% |
| Withdraw at 20 | 0.266 | 80% |
| Withdraw at 16 | 0.346 | 70% |
| Withdraw at 12 | 0.610 | 50% |
| Freeze all from 12, visible to the end | 0.330 | 70% |
| Freeze from 8 | 0.411 | 63% |
| Freeze from 4 | 0.516 | 58% |

**Premise of Proposition 2.** Freezing beats dropping (Prop. 1d) for only 0.4–8% of the attention mass. The median logit drift |δ| is 0.9–1.7, and the median staleness ρ is 0.7–1.1.

**Verdict.** Rule A fails on SQA3D by a wide margin. No d ≤ 24 meets 0.02, and no e meets 0.05. Rival R1 holds: frozen tokens go stale and cost more than the pruning loss itself. Rival R3 does too: LLaVA-OV uses visual tokens until about layer 24 in 3D QA.

**What survives.**
- Freezing still beats dropping at the same layer (0.33 vs 0.61 at layer 12), so stale tokens keep some information. But they are not a cheap substitute for active tokens.
- Lesson for the next idea: every token the answer relies on must be fully computed from layer 0, and visual tokens must stay until at least layer 24.
