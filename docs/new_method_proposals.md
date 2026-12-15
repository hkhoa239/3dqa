# New method proposals after e-means (2026-11-29)

E-means work is frozen in `archive/emeans_snapshot_2026-11-29.tar.gz` (code, docs, launch scripts). The files stay in
place so every reported result reproduces. A new method gets its own module and lab script.

## What our evidence says any new method must respect

- **E1, ceiling.** The unpruned 8,748-token model is *not* better than CoVeR at ≥23% (ScanQA; SQA3D full = 51.61 vs
  CoVeR 26% = 51.26 ours / 51.7 published). Fidelity-only methods (a "better summary" of the scene) are capped at the
  full model. The headroom is at **small budgets** (full − CoVeR ≈ +2.8 EM at 8–9%) or from **denoising**: dropping
  distractors can exceed the full model, but needs to know what is relevant.
- **E2.** Question-free selections keep only ~K/N of the LLM's question-specific attention, and differences between
  them are at seed-noise level.
- **E3.** Answers are sensitive to the token set (seeds share 33–47% of tokens and flip 3–6% of answers), and the token
  set changes answer style (chatty replies).
- **E4.** SigLIP text relevance helps object questions (ScanQA) but not situated ones (SQA3D): it finds the situation's
  landmarks, not the answer region.
- **E5.** Spatial and egocentric questions favour uniform 3D coverage (CoVeR keeps more of their attention).

## Proposal A: Situation-Grounded Selection (SGS), REJECTED (2026-11-29)

Rejected by the user: the relation lexicon (facing / behind / by) and situation parsing are not a general mechanism; they fit SQA3D's question style. Kept below for the record.

### (record)

**Idea.** On a situated question the LLM must first place itself ("I am standing by the door with the tables behind
me"), then reason in egocentric directions ("at my 7 o'clock"). Infer a *distribution over the agent's pose* from the
situation text and the scene's 3D tokens, training-free, and select tokens that cover the scene *as seen from that
pose*: every egocentric direction gets represented, near things more densely. Tokens irrelevant to the agent's
surroundings are the distractors to drop (denoising, E1).

**Math.**
- *Language-grounded pose posterior.* Let ℓ = 1..L be the landmark phrases parsed from the situation (noun phrases;
  the facing / behind / left relations come from a fixed lexicon). Per landmark, a soft 3D location density from
  SigLIP patch relevance: q_ℓ(y) = Σ_i softmax_i(τ·z_iℓ)·N(y; p_i, σ²I), with p_i the token's 3D point.
- Agent position x and heading θ: p(x, θ | text) ∝ Π_ℓ ∫ q_ℓ(y)·φ_rel(ℓ)(y − x; θ) dy, where φ_rel is a von Mises ×
  radial kernel for the stated relation ("facing ℓ" → bearing 0, "ℓ behind me" → bearing π, "by ℓ" → small radius).
- This is a product-of-mixtures posterior. Evaluate it on a 2D grid × 16 headings (closed form per landmark; a few ms).
- *Egocentric coverage objective.* For a pose (x, θ), map each token to egocentric polar coordinates
  (bearing β_i, range r_i). Select S to maximize the expected facility-location coverage
  F(S) = E_{(x,θ)~p} Σ_i ω(r_i) max_{s∈S} κ_ego(i, s),
  with κ_ego an RBF in (bearing, log-range) plus the decoder appearance metric, and ω(r) a range prior (near > far).
- F is monotone submodular (a nonnegative mixture of facility-location functions), so greedy gives the (1 − 1/e)
  guarantee. Lazy greedy is fast.
- *Single method, no dataset switch.* With no situation sentence (ScanQA) or an uninformative posterior, p is flat and
  F reduces to plain 3D/appearance coverage (CoVeR-like). The input decides, not the dataset name.

**Novelty and context.** Trained situated models re-encode or re-pose the scene (SIG3D, Loc3R-VLM, EgoAlign). We found
no *training-free token selection grounded in an inferred agent pose*. A training-free view-to-token transport method
for SQA3D/ScanQA exists ([2606.03100](https://arxiv.org/pdf/2606.03100)) and is the nearest compression competitor to
check.

**Cheap falsification first (no accuracy run).** SQA3D test annotations contain the true agent position and heading.
Using them *only to measure* (never in the method), report the localization accuracy of our training-free posterior
(Acc@0.5 m / 1 m, heading error). Loc3R-VLM (trained) reports 42.6 / 75.9 and the best earlier baseline 17.4 / 36.9.
If ours is near chance, stop; if it is well above, build SGS.

**Risks.** SigLIP grounding is weak (Spearman ≈ 0.2). Relation parsing is brittle. The LLM may not exploit the extra
egocentric context.

## Proposal B: Attention-Kernel Quadrature (AKQ), selection plus weights as log-mass attention bias

**Idea.** Pruning changes every softmax attention over visual tokens. Choose the kept tokens *and* a weight per kept
token so that the pruned attention approximates the full attention for **every** query. Inject the weights as a
log-bias on the attention logits (proportional attention, generalized).

**Math.**
- Full attention output for query q: o(q) = ∫ v dμ_q / ∫ dμ_q with dμ_q(x) = exp(⟨q, W_K x⟩) dμ(x), μ the empirical
  token measure.
- Pruned with weights w on S and bias log w_i: õ(q) = Σ_S w_i e^{⟨q,k_i⟩} v_i / Σ_S w_i e^{⟨q,k_i⟩}.
- The numerator and denominator are integrals of f_q(x) = e^{⟨q, W_K x⟩}·(1 or v(x)), which lie in the RKHS of the
  exponential dot-product kernel κ(x, y) = e^{⟨W_K x, W_K y⟩}.
- By Cauchy–Schwarz, |∫ f dμ − ∫ f dν_w| ≤ ‖f‖_H · MMD_κ(μ, ν_w), with ν_w = Σ_S w_i δ_{x_i}. So with the denominator
  bounded below, ‖o(q) − õ(q)‖ ≤ C(‖q‖)·MMD_κ(μ, ν_w), uniformly over queries.
- Minimize the MMD by kernel herding / Frank–Wolfe (O(1/K) rate for finite-dimensional feature maps) or Bayesian
  quadrature weights. Exact at layer 0, where DIEM already has W_K, W_V; heuristic at deeper layers.
- Deterministic, so no seed lottery (E3).
- The same bias plugs into *any* selector: CoVeR + quadrature weights is a free ablation.

**Novelty and context.**
- IWP ([2604.00757](https://arxiv.org/html/2604.00757v1)) uses the RKHS view of softmax attention for *selection only*,
  in 2D LVLMs.
- Prune-and-Merge ([2610.18039](https://arxiv.org/pdf/2610.18039)) uses a log-size attention term, but *inside a ViT*.
- Leverage-score or CUR selection exists for KV caches (Compactor, CurDKV) and for visual tokens (SVD-Prune), without
  quadrature weights.
- To our survey, *quadrature weights injected as LLM attention bias for pruned visual tokens* has not been published,
  and neither has the uniform attention-output bound in this setting.

**Cheap falsification first.** Offline, on held-out questions, measure fidelity to the unpruned model: KL of the first
answer token's distribution, and the relative attention-output error at layers 8–20. Compare CoVeR, AKQ without bias,
and AKQ with bias at 8–14%. Proceed only if the bias clearly lowers the KL.

**Risks.** E1 caps the gain at the full model (about +2.8 EM at small budgets, about 0 at ≥23%), and E2 warns that
fidelity margins move individual answers little. The bias also changes the LLM computation (fair, training-free, but
CoVeR does not do it).

## Proposal C: cheap add-on, keep original RoPE positions of kept tokens

Our pipeline renumbers the positions of kept tokens (`_keep_orig_pos=False`) for every method, including CoVeR. Keeping
the original positions preserves the LLM's implicit 2D coordinates within each view, which matters for spatial
questions. Published support: IVC-Prune (ICLR 2026, [2602.03060](https://arxiv.org/abs/2602.03060)) and GAP
([2506.21873](https://arxiv.org/pdf/2506.21873)). Low novelty (an ablation, not a method), but cheap. It would have to
be applied identically to CoVeR for a fair table.

## Recommendation

Start with **A's localization check** (about an hour, label-free with respect to answers). It targets the only budgets
we cannot win (SQA3D 17/26%), its novelty is clearest, and it has a crisp go/no-go. In parallel, run **B's fidelity
check** (about an hour). If both pass, the method is SGS with AKQ weights: pose-aware coverage on situated inputs,
plain kernel-quadrature coverage otherwise, deterministic, one method for all datasets.


---

## Proposal B′ (main proposal after A was rejected): Query-Marginalized Attention Quadrature (QMAQ)

A general refinement of B: no parsing, no dataset-specific rule, derived only from the frozen LLM's weights.

**Setup (one attention head at layer 0, where everything is exact).** Keys k_i = W_K RMSNorm(x_i) + b_K, values
v_i = W_V RMSNorm(x_i) + b_V for the visual tokens x_i. Unnormalized attention a_i(q) = exp(⟨q, k_i⟩/√d). Full
attention: Z(q) = Σ_i a_i(q), N(q) = Σ_i a_i(q) v_i, output N/Z. Keep a set S with weights w (bias log w_i on the logits
at every layer): Z̃ = Σ_S w_i a_i, Ñ = Σ_S w_i a_i v_i.

**Query prior from the model itself.** The question is unknown at selection time, so treat the query as random:
q ~ N(m, Σ), with m, Σ the mean and covariance of W_Q RMSNorm(e) + b_Q over the vocabulary embeddings e. DIEM already
computes these second moments.

**Closed-form expected attention kernel.** For Gaussian q,
  G_ij = E_q[a_i(q) a_j(q)] = exp( (k_i + k_j)ᵀ m / √d + (k_i + k_j)ᵀ Σ (k_i + k_j) / (2d) ).
With δ = 1_N − ŵ (full weights minus kept weights, a signed measure):
  E_q[(Z − Z̃)²] + λ E_q‖N − Ñ‖² = δᵀ (G ∘ (1 + λ V Vᵀ)) δ = MMD²_K(μ, ν_w),  K = G ∘ (1 + λ⟨v_i, v_j⟩).
So the expected attention error under the model's own query distribution is *exactly* a squared MMD in a kernel derived
from W_Q, W_K, W_V. Sum over heads: K = Σ_h K^h.

**Optimal weights and selection.**
- For fixed S, the minimizing weights are the Bayesian-quadrature solution w_S = K_SS⁻¹ K_{S,all} 1.
- Greedy selection = sequential Bayesian quadrature / pivoted Cholesky on K (deterministic; O(N·K) with rank-1
  updates). Standard greedy-quadrature convergence results apply.
- Work in log-space: G spans many orders of magnitude.

**Why it is interesting.**
- *Attention sinks get a principled answer.* Tokens with large keys along m or Σ carry most of the expected attention
  mass, so the objective keeps them and represents ordinary tokens by weighted neighbours. The literature disagrees
  on whether to keep sinks (SinkPruner removes them, CAPA keeps "structural anchors"); here it falls out of the math.
- *Multi-view de-duplication without depth.* The same surface seen in three views has near-identical keys. The kernel
  sees it as redundant, keeps one copy with weight ≈ 3, and the bias restores its attention mass. CoVeR needs depth for
  that; QMAQ can still add a 3D term but does not need one.
- *Deterministic*, so no seed variance (E3).
- *General:* any VLM with an open decoder; any question; any dataset.

**Honest limits.** E1 caps a fidelity method at the full model: gains are expected at small budgets (8–17%), at most a
tie at ≥23%. The layer-0 exactness becomes a heuristic at deeper layers (the bias is propagated as in proportional
attention). RoPE is ignored in G (or averaged over relative phases). The bias changes the LLM computation (training-free,
but CoVeR doesn't do it).

**Go/no-go before any accuracy run (≈1 h, held-out questions, no answers used).** Fidelity to the *unpruned* model at
8% and 17%: KL of the first answer-token distribution and relative attention-output error at layers 8–20, for CoVeR,
CoVeR + Voronoi-count bias, QMAQ without bias, QMAQ with bias. Proceed only if QMAQ + bias is clearly closer to the full
model than CoVeR.

## Proposal G (alternative, general): optimal sampling on the multi-view token graph

Treat every feature channel as a signal on a graph over all tokens (3D kNN plus decoder metric), and choose the
sampling set that best recovers band-limited graph signals (graph-signal-processing sampling theory; E-/A-optimal
design via spectral proxies, with guarantees). General and mathematical, but again a fidelity objective (E1 cap) and
closer to existing coverage/DPP work.

---

## Careful re-analysis before choosing (2026-11-29)

### New facts (existing runs)
- Unpruned model on SQA3D test (`results/emq/full/sqa_full.jsonl`): **EM 51.61, 1.09 words per answer, 0.0% chatty
  answers.** CoVeR 40% in the same job: 51.38, 1.18 words, 0.3% chatty.
- Selection guided by the LLM's own question attention (EMQ-prefill, the rule-breaking variant), SQA3D at 40–54%:
  **51.5–52.0** (`results/emq/hibud/sqa.jsonl`). That is the best any selection has reached, even with the strongest
  possible relevance signal.

### Why e-means failed: root causes, not the clustering algorithm
1. **Ceiling at SQA3D ≥ 17%.** Published CoVeR (51.2 / 51.7) sits at the full model (51.61) and near the LLM-attention
   oracle (51.5–52.0). No LLM-free selection can beat 51.7 at 26% by a meaningful margin; at 17% the most is a tie
   around 51.3–51.6. This is a property of the backbone, not of e-means.
2. **Question-free selections keep only ~K/N of the question's evidence.** Between methods the differences are noise.
3. **Selection noise ≥ effect size.** Seeds share 33–47% of tokens and flip 3–6% of answers.
4. **Answer mode follows representativeness.** Faithful token sets (full model, dynamic voxel) give terse answers. Skewed
   ones (CoVeR at small budgets, the SigLIP focus set) trigger chatty answers on SQA3D (EM 0). That explains dynamic
   voxel's +1.1 at SQA3D 8% and the focus set's −1.2.
5. **Objective mismatch.** Better appearance / coverage objectives did not move accuracy.
6. **The focus set's flaw is a measure distortion.** It hard-reserves 25% of the budget for relevant tokens, so the LLM
   sees those regions over-weighted. That helps object questions (ScanQA, where fewer tokens even beat the full model)
   and hurts situated ones (SQA3D, where fidelity to the full model is what matters).

### Predicted outcomes of candidate mechanisms
| mechanism | addresses | predicted result |
|---|---|---|
| flow matching / diffusion (trained subset generator) | 2 (learned relevance) | fails like the distilled predictor (25k questions too few to learn text–visual meaning); heavy training |
| optimal transport as a selector (W2 quantization) | 5 | = e-means (already tried; balanced OT lost on SQA3D) |
| confidence gate / distributionally robust relevance | 6 | fails: SigLIP confidence does not predict harm (ρ 0.02–0.07) |
| attention-kernel coreset (QMAQ, convex hull / Frank–Wolfe) without bias | 3, 5 | ≈ DIEM-exact: gains at 8–9%, tie at larger budgets |
| …plus log-mass attention bias | 1 (small budgets), 4 | unknown, never tested; this is the key uncertainty |

### Chosen direction: Importance-Weighted Attention Quadrature (IWAQ)
**Principle: relevance decides *where to spend resolution*, not *how much attention a region gets*.**

1. **Model-derived kernel.** Under the LLM's own query distribution q ~ N(m, Σ), the expected attention kernel factorizes
   as G_ij = e^{a_i} e^{a_j} e^{k_iᵀΣk_j/d}, with a_i = k_iᵀm/√d + k_iᵀΣk_i/(2d) the token's *expected attention
   propensity* (sink-ness). Minimizing the expected attention error = herding a target measure with mass ∝ e^{a_i} in
   the Σ-metric kernel. This generalizes DIEM's quadratic metric to the exact softmax kernel and adds sink-aware mass.
2. **Relevance as an importance proposal.** Choose nodes from the relevance-tilted target (SigLIP relevance ρ_i^γ ×
   propensity mass), i.e. finer resolution where the question points.
3. **Unbiased weights, injected as attention bias.** Recompute quadrature weights for the *untilted* target, and add
   log w_i to the kept tokens' logits at every layer.
   - Entropic OT shows this is the exact softmax for a changed target marginal.
   - Importance sampling shows it keeps the attention estimator unbiased: the optimal proposal ∝ |integrand| is
     relevance, and reweighting removes the bias the focus set introduced.
   - One temper α ∈ [0, 1] (bias α·log w) interpolates between faithful (α = 1) and focus-like over-emphasis (α = 0).
4. **Deterministic Frank–Wolfe / herding selector** (convex-hull optimization on the marginal polytope), O(N·K·d).

Each component maps to a root cause: (1) objective mismatch and sinks (5), (2) relevance (2), (3) measure distortion
and answer mode (4, 6), (4) noise (3). Ceiling (1) remains.

**Predictions (honest).**
- SQA3D 8%: ≈ dynamic voxel (≈49.9) or better, with terse answers kept. Probability of beating CoVeR ≈ 70%.
- SQA3D 17 / 26%: ≤ ~51.3 / ~51.6, likely below published 51.2 / 51.7 (ceiling). Probability of beating both < 10%.
- ScanQA 9 / 14 / 23%: between dynamic voxel and the focus set. If ScanQA's gains come from relevant *detail*, IWAQ
  keeps them. If they come from *over-weighting* relevant regions (ScanQA prefers fewer tokens), α < 1 is needed.
  Probability of beating published at all three ≈ 35%.

**Validation without touching test (fixes a gap we had).** Build a **ScanQA dev split** from ScanQA-*train* scenes:
frames, depth and pose exist in `frames_square`, and answers exist. Use it with the SQA3D val split. Kill criteria:
1. Phase 0 (no accuracy). On held-out questions at 8–9%, the log-mass bias must move the pruned model toward the full
   model: first-token KL drops, and the chatty rate stays ≤ dynamic voxel's.
2. Phase 1. Pre-declared α / γ grid on SQA3D val and ScanQA dev at the smallest two budgets. One config must beat both
   dynamic voxel and the focus set on the average of the two dev sets.
3. Only then, test: 6 budgets × 3 seeds.
