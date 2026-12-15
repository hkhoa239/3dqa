# Two-level decoder-metric selection: objective and proofs

Track approved by the user on 2026-12-03. Level 1 runs before the LLM, and level 2 runs inside the answer's own forward pass. This track is separate from the question-free DIEM report.

## 1. Setting

- **Level 1, before the LLM.** DIEM keeps M visual tokens. This is the report's method with budget M, and it does not use the question.
- **Level 2, before decoder layer ℓ.** Layers 0..ℓ−1 run on [system; M visual; question]. Before layer ℓ, the M candidates are cut to B, and layers ℓ..27 run on the B kept tokens. The KV cache of layers below ℓ keeps all M tokens.
- **Positions.** Every kept token keeps its RoPE position.
- **Newline tokens.** The 12 per-view newline tokens are always kept and are not counted in M or B.
- **Compute matching (CORA, Eq. 1).** We use n_L = 28 and r = B/M:

  ℓ·M + (n_L − ℓ)·r·M = n_L·K,  so  M = n_L·K / (ℓ + (n_L − ℓ)·r).

  With ℓ = 16 and r = 1/2, M = 28K/22. With ℓ = 8, M = 28K/18.

## 2. Objective

$$J_\tau(S)=\sum_t a_t\,\min\Big(\tau,\ \min_{j\in S}\lVert z_t-z_j\rVert^2\Big),\qquad |S|=B.$$

- **The joint space z_t.** z_t = [p_t/σ_p ; kv_t/σ_kv]. Here p_t is the token's 3D point. kv_t is the input of layer ℓ's attention, projected to pre-RoPE keys (4 KV heads × 128) and values (4 × 128). Each block is centred and scaled to unit total variance, as in DIEM's joint embedding.
- **The mass a_t.** a_t = m_t · rel_t^β.
  - m_t is the level-1 transported mass: the coverage-weighted mass w of the scene's valid tokens whose nearest kept token in the level-1 space is t.
  - rel_t is the mean question-to-token attention at layer ℓ, rescaled to mean 1 over the candidates.
  - With β = 0 the selection does not depend on the question. Visual tokens come before the question, so their states at layer ℓ, and therefore kv_t, are question-independent.
- **The threshold τ.** τ = c·s, where s is the a-weighted median squared distance from each candidate to its nearest other candidate.
- **Relation to CORA.** CORA's Stage 2 objective, F(S) = Σ_i w_i min(c̄, min_j c_ij), has the same truncated form, with cost 1 − cos + γ‖Δx‖/R.

## 3. Propositions

**P1 (τ → 0 gives top-B).** Suppose the candidates are distinct and τ < min_{t≠j} ‖z_t − z_j‖². Then J_τ(S) = τ(Σ_t a_t − Σ_{t∈S} a_t). So S minimizes J_τ exactly when it is a top-B set by a.

*Proof.* Take t ∈ S. Its inner minimum is 0, so it contributes 0. Take t ∉ S. Its inner minimum is at least the smallest pairwise squared distance, which exceeds τ, so it contributes a_t·τ. Adding these gives the expression. ∎

**P2 (τ → ∞ gives k-medoids).** If τ ≥ max_{t,j} ‖z_t − z_j‖², then J_τ(S) = Σ_t a_t min_{j∈S} ‖z_t − z_j‖², the weighted B-medoid objective. ∎

**P3 (descent and guard).** For centres C, define

J_τ(C) = min over assignments σ: t → {∅} ∪ [B] of Σ_t a_t·cost(t, σ(t)),

where cost(t, ∅) = τ and cost(t, k) = ‖z_t − c_k‖².

(a) A Lloyd step does not increase J_τ(C). The step first assigns each token to its nearest centre, or to ∅ when that distance exceeds τ. It then moves every centre that has assigned tokens to their a-weighted mean, and leaves the other centres in place.

(b) The emitted set satisfies J_τ(output) ≤ J_τ(S₀). The emitted set is the medoid set plus the top-up, replaced by S₀ whenever that is better under J_τ evaluated on tokens.

*Proof.*
- (a) The assignment step attains J_τ(C). With σ fixed, centre k's term Σ_{σ(t)=k} a_t ‖z_t − c_k‖² is minimized by the weighted mean. An empty centre's term is 0 whatever its position. So the objective at the old σ does not increase when the centres move. Re-minimizing over σ can only lower it further.
- (b) holds by construction. ∎

**Corollary.**
- *Question-aware variant.* Start from S₀ = CORA's top-B by its layer-(ℓ) score. The output is then never worse than CORA's cut under J_τ, and τ = 0 returns CORA's cut exactly.
- *Question-free variant.* Start from S₀ = top-B by m.

**Not claimed.**
- No bound links J_τ to answer accuracy. The label-free check measures that link empirically.
- The joint loop has no global optimum guarantee (as with e-means).
- Masses only steer the selection. Nothing is added to the attention logits: the log-mass bias failed its own check, `results/iwaq/phase0_summary.json`.

## 4. Unit checks

`scripts/check_two_level_unit.py`, run on CPU, passes all five checks:

- **U1:** compute matching.
- **U2:** P1. The solver keeps the top-B, and the top-B has the smallest J among 2,000 random sets.
- **U3:** P3. The trace is monotone and J(out) ≤ J(init) over 40 random cases × 4 values of τ.
- **U4:** P2. With τ = ∞ the centres equal a plain weighted Lloyd run.
- **U5:** exactly B distinct tokens, and τ = 0 returns the initial set.
