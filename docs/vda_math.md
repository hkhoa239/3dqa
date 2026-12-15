# Visibility–Depth Allocation (VDA): definitions, propositions and proofs

**Status.** This note belongs to the user-approved in-LLM track for `vdaq`. `vda0` makes every decision before the LLM runs.

**Where things are.**
- Proposal: `papers/proposal.md`
- Code: `LLaVA-NeXT/llava/model/vda.py`
- Gates: `scripts/check_vda_unit.py` (G0), `scripts/calib_vda.py` (G1), `scripts/eval_vda.py` (G2)

## 1. States and the forward pass

The prompt is [t0 (system); visual block; t1 (question)]. The visual block holds the tokens of each view, followed by that view's newline token. At layer e, every visual token row takes one state:

- **dropped:** removed from the sequence.
- **frozen:** keeps h^e, its input at layer e. At every layer l ∈ [e, d) it still supplies
  - a key: RoPE_pos(W_K^l RMSNorm_l(h^e) + b_K^l), and
  - a value: W_V^l RMSNorm_l(h^e) + b_V^l.

  It has no query, no o_proj, no FFN and no residual update. At layer d it is withdrawn.
- **active:** the full decoder layer. With `after_d = drop`, active visual tokens are also withdrawn at layer d.

Newline, system and question rows are always active. Positions are those of the pool sequence, and every surviving row keeps its position.

**Two attention paths:**
- *Layers with no frozen rows* use the model's own layer (flash attention, causal).
- *Layers with frozen rows* use `vda_layer`, which runs SDPA over the keys [frozen; active], with the mask
  pos_key ≤ pos_query.

The cache for decoding stores [frozen; active] keys and values (post-RoPE). The order does not matter at decode time, because each new token attends to every cached key.

**Validation:**
- **U2:** an independent reference runs the model's flash layers on the full sequence and overwrites the frozen rows after each layer. It agrees to KL 5·10⁻⁷, with the same answer.
- **U1, U3, U6:** bit-identical.

## 2. Proposition 1 (exact, one query and one head)

**Setting.**
- Logits s_i = ⟨q, k_i⟩/√d_h over the visible keys.
- Attention weights α = softmax(s), output o = Σ_i α_i v_i.
- For a token j: o_{−j} is the output with j removed, and D_j := ‖v_j − o_{−j}‖.
- Freezing j replaces (k_j, v_j) by (k̃_j, ṽ_j). Then δ_j := ⟨q, k̃_j − k_j⟩/√d_h, and w_j is j's new weight.

**(a) Drop:** o − o_{−j} = α_j (v_j − o_{−j}), so ‖Δ_drop‖ = α_j D_j.

**(b) Freeze:** õ − o = w_j (ṽ_j − v_j) + (w_j − α_j)(v_j − o_{−j}).

**(c) Bounds:**
- |w_j − α_j| ≤ α_j(1 − α_j)(e^{|δ_j|} − 1)
- w_j ≤ α_j e^{|δ_j|}

So ‖Δ_freeze‖ ≤ α_j F_j, where F_j := e^{|δ_j|}‖ṽ_j − v_j‖ + (1 − α_j)(e^{|δ_j|} − 1) D_j.

**(d) When freezing beats dropping.** With ρ_j := ‖ṽ_j − v_j‖/D_j, freezing gives the smaller error whenever

  |δ_j| < ln 2 − ln(1 + ρ_j).

**Proof.**

*(a)* o = (1 − α_j) o_{−j} + α_j v_j.

*(b)* Write α_i = e^{s_i}/Z. Only j's logit changes, by δ_j, so the new normaliser is Z̃ = Z(1 − α_j + α_j e^{δ_j}). Every other weight is rescaled by the same factor, so õ = (1 − w_j) o_{−j} + w_j ṽ_j, with w_j = α_j e^{δ_j}/(1 − α_j + α_j e^{δ_j}). Subtract (a).

*(c)* w_j − α_j = α_j(1 − α_j)(e^{δ_j} − 1)/(1 − α_j + α_j e^{δ_j}). The denominator is a convex combination of 1 and e^{δ_j}, so it is at least min(1, e^{δ_j}). Then:
- if δ_j ≥ 0: |e^{δ} − 1|/min(1, e^{δ}) = e^{δ} − 1 = e^{|δ|} − 1;
- if δ_j < 0: (1 − e^{δ})/e^{δ} = e^{−δ} − 1 = e^{|δ|} − 1.

For the second bound: if δ_j ≥ 0, w_j ≤ α_j e^{δ_j}; if δ_j < 0, w_j ≤ α_j e^{δ_j}/e^{δ_j} = α_j. Both are at most α_j e^{|δ_j|}.

*(d)* By (c) and 1 − α_j ≤ 1, F_j ≤ D_j(e^{|δ|}ρ_j + e^{|δ|} − 1). This is less than D_j exactly when e^{|δ|}(1 + ρ_j) < 2. ∎

**Numerical check.** Over 20,000 random float64 cases, the identities hold to 4·10⁻¹⁵ and the bound is never violated.

## 3. Proposition 2 (allocation under a compute budget; surrogate)

**The surrogate.** For one layer, write e_j(π) for the error contribution of token j under option π:

| Option π | Cost | Error e_j(π) |
|---|---|---|
| drop | 0 | α_j D_j |
| freeze | c | α_j F_j |
| active | 1 | 0 |

By the triangle inequality, Σ_j e_j(π_j) bounds the attention-output error when many tokens change at once (each to first order; exactly for one token). With 0 ≤ F_j ≤ D_j, minimise Σ_j e_j(π_j) subject to Σ_j cost(π_j) ≤ B.

**Claim.**
1. **Freezing is worth having** (on the lower convex hull of token j's three (cost, error) points) iff F_j ≤ (1 − c) D_j.
2. **Greedy solves the relaxation.** The LP relaxation, where each token mixes its options, is solved by taking the hull segments of all tokens in decreasing order of slope magnitude until the budget runs out. At most one token ends up mixed. The slopes are:

   | Upgrade | Slope magnitude |
   |---|---|
   | drop → freeze | σ_j^vis = α_j(D_j − F_j)/c |
   | freeze → active | σ_j^dep = α_j F_j/(1 − c) |

3. **Visibility comes first.** The relaxed optimum gives depth to token j before visibility to token i only if α_j F_j/(1 − c) > α_i(D_i − F_i)/c. With c = 0.0157 (Qwen2-7B, §4) and F ≈ D/2, that needs α_j > 61 α_i. So: visibility first, wide; then depth to the largest α_j F_j.

**Proof.**

*Claim 1.* The three points are (0, α_j D_j), (c, α_j F_j) and (1, 0). The middle point lies on or below the chord between the outer two iff α_j F_j ≤ α_j D_j (1 − c), i.e. F_j ≤ (1 − c) D_j.

*Claim 2.* This is the multiple-choice knapsack LP (Sinha & Zoltners 1979). Each item's feasible (cost, error) set is the convex hull of its options, so a relaxed solution lies on each item's lower hull. Minimising a sum of convex piecewise-linear functions under one budget is solved by allocating budget to the steepest remaining segments first (an exchange argument). The breakpoint where the budget runs out leaves at most one item fractional.

*Claim 3* follows by comparing the slopes in Claim 2. ∎

**Scope of the claim.**
- The surrogate is per layer and first order. It ignores how errors propagate through deeper layers, and it ignores that α depends on which tokens are visible.
- The proposition only says how to allocate *if* the premise F_j ≤ (1 − c) D_j holds. G1 measures the attention-weighted share of tokens for which it holds (`diag` in `calib_vda.py`), on the full model at layers l > e.
- Which α each variant uses:
  - `vdaq`: question attention at layer e (mean over heads and question rows).
  - `vda0`: α is replaced by a prior, the level-1 transported mass.

## 4. Compute model

Exact multiply-accumulates (MACs) for Qwen2-7B: d = 3584, d_KV = 512, d_FF = 18944, 28 query heads, head dimension 128.

| Item | MACs |
|---|---|
| Active row, per layer | 233.0 M (Q, K, V, O and the FFN), plus 7,168 per causal (query, key) pair |
| Frozen row, per layer | 3.67 M (K and V only) |

So c = 3.67/233.0 = 0.0157.

**How each configuration is matched to CORA.** The planner `vda.matched_W` finds the largest W whose analytic MACs are at most those of CORA's compute-matched configuration (M = 28K/22 for 16 layers, M/2 for 12 layers), at the dataset's median text length.
- **Accuracy of the planner:** the analytic count agrees with the exact counter to 1·10⁻⁴ (U4).
- **Per-question check:** every test row records its exact MACs relative to CORA's configuration at that question's text length (`macs_ratio`).

**Memory and time.** KV memory exceeds CORA's (1.6–2.3× in the proposal's operating points). It is reported separately, together with wall-clock time.
