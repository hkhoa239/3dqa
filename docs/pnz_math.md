# Peek-and-Zoom (PnZ): definitions, propositions and proofs

**Status.** PnZ belongs to the user-approved in-LLM track: the question is read before the zoom tokens are chosen.

**Where things are.**
- Proposal: `papers/proposal_peek_zoom.md`
- Code: `LLaVA-NeXT/llava/model/peek_zoom.py`
- Gates: `scripts/check_pnz_unit.py` (G0), `scripts/calib_pnz.py` (G1), `scripts/eval_pnz.py` (G2), `scripts/pnz_report.py`

## 1. Construction

**Prompt pieces.**
- t0: the system prompt and the user-turn header.
- t1: the question rows (n_q of them), then the answer template.
- Visual block: per view, the kept tokens in raster order, then that view's newline.

**Steps.**
1. **Prefix (question-free).** DIEM keeps P tokens (the report's selector at budget P). The prefix [t0; P block] runs through all 28 layers. Its KV cache is snapshotted, before any decode, and reused for every question about the scene.
2. **Cells.** Every valid scene token j is assigned to its nearest P medoid in DIEM's joint space z (same z, same Voronoi rule as DIEM's transported mass).
   - n_c: the size of cell c, including the medoid.
   - σ_c²: the mean of ‖z_j − z_c‖² over the cell.
3. **Peek.** The question rows (positions plen, plen+1, …) run through layers 0..15 against the cached prefix. At layer 16 we compute, for each head and question row:
   - the query from that layer's own projections and RoPE;
   - keys = [cached prefix keys (post-RoPE); the question rows' own keys];
   - a causal softmax.

   r_c is the attention on prefix token c, averaged over heads and question rows. U2 checks this against question attention from one forward of [t0; P; question] (agreement within 0.4%, identical top-20).
4. **Zoom.** Water-filling (Proposition 2) gives q_c per cell. In each cell, members are added in farthest-point order in z, starting from the medoid. The Q block is laid out per view: the zoom tokens in raster order, then the view's newline. Empty views are omitted.
5. **Answer.** [Q block; t1] is prefilled against the reused prefix cache through all 28 layers, then the answer is greedy-decoded with the report's repetition penalty.

**Variants.**
- `rel`: r_c is divided by the same quantity for a fixed generic question ("Describe the scene."), computed once per prefix.
- `after`: the question rows run through all 28 layers during the peek and stay in the cache. The answer pass appends [Q block; template].

## 2. Proposition 1: exact prefix reuse

**Statement.** For a decoder with causal self-attention, position-wise RMSNorm, MLP and residuals, and RoPE at fixed positions, the hidden state and the keys and values of row t at every layer depend only on rows 1..t. Hence:
- The prefix states are the same in the peek sequence, in the answer sequence, and alone.
- The answer pass with the reused cache equals one forward over [t0; P; Q; t1] (for `after`: over [t0; P; question; Q; template]), in exact arithmetic.

**Proof.** Induction over layers; this is the same as `docs/emq_math.md`, Proposition (a).
- *Base case:* h_t^{(0)} = x_t.
- *Inductive step:* assume h_s^{(ℓ)} depends only on x_{1:s} for every s ≤ t. Then Q_t, K_t and V_t at layer ℓ are position-wise functions of h_t^{(ℓ)} (RMSNorm, a linear map, RoPE at the fixed position t). The causal attention output at t uses only Q_t and {K_s, V_s}_{s ≤ t}. The MLP and residual are position-wise. So h_t^{(ℓ+1)} depends only on x_{1:t}.
- *Consequence:* the cached prefix keys and values are exactly those of the prefix states, at the same positions. ∎

**Numerical checks (bf16).** The chunked and one-shot prefills use different kernel tilings, so they agree only to rounding:
- U1: KL 2.5·10⁻⁵, same answer.
- U3: KL 7.9·10⁻⁷.
- U6: KL 6.7·10⁻⁶, same first token.
- U7: reusing the prefix snapshot across questions is bit-identical to rebuilding it.

## 3. Proposition 2: zoom allocation (water-filling)

**Model.** Farthest-point refinement of a cell with spread σ_c² lowers its quantisation distortion as D_c(q) = n_c σ_c² (q + 1)^{−2/d}. This is the high-resolution (Zador) rate; we use d = 2, because scene surfaces are 2D.

**Problem.** Minimise Σ_c w_c D_c(q_c), with w_c = (r_c / max r)^γ, subject to Σ_c q_c = Q and 0 ≤ q_c ≤ n_c − 1.

**Solution.** q_c = clip(κ (w_c n_c σ_c²)^{d/(d+2)} − 1, 0, n_c − 1), where κ is the unique value with Σ q_c = Q. For d = 2 the exponent is 1/2.
- **γ → ∞:** fill cells in decreasing r_c.
- **Rounding to integers:** largest remainder, respecting the caps.

**Proof.**
1. Each term w_c D_c(q) is strictly convex and decreasing on q > −1. The feasible set is a box intersected with one hyperplane. So the KKT conditions are necessary and sufficient, and the minimiser is unique.
2. For an interior q_c, stationarity reads w_c n_c σ_c² (2/d)(q_c + 1)^{−(d+2)/d} = λ, which gives (q_c + 1) ∝ (w_c n_c σ_c²)^{d/(d+2)}.
3. At the box bounds, the KKT multipliers of the bounds give the clip.
4. Σ_c clip(κ a_c − 1, 0, n_c − 1) is continuous and non-decreasing in κ. It runs from 0 up to Σ (n_c − 1) ≥ Q, so bisection finds κ.
5. As γ → ∞, the weight of the top cell dominates every other weight. The relaxed solution then fills cells in order of r, which is the greedy rule.

U5 compares the integer solution with brute force on random small instances: within 2%, sum and box exact. ∎

## 4. Compute accounting

**Chunk cost.** A chunk of n rows appended after c cached rows and run through L layers costs

  L · [n · 233.0 M + (n·c + n(n+1)/2) · 7,168] MACs (U4: exact against one-shot).

**Budget rule (token-layer accounting).**
- P = round(ρ_P (K − 12 − τ_med)), where τ = ⌈16 n_q / 28⌉ is the peek's cost in token-equivalents and τ_med uses the split's median n_q.
- Per question: Q = K − P − 12 − τ(n_q). The 12 is an upper bound on the Q block's newlines.
- `rel` also pays ⌈16 n_g / 28⌉ for the generic question.
- `after` pays no τ, because its question rows are not re-run.

Every row records its exact MACs relative to the single-stage method at K for that question (`macs_ratio`).
