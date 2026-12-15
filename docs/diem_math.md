# DIEM: Decoder-Induced e-Means, mathematical specification

DIEM is a variant of question-free EMQ (`wem:pool=full:fill=1:rel=none`, see [emq_math.md](emq_math.md)). It changes exactly one thing: the **appearance block** of the joint embedding. EMQ uses PCA-64 of SigLIP features. DIEM uses a metric derived from the frozen language decoder's first-layer parameters.

Everything else is unchanged: valid tokens, depth-hole filling, the geometry block, the voxel coverage prior $w^{\text{cov}}$, the weighted e-means optimizer, medoid emission, the exact-budget top-up, the token order, positions and the prompt. Code: `LLaVA-NeXT/llava/model/diem.py`; integration in `scripts/emq_lab.py` (`Lab.diem_metric`, `Lab.diem_space`, variant option `diem=<rank>`). Verification: `scripts/check_diem.py`, results in `results/diem_check.json`.

**Research hypothesis (not a theorem).** Visual-token redundancy should be measured in the space where the decoder consumes visual information, not only in the space where the vision encoder produced it. The propositions below are exact statements about the construction. Whether they translate into better QA accuracy is an empirical question (see [diem_results.md](diem_results.md)).

---

## 1. Notation

| Symbol | Meaning (LLaVA-OV-Qwen2-7B, read from the checkpoint) |
|---|---|
| $x_i \in \mathbb R^d$ | projected visual token $i$, exactly as the LLM receives it (`sc["proj"]`), $d = 3584$ |
| $\mathrm{RMSNorm}_0$ | layer-0 input norm: $\mathrm{RMSNorm}_0(x) = \gamma \odot x / \sqrt{\tfrac1d\lVert x\rVert^2 + \epsilon}$, with the checkpoint's $\gamma$ and $\epsilon = 10^{-6}$ |
| $u_i = \mathrm{RMSNorm}_0(x_i)$ | normalized visual token |
| $H = 28$, $G = 4$, $d_h = 128$ | query heads, key/value heads, head dimension |
| $g(h) = \lfloor h/(H/G)\rfloor$ | key/value head serving query head $h$ (HF `repeat_kv` layout, verified, §8) |
| $W_{Q,h}, b_{Q,h}$ | layer-0 query projection rows of head $h$ ($d_h\times d$) and bias |
| $W_{K,g}, b_{K,g}$; $W_{V,g}, b_{V,g}$ | layer-0 key and value projections of key/value head $g$, and biases (Qwen2 has q/k/v biases) |
| $\{e_t\}_{t=1}^{T}$ | vocabulary embedding rows of the tokenizer's vocabulary, $T = 151{,}647$ (`len(tokenizer)`); the 417 further rows of the $152{,}064$-row table are padding that no token id indexes |
| $\tilde e_t = \mathrm{RMSNorm}_0(e_t)$ | normalized vocabulary embedding |

Head $h$'s content-only attention logit of query $q$ on visual token $i$ is $\ell_{i,h}(q) = q^\top k_{i,h}/\sqrt{d_h}$, with $k_{i,h} = W_{K,g(h)}u_i + b_{K,g(h)}$. Its value is $v_{i,h} = W_{V,g(h)}u_i + b_{V,g(h)}$. Write $\delta = \delta_{ij} = u_i - u_j$.

## 2. Construction

**Query second moment (backbone-level, question-independent).**

$$\mu_E = \frac1T\sum_t \tilde e_t,\qquad C_E = \frac1T\sum_t \tilde e_t\tilde e_t^\top,$$

$$C_{Q,h} = \mathbb E_t\big[(W_{Q,h}\tilde e_t + b_{Q,h})(W_{Q,h}\tilde e_t + b_{Q,h})^\top\big] = W_{Q,h}C_EW_{Q,h}^\top + W_{Q,h}\mu_Eb_{Q,h}^\top + b_{Q,h}\mu_E^\top W_{Q,h}^\top + b_{Q,h}b_{Q,h}^\top .$$

The query bias does not cancel in a second moment, so it is included. $t$ is uniform over the $T$ vocabulary rows.

**Key and value metrics.**

$$M_K = \frac1H\sum_{h=1}^{H}\frac{W_{K,g(h)}^\top C_{Q,h}W_{K,g(h)}}{d_h},\qquad M_V = \frac1H\sum_{h=1}^{H}W_{V,g(h)}^\top W_{V,g(h)} .$$

**Normalization (trace rule).**

$$\widetilde M_K = \frac{M_K}{\operatorname{tr}M_K},\qquad \widetilde M_V = \frac{M_V}{\operatorname{tr}M_V},\qquad M = \tfrac12\widetilde M_K + \tfrac12\widetilde M_V,\quad \operatorname{tr}M = 1 .$$

*Justification.* For any random perturbation with $\mathbb E[\delta\delta^\top] = \sigma^2 I$ (isotropic), $\mathbb E[\delta^\top\widetilde M\delta] = \sigma^2\operatorname{tr}\widetilde M = \sigma^2$. So under an isotropic perturbation model, the normalized key and value blocks contribute equally in expectation, whatever their raw magnitudes.
- The rule depends only on the parameters: it is backbone-level, deterministic, and uses no labels or scenes.
- The global scale of $M$ does not matter, since the block is standardized below; only the key:value ratio does, and the trace rule fixes it.
- Measured: $\operatorname{tr}M_K = 3.688$ and $\operatorname{tr}M_V = 27.41$. Without normalization, values would outweigh keys by about 7.4×.
- This is a modeling choice: visual-token differences are not isotropic.

**Rank-$r$ factor.** With $M = \sum_k\lambda_k\phi_k\phi_k^\top$ and $\lambda_1\ge\dots\ge\lambda_d\ge 0$,

$$M_r = \sum_{k\le r}\lambda_k\phi_k\phi_k^\top,\qquad B = \Lambda_r^{1/2}\Phi_r^\top\in\mathbb R^{r\times d},\qquad f_i = Bu_i\in\mathbb R^r,\qquad r = 128 .$$

**Joint embedding** (same scaling rule as EMQ's geometry block):

$$z_i^{\text{DIEM}} = \Big[\tfrac{p_i - \bar p}{\sigma_p};\ \sqrt\lambda\,\tfrac{f_i - \bar f}{\sigma_D}\Big],\qquad \sigma_p^2 = \tfrac1n\sum_i\lVert p_i-\bar p\rVert^2,\ \ \sigma_D^2 = \tfrac1n\sum_i\lVert f_i-\bar f\rVert^2,\ \ \lambda = 1 .$$

**Objective and emission** (EMQ's optimizer, unchanged):

$$\min_{C,\ |C| = K}\ \sum_{i\in\mathcal V}w_i^{\text{cov}}\min_k\lVert z_i^{\text{DIEM}} - c_k\rVert^2,\qquad m_k = \arg\min_{i:\,a(i)=k}\lVert z_i^{\text{DIEM}} - c_k\rVert^2,\qquad X_{\text{out}} = \{x_i : i\in S\},\ |S| = K .$$

The decoder-induced features select tokens; the LLM receives the **original** projected tokens $x_i$.

**What is computed, and when.**
- **Once per backbone and rank, cached** (`results/emq/diem/metric_r128.pt`): $C_E$ and $\mu_E$ in fp64, accumulated in 8,192-row chunks; $C_{Q,h}$, $M_K$, $M_V$, $M$; and a dense symmetric eigendecomposition of the $3584\times3584$ matrix $M$ (fp64). Measured: 7.5–8.2 s, under 1 GB of extra GPU memory.
- **Per scene:** $f = B\,\mathrm{RMSNorm}_0(x)$, at $n\times d\times r$ FLOPs. Measured: 4–14 ms per scene, then cached.
- No decoder layer, scene prefill, question, attention extraction or KV cache is involved anywhere (§8).

---

## 3. Proposition 1 (expected attention-logit distortion)

**Statement.** Let $t$ be uniform on the $T$ vocabulary rows and $q_h = W_{Q,h}\tilde e_t + b_{Q,h}$. For any two visual tokens,

$$\frac1H\sum_{h=1}^{H}\mathbb E_t\big[(\ell_{i,h}(q_h) - \ell_{j,h}(q_h))^2\big] = \delta^\top M_K\,\delta,\qquad \frac1H\sum_{h=1}^{H}\lVert v_{i,h} - v_{j,h}\rVert^2 = \delta^\top M_V\,\delta .$$

*Proof.*
1. The key bias cancels: $k_{i,h} - k_{j,h} = W_{K,g(h)}\delta$. Hence $\ell_{i,h} - \ell_{j,h} = q_h^\top W_{K,g(h)}\delta/\sqrt{d_h}$.
2. Squaring gives $(q_h^\top W\delta)^2 = \delta^\top W^\top q_hq_h^\top W\delta$, where $W = W_{K,g(h)}$.
3. Expectation is linear, and $\mathbb E_t[q_hq_h^\top] = C_{Q,h}$ by expanding the affine product (§2). So $\mathbb E_t[(\ell_{i,h}-\ell_{j,h})^2] = \delta^\top W_{K,g(h)}^\top C_{Q,h}W_{K,g(h)}\delta/d_h$.
4. Averaging over $h$ gives $\delta^\top M_K\delta$.
5. For values, the bias cancels the same way: $v_{i,h} - v_{j,h} = W_{V,g(h)}\delta$, and $\lVert W\delta\rVert^2 = \delta^\top W^\top W\delta$. Averaging over $h$ gives $\delta^\top M_V\delta$.

∎

**Scope.** This is an identity about the *content-only*, *first-layer* logit, under the *vocabulary* query distribution (§9).

**Check.** Computed exactly over all 151,647 vocabulary rows through the real `q_proj`/`k_proj` modules (with biases) and HF `repeat_kv`, for 12 real token pairs on 3 scenes:
- relative error $\le 2.4\times10^{-14}$;
- with the wrong head map $h \bmod G$, the error is 4–90%.

## 4. Proposition 2 (positive semidefiniteness)

**Statement.** $C_E$, every $C_{Q,h}$, $M_K$, $M_V$ and $M$ are symmetric positive semidefinite. Moreover $\operatorname{tr}M_V > 0$ whenever some $W_{V,g}\ne 0$, and $\operatorname{tr}M_K > 0$ whenever some $C_{Q,h}^{1/2}W_{K,g(h)}\ne 0$, so the normalization is well defined.

*Proof.*
1. $C_E$ is an average of outer products $\tilde e\tilde e^\top$, so $y^\top C_Ey = \frac1T\sum_t(\tilde e_t^\top y)^2\ge 0$.
2. $C_{Q,h} = \mathbb E[q_hq_h^\top]$ is a second moment, so $y^\top C_{Q,h}y = \mathbb E[(q_h^\top y)^2]\ge0$.
3. Congruence preserves PSD: $y^\top W^\top CWy = (Wy)^\top C(Wy)\ge 0$.
4. Nonnegative combinations of PSD matrices are PSD, which covers $M_K$, $M_V$ and $M$.
5. Symmetry holds termwise, since $(W^\top CW)^\top = W^\top C^\top W$ with $C$ symmetric.
6. For the traces: $\operatorname{tr}M_V = \frac1H\sum_h\lVert W_{V,g(h)}\rVert_F^2$ and $\operatorname{tr}(W^\top CW) = \lVert C^{1/2}W\rVert_F^2$.

∎

**Check.**
- Smallest eigenvalue relative to the largest: $-8.0\times10^{-17}$ for $M_K$, $-9.3\times10^{-17}$ for $M_V$, $-5.3\times10^{-17}$ for $M$. That is zero to fp64 rounding.
- Raw $C_{Q,h}$ asymmetry before symmetrization is at most $5.0\times10^{-16}$.
- $\operatorname{tr}M = 1$.

## 5. Proposition 3 (Euclidean equivalence)

**Statement.** Let $B$ have rank $r$, i.e. $\lambda_r(M) > 0$. Then:
- (i) $\lVert f_i - f_j\rVert^2 = \delta^\top M_r\delta$ for all $i, j$.
- (ii) The weighted Mahalanobis quantization problem in $u$-space,
  $$\min_{\tilde c_1..\tilde c_K\in\mathbb R^d}\sum_iw_i\min_k(u_i-\tilde c_k)^\top M_r(u_i-\tilde c_k),$$
  has the same optimal value as Euclidean quantization of $\{f_i\}$ in $\mathbb R^r$. Assignments correspond one-to-one, through $c_k = B\tilde c_k$.
- (iii) The same holds for the joint metric $\operatorname{diag}(I_3/\sigma_p^2,\ (\lambda/\sigma_D^2)M_r)$ on $(p, u)$ and Euclidean quantization of $z^{\text{DIEM}}$.

So EMQ's weighted e-means can be used unchanged.

*Proof.*
1. (i): $M_r = \Phi_r\Lambda_r\Phi_r^\top = B^\top B$, so $\delta^\top M_r\delta = \lVert B\delta\rVert^2 = \lVert f_i - f_j\rVert^2$.
2. (ii): for any $\tilde c$, $(u-\tilde c)^\top M_r(u-\tilde c) = \lVert Bu - B\tilde c\rVert^2$. So each $u$-space objective value equals the $f$-space objective at the centres $B\tilde c_k$.
3. Conversely, $B$ has rank $r$, so it is onto $\mathbb R^r$, and every $c\in\mathbb R^r$ equals $B\tilde c$ for some $\tilde c$, e.g. $\tilde c = B^+c$. The two feasible sets of objective values therefore coincide, as do their infima and the nearest-centre assignments.
4. (iii): block-diagonal metrics add over blocks. Centering and the scalars $1/\sigma_p$ and $\sqrt\lambda/\sigma_D$ are a translation and per-block scalings, applied identically to tokens and centres.

∎

**Check.**
- $\lambda_{128} = 1.22\times10^{-3} > 0$.
- $\lVert Bu_i - Bu_j\rVert^2$ against $\delta^\top M_r\delta$, where $M_r$ comes from an independent eigendecomposition: relative error $\le 2.6\times10^{-6}$ (fp32 $B$) on 1,500 real pairs.
- The geometry block of $z^{\text{DIEM}}$ equals EMQ's to $10^{-6}$.

## 6. Proposition 4 (low-rank approximation bound)

**Statement.** For every $\delta\in\mathbb R^d$,

$$0\ \le\ \delta^\top M\delta - \delta^\top M_r\delta\ \le\ \lambda_{r+1}(M)\,\lVert\delta\rVert^2 .$$

*Proof.*
1. $\delta^\top(M - M_r)\delta = \sum_{k>r}\lambda_k(\phi_k^\top\delta)^2$.
2. Each term is $\ge 0$, because $\lambda_k\ge 0$ (Proposition 2).
3. Each $\lambda_k\le\lambda_{r+1}$ for $k > r$, so the sum is at most $\lambda_{r+1}\sum_{k>r}(\phi_k^\top\delta)^2\le\lambda_{r+1}\lVert\delta\rVert^2$, because $\{\phi_k\}$ is orthonormal.

∎

**Check.**
- $\lambda_{129} = 1.2155\times10^{-3}$, and $\lambda_1 = 0.295$.
- Rank 128 holds 61.7% of $\operatorname{tr}M$. The spectrum is flat around $r$: $\lambda_{128}\approx\lambda_{129}$.
- On real pairs, rank 128 captures about 75% of $\delta^\top M\delta$ on average.
- The measured gap was at most $0.12\,\lambda_{129}\lVert\delta\rVert^2$, and never negative.

## 7. Proposition 5 (medoid approximation)

Let $J(C,a) = \sum_iw_i\lVert z_i - c_{a(i)}\rVert^2$ and $J_{\text{med}}(S) = \sum_iw_i\min_{s\in S}\lVert z_i - z_s\rVert^2$, both in the DIEM space $z = z^{\text{DIEM}}$. Fix an assignment $a$ and centres $C$, and let $m_k$ be the member of cluster $k$ nearest $c_k$.

**Statement.**
- (a) If each $c_k$ is the $w$-weighted mean of its cluster under $a$, then $J_{\text{med}}(\{m_k\})\le 2J(C,a)$.
- (b) For arbitrary centres, $J_{\text{med}}(\{m_k\})\le 4J(C,a)$.
- (c) In case (a), $J_{\text{med}}(S)\le 2\frac{J(C,a)}{J(C^\star)}J_{\text{med}}(S^\star)$, where $C^\star$ minimizes $J$ and $S^\star$ minimizes $J_{\text{med}}$ over $K$-subsets.
- (d) In decoder terms, by Propositions 3 and 4: the appearance part of $J$ equals $(\lambda/\sigma_D^2)\sum_iw_i(u_i-\tilde c_{a(i)})^\top M_r(u_i-\tilde c_{a(i)})$. The full-rank metric adds at most $(\lambda/\sigma_D^2)\lambda_{r+1}\sum_iw_i\lVert u_i - \tilde c_{a(i)}\rVert^2$, which is a bound on the rank-truncation error, not on the medoid step.

*Proof.* EMQ's Proposition 4 ([emq_math.md §10.3](emq_math.md)) uses only three facts:
1. the clustering space is Euclidean, which holds here by Proposition 3;
2. medoids are chosen in that same space, which `cluster_representatives` does on `sp["Z"]` $= z^{\text{DIEM}}$;
3. the weights satisfy $w\ge 0$, which holds for $w^{\text{cov}}$.

Its steps (min $\le$ weighted average, the parallel-axis identity, $\lVert a+b\rVert^2\le2\lVert a\rVert^2 + 2\lVert b\rVert^2$, and top-up tokens only adding candidates) therefore carry over verbatim. (d) follows by applying Proposition 4 to each $\delta = u_i - \tilde c_{a(i)}$. ∎

**Which case applies to the code.** As in EMQ, the final medoids use the final assignment, while the centres are weighted means of the previous assignment $a_0$. So (b) applies to the code exactly, and (a) applies to $(C, a_0)$.

**What is not claimed.** The bounds hold for the *joint* distortion. Because the medoid minimizes the joint distance, no separate factor-2 bound follows for the appearance block alone.

## 8. Proposition 6 (exact budget)

**Statement.** If $n = |\mathcal V|\ge K$ eligible (valid) tokens exist, DIEM outputs exactly $K$ distinct original visual tokens. The features delivered to the LLM are the unmodified $x_i$.

*Proof.*
1. Clusters are disjoint, so their medoids are distinct indices, and there are at most $K$ of them, one per non-empty cluster.
2. `exact_budget` adds the highest-scoring not-yet-chosen indices. There are $n - |R|\ge K - |R|$ of them, so the output has exactly $K$ distinct indices.
3. DIEM never writes features. `quantize` returns `feat = None` for medoid emission, and `visual_blocks` gathers rows of `sc["proj"]` at the chosen indices, in native raster order, with the per-view newline.

∎

**Check (3 scenes × 2 budgets):**
- `kept` $= K$ and `distinct` $= K$, at 1,225 and at 3,499;
- `feat is None`;
- the emitted rows are bit-identical to `sc["proj"]` at the chosen indices.

**No LLM before selection (structural and measured).**
- The metric uses parameters only, under `torch.no_grad()`.
- Forward pre-hooks on all 28 decoder layers and on the decoder counted **0 calls** during the metric build and during scene embedding plus selection on every checked scene. The same hooks counted 87 calls when the LLM then answered, so they do fire.

**Question independence.**
- The selection call (`Lab.space`, `Lab.diem_space`, `quantize`) takes no question argument.
- The variant asserts `rel=none`.
- In the pipeline smoke run (40 questions of one scene, `--diag`), all 40 DIEM rows have the same selection hash.

**Determinism.** Two repeated selections with seed 0 are identical on all checked scenes and budgets. So are two repeats of the original EMQ.

**Original EMQ unchanged.**
- The patch to `emq_lab.py` is purely additive: `diff` shows 0 removed or changed lines.
- DIEM code runs only when `diem` is in the variant; `--diag` only adds record fields.
- Re-running an existing variant (`rel=none:sal=0.5@1225`) reproduced its earlier answers on 40/40 questions.

---

## 9. Assumptions, limitations, hypotheses

These are **not** proved, and the results must be read with them in mind.

1. **Content-only.** Qwen2 applies RoPE to $q$ and $k$. Real logits are $q^\top R_{\Delta}k/\sqrt{d_h}$ with a relative-position rotation, which DIEM ignores. Two tokens with identical content at different positions have different real logits.
2. **Surrogate queries.**
   - The uniform distribution over vocabulary embeddings stands in for the real layer-0 queries.
   - Real text queries are vocabulary rows too: chat template, question and answer tokens. But their frequencies are not uniform.
   - Visual tokens also query other visual tokens in causal self-attention, and that is not modeled.
3. **First layer only.** Deeper layers see contextualized states, and nothing here characterizes them.
4. **Normalization.** The trace rule equalizes key and value contributions under isotropic perturbations, which real visual differences are not. $r = 128$ keeps 61.7% of $\operatorname{tr}M$.
5. **Precision.** $\mathrm{RMSNorm}_0$ is evaluated in fp32 throughout. HF rounds the normalized state to the model dtype before multiplying by $\gamma$; that rounding is omitted.
6. **No accuracy guarantee.** Lower decoder-induced distortion of the kept set does not imply higher QA accuracy, and nothing above shows it. A related ceiling observation: on ScanQA the full-token model is not more accurate than CoVeR ([sota_code_survey.md §0](sota_code_survey.md)).
7. **No novelty claim** is made here beyond the construction as stated.

## 10. Fixed configuration (identical at both budgets)

| Setting | Value |
|---|---|
| Variant string | `wem:pool=full:fill=1:rel=none:diem=128` |
| Rank $r$ | 128 |
| Geometry coefficient $\lambda$ | 1.0 |
| Key/value weights | $\tfrac12,\tfrac12$ after trace normalization |
| Vocabulary rows | the 151,647 tokenizer rows |
| Coverage prior | voxel 0.10 m, `fill=1`, weights $w^{\text{cov}}\cdot(0.1 + 1)$, a constant factor |
| Optimizer | EMQ defaults: e-means, $T$, revival by distortion, one final Lloyd step, medoid emission, exact budget, seed 0 |
| Question, relevance, saliency, attention edits | none |

No setting was chosen using SQA3D accuracy.

---

## 11. DIEM-Q: question-conditioned layer-0 relevance, without running the decoder

*Added after the DIEM runs, at the user's decision to use the question as long as no LLM layer runs. DIEM-Q is **not question-free**.* Variant: `wem:pool=full:fill=1:rel=l0:diem=128`. Code: `diem.layer0_params`, `layer0_keys` and `layer0_relevance`; `Lab.l0_relevance`. Checks: `scripts/check_diemq.py` → `results/diemq_check.json`.

DIEM-Q keeps DIEM's embedding $z^{\text{DIEM}}$ and optimizer and changes only the weights. EMQ's existing relevance pipeline is used unchanged, with its relevance $r$ now coming from the decoder's own first-layer attention.

### 11.1 Definition

Let $\mathcal T_q$ be the token ids of the question text the LLM reads. For SQA3D that is situation and question concatenated as in the prompt, tokenized without chat-template tokens. With $\tilde e_t = \mathrm{RMSNorm}_0(e_t)$ and $q_{t,h} = W_{Q,h}\tilde e_t + b_{Q,h}$, define the content-only layer-0 logits and the attention restricted to the $n$ valid visual tokens:

$$\ell_{i,h}(t) = \frac{q_{t,h}^\top(W_{K,g(h)}u_i + b_{K,g(h)})}{\sqrt{d_h}},\qquad p_{t,h}(i) = \frac{e^{\ell_{i,h}(t)}}{\sum_{j\in\mathcal V}e^{\ell_{j,h}(t)}},\qquad r_i = \frac{n}{H|\mathcal T_q|}\sum_{t\in\mathcal T_q}\sum_{h=1}^{H}p_{t,h}(i).$$

The weights are EMQ's relevance weights, with all values at EMQ's defaults (used by every earlier relevance variant):
1. 3D diffusion $\tilde r = (1-\eta)r + \eta\,(\text{Gaussian smoothing of } r)$, with $\eta = 0.5$, $\sigma = 0.5$ m, over 32 neighbours;
2. normalization to mean 1;
3. $w_i = w^{\text{cov}}_i(\rho + \tilde r_i)^\gamma$, with $\rho = 0.1$, $\gamma = 1$.

The objective is $\sum_iw_i\min_k\lVert z_i^{\text{DIEM}} - c_k\rVert^2$. DIEM is the special case $r\equiv 1$.

### 11.2 Proposition 7 (properties of the layer-0 relevance)

**Statement.**
- (a) $r_i > 0$ and $\frac1n\sum_ir_i = 1$.
- (b) $r$ does not depend on the key bias $b_K$.
- (c) $r_i/n$ is the probability that a uniformly drawn (question token, head) pair puts on visual token $i$ under content-only layer-0 attention restricted to the visual keys.
- (d) $r$ is a function of the question's token ids, the projected visual tokens and the frozen parameters $(\gamma_0, \epsilon, E, W_Q, b_Q, W_K)$ only. Computing it runs no decoder layer.

*Proof.*
- (a) Each $p_{t,h}$ is a softmax, so it is positive and sums to 1 over $i$. Hence $\sum_ir_i = \frac{n}{H|\mathcal T_q|}\cdot H|\mathcal T_q| = n$.
- (b) $\ell_{i,h}(t) = q_{t,h}^\top W_{K,g(h)}u_i/\sqrt{d_h} + q_{t,h}^\top b_{K,g(h)}/\sqrt{d_h}$. The second term does not depend on $i$, and a softmax is invariant to adding a constant to all its arguments.
- (c) Restate the definition: $r_i/n = \frac{1}{H|\mathcal T_q|}\sum_{t,h}p_{t,h}(i) = \mathbb E_{(t,h)\sim\text{Unif}}[p_{t,h}(i)]$.
- (d) The code computes it as an embedding-table lookup, $\mathrm{RMSNorm}_0$, and two matrix products with the layer-0 $Q$ and $K$ weights. No module of the decoder is called.

∎

**Consequences.** Only the weights change, and $w\ge 0$. So Propositions 3, 5 and 6 hold for DIEM-Q exactly as stated for DIEM: Euclidean equivalence, medoid bounds and exact budget. EMQ's allocation analysis (emq_math §8) says centroids concentrate where $w\mu$ is large, i.e. on visual tokens the question's first-layer queries attend to.

### 11.3 Design choices and limitations (not theorems)

- **Content-only, no RoPE.** In the prompt the question follows all 8,748 visual positions. RoPE's distance dependence would add a positional preference among views unrelated to content. Measured: per-view relevance mass 0.077–0.093 against 1/12 = 0.083, and correlation with view index of −0.01 or less in magnitude.
- **Layer 0 is mostly lexical.** The relevance is moderately concentrated: the top 10% of tokens hold 26–27% of the mass, and the maximum is 21–56× the mean. It has no access to the contextual, spatial or situational reasoning of deeper layers.
- **Uses the question.** It must be compared with question-aware methods as well, and it is not comparable as "question-free".
- **The relevance post-processing is inherited, not tuned.** $\eta$, $\sigma$, $\rho$, $\gamma$ are EMQ's existing defaults.

### 11.4 Verification (`results/diemq_check.json`, 2 scenes × 3 questions)

| Check | Result |
|---|---|
| $r$ vs independent fp64 reference (`q_proj`/`k_proj` modules **with** key bias, `repeat_kv`) | max relative error $\le 3.6\times10^{-6}$; also confirms Prop. 7(b) ✔ |
| mean, positivity, finiteness | mean 1.000, min 0.38–0.41, finite ✔ |
| decoder calls during relevance + selection | 0 ✔ |
| exactly $K$ distinct original tokens | 1,225 and 3,499, emitted rows bit-identical to `sc["proj"]` ✔ |
| same question twice | identical selection ✔ |
| different questions, same scene | overlap 59–60% at 14%, 80% at 40% (the question changes the selection) ✔ |
| overlap with DIEM | 56–58% at 14%, 76–77% at 40% |
| pipeline smoke (40 questions) | 40 distinct selections; exactly $K$; relevance 8.4 ms per question; plain DIEM reproduces its full-run answers and selection hashes 40/40 (unchanged) ✔ |
