# EMQ: question-weighted e-means quantization of the multi-view 3D token field

*Working name: EMQ (e-Means Quantization with a scene-amortized question probe).*
*Code: `LLaVA-NeXT/llava/model/emeans.py` (algorithm), `LLaVA-NeXT/llava/model/emq.py` (model-facing pieces), `scripts/emq_lab.py` (paired evaluation harness), `scripts/emq_report.py` (EM / CIDEr / ROUGE-L / McNemar).*

## 0. Summary

EMQ is a training-free method for selecting visual tokens in multi-view 3D question answering. It targets LLaVA-OneVision-7B with 12 posed RGB-D views, giving 12 × 729 = 8,748 visual tokens. For a token budget $K$, EMQ selects $K$ original patch tokens. It has three parts:

1. **Scene-amortized question probe.** The images come before the question in the prompt, and the LLM is causal. So the key-value (KV) states of every visual token do not depend on the question (Proposition 1). EMQ prefills the full scene once per scene. Each question then runs only its own tokens over the cached prefix to layer 20, and reads its attention to every visual token. This costs about 25 ms per question, against about 1 s for a full-sequence probe.
2. **Relevance-weighted objective in a joint geometry–appearance space.** Tokens are embedded as $z_i = [\text{3D position};\ \text{PCA appearance}]$. Each token gets weight $w_i = (\text{coverage prior}) \times (\text{floor} + \text{3D-smoothed relevance})^{\gamma}$. EMQ then minimizes the weighted k-means distortion $\sum_i w_i \min_c \lVert z_i - c\rVert^2$.
3. **e-means optimization with medoid emission.** The objective is optimized with weighted e-means (EMA mini-batch k-means, arXiv 2611.09501), adapted to our regime of about $10^4$ points and $n/k \approx 2$–$10$. Each cluster sends its medoid: an original patch feature placed at its original (view, raster) slot. Nothing is averaged.

**Results.** Measured on ScanQA val (every 4th question, $n=1169$) and SQA3D test (every 3rd question, $n=1173$), paired against CoVeR on identical inputs:

| budget | ScanQA EM: CoVeR → EMQ | SQA3D EM: CoVeR → EMQ |
|---|---|---|
| 2% (175) | 18.31 → **27.37** (+9.1, p<0.001) | 43.48 → **49.19** (+5.7, p<0.001) |
| 5% (437) | 25.06 → **29.26** (+4.2, p<0.001) | 47.57 → **52.00** (+4.4, p<0.001) |
| 9% (787) | 27.29 → **29.85** (+2.6, p=0.004) | 51.32 → 52.43 (+1.1, n.s.) |
| 14–54% | tie (all \|Δ\| ≤ 1.1, n.s.) | tie (all \|Δ\| ≤ 0.8, n.s.) |

In short, EMQ wins clearly at extreme budgets and ties at large ones. On ScanQA, EMQ at 5% of the tokens matches CoVeR at 23–40%. The caveats are in §8: the numbers come from subsets, the probe costs one full-scene prefill per scene, and OpenEQA has not been run.

---

## 1. Setting and notation

- Views $v = 1..V$, with $V=12$. Each view gives a $27\times27$ grid of SigLIP patches, so $N = V\cdot 729$ tokens in total.
- For token $i$:
  - $f_i\in\mathbb R^{1152}$: the SigLIP feature before the projector.
  - $x_i\in\mathbb R^{3584}$: the projector output, which is what the LLM sees.
  - $(v_i, u_i)$: the view and raster index.
  - $p_i\in\mathbb R^3$: the world point.
- Prompt layout used by the official LLaVA-OV evaluation:
  $$[\text{sys} \mid \text{user}]\ \underbrace{X_1\ \texttt{nl}\ X_2\ \texttt{nl} \cdots X_V\ \texttt{nl}}_{\text{visual prefix}}\ \underbrace{\text{question}\ \texttt{<|im\_end|>}\ \texttt{assistant}}_{\text{suffix}}$$
  Here $X_v$ is the kept tokens of view $v$ in raster order, and `nl` is the per-view `image_newline` token.
- Budget $K$: the number of visual patch tokens kept. Newline and text tokens are always kept.
- CoVeR (arXiv 2609.08345) selects $S$ with $|S|=K$ from 3D points only. It keeps one voxel medoid per occupied voxel for 40% of $K$, then fills the rest with farthest-point sampling (FPS). This is a 2-approximation heuristic for the Euclidean k-center objective $\min_S \max_i \min_{j\in S}\lVert p_i-p_j\rVert$. It reads neither the question nor appearance.

## 2. Why this design (observations that drove it)

These are measured in this repo, on ScanQA val at 14% unless noted.

1. **Coverage saturates.** Every question-agnostic selector (CoVeR, p5x, EMQ without relevance) lands within noise of the others at 14–40%. More tokens can even hurt: CoVeR scores 29.09 at 40% and 28.49 at 54%, and the full 8,748-token model scores 29.17.
2. **Question relevance helps exactly where coverage is weakest.** It matters most at low budgets and on object-identity questions ("what is ..."), as the question-type analysis in §7.4 shows.
3. **Averaged (merged) features are fragile.** p5s's merged components are the best on ScanQA at 14%, scoring 30.37. But the merged-pool family loses 4–7 EM on SQA3D, consistent with CoVeR's own finding that pruning beats merging. So **EMQ never averages features**: it emits original patches.
4. **A full-sequence probe is expensive.** It costs about 1 s per question, because 20 LLM layers run over about 8.9k tokens. But in a 3D-QA benchmark one scene serves many questions; ScanQA averages 66 per scene. Causality makes this cost amortizable (Proposition 1).

## 3. Method

### 3.1 Patch geometry

For each view, every pixel with valid depth is back-projected with the intrinsic of the resized and padded frame and the camera pose. Then:

- **Point.** $p_i$ is the mean of the patch's valid-depth pixels. CoVeR averages all pixels, including zero-depth ones, which pulls its points toward the camera centre.
- **Padding.** A patch whose pixels are all constant is a black padding bar from resize-and-pad. Such patches are removed. There are about 1,950 per 12-view scene, roughly 22% of all tokens.
- **Depth holes.** A non-padding patch with under 50% valid depth (glass, screens, registration borders) inherits the 3D position of its nearest valid neighbour on the image grid. This is a 4-neighbour mean, iterated. These patches are real content, about 23% of the non-padding area.

The valid set is $\mathcal V$, with $n = |\mathcal V| \approx 5$–$7$k.

### 3.2 Joint geometry–appearance embedding

$$z_i = \Big[\ \tfrac{p_i - \bar p}{\sigma_p}\ ;\ \sqrt{\lambda}\ \tfrac{U^\top(\hat f_i - \bar{\hat f})}{\sigma_f}\ \Big]\in\mathbb R^{3+r},$$

The terms are:

- $\hat f = f/\lVert f\rVert$, the normalized SigLIP feature.
- $U$: the top $r=64$ principal directions, computed per scene.
- $\sigma_p^2 = \tfrac1n\sum\lVert p_i-\bar p\rVert^2$ and $\sigma_f^2$ (defined the same way on the PCA features): these normalize each block to unit total variance, so $\lambda$ alone balances geometry against appearance. We use $\lambda=1$.

Ablation: using geometry only ($\lambda=0$) costs 2.1 EM (§7.3).

### 3.3 Coverage prior

Voxelize the points with side $\delta = 0.1$ m. Let $n_{v(i)}$ be the number of valid tokens in token $i$'s voxel. Then

$$w^{\text{cov}}_i = \frac{1}{n_{v(i)}}\ \Big/\ \text{mean}.$$

**Lemma 1 (voxel mass equalization).** For every occupied voxel $v$, $\sum_{i\in v} w^{\text{cov}}_i$ is the same constant.

*Proof.* $\sum_{i\in v} 1/n_v = 1$. The global normalization multiplies every voxel's mass by the same factor. ∎

**Consequence.** The weighted objective (§3.5) sees one unit of mass per occupied surface cell, however many views or patches observed that cell. A surface filmed by five views does not get five times the centroids, so multi-view redundancy no longer inflates the allocation.

*Remark.* The lemma fixes mass at voxel granularity. Inside a voxel, duplicated tokens still shift the distribution, so this is not exact duplicate-invariance at sub-voxel scale.

Ablation: without the prior ($w^{\text{cov}}\equiv1$), EM drops by 1.7 (§7.3).

### 3.4 Scene-amortized question probe

Let $h^{(\ell)}_t$ be the hidden state at position $t$ and layer $\ell$ of a decoder-only transformer with causal self-attention. $K^{(\ell)}_t$ and $V^{(\ell)}_t$ are its key and value (with RoPE).

**Proposition 1 (prefix KV invariance).** For a sequence $a_{1:T}$ split into prefix $a_{1:s}$ and suffix $a_{s+1:T}$, every $K^{(\ell)}_t$ and $V^{(\ell)}_t$ with $t\le s$ depends only on $a_{1:t}$. This holds for every layer $\ell$ and every suffix. Moreover, running the suffix alone with the cached prefix KV and position ids $s+1..T$ gives exactly the same suffix hidden states and attention rows as one full forward.

*Proof.* Induction on $\ell$.
- At $\ell=0$, $h^{(0)}_t$ is the embedding of $a_t$.
- Suppose $h^{(\ell)}_t$ depends only on $a_{1:t}$. Then the position-wise maps (RMSNorm, the $Q/K/V$ projections, and RoPE at position $t$) make $K^{(\ell)}_t$ and $V^{(\ell)}_t$ functions of $a_{1:t}$.
- The causal mask restricts the attention output at $t$ to keys and values at positions $\le t$. With the position-wise MLP and the residual, $h^{(\ell+1)}_t$ depends only on $a_{1:t}$.

For the suffix, row $t>s$ of attention in the full forward uses exactly $\{K_j,V_j\}_{j\le t}$. Those with $j\le s$ are the cached ones, and those with $s<j\le t$ are recomputed identically. ∎

In our prompt the visual prefix precedes the question, so its KV cache is **question-independent**. EMQ computes the scene prefix once, at about 1.1 s for the full 8.8k-token sequence. For each question, it runs only the suffix (about 20–60 tokens) through layers $0..L$, with $L=20$. At layer $L$ it reads

$$r_i \;=\; \frac{1}{|\mathcal H|\,|\mathcal Q|}\sum_{h\in\mathcal H}\sum_{q\in\mathcal Q}\operatorname{softmax}_j\!\Big(\tfrac{Q^{(L)}_{h,q}\cdot K^{(L)}_{h,j}}{\sqrt{d_h}}\Big)\Big|_{j=\text{slot}(i)}$$

Here $\mathcal Q$ is the set of suffix positions and $\mathcal H$ the 28 heads; the softmax runs over the prefix and the causal part of the suffix. The cache is then cropped back to the prefix, so the next question reuses it.

**Empirical check.**
- On 30 questions, the cached probe reproduces the official full-sequence qsel answers 28 times. The two differences are not explained. A likely cause is that qsel also counts the last view's newline token as a query, which EMQ's probe does not; floating-point differences are the other candidate.
- Answering from the cache with nothing pruned matches a fresh full prefill on 24 of 24 questions.

**Cost.** The per-scene prefill (1.1 s) is shared by that scene's questions. The per-question probe is $O(L\,|\mathcal Q|\,N\,d)$, about 25 ms. CoVeR needs no LLM pass at all, so both numbers must be reported (§8).

### 3.5 The relevance-weighted objective

**Relevance field.**
1. Take $r_i$ on the valid tokens.
2. Smooth it in 3D: $\tilde r_i = (1-\eta)\, r_i + \eta\,\frac{\sum_{j\in\text{kNN}(i)} g_{ij} r_j}{\sum_j g_{ij}}$, with $g_{ij}=\exp(-\lVert p_i-p_j\rVert^2/2\sigma^2)$, $\eta=0.5$, $\sigma=0.5$ m and $k=32$.
3. Normalize to mean 1.

The smoothing spreads attention from the objects the question names to their 3D neighbourhood. In ScanQA the answer is often a neighbour of what the question mentions: "what is next to the curtains" names the curtains, but the answer is something else.

**Weights:**
$$w_i \;=\; w^{\text{cov}}_i\,(\rho + \tilde r_i)^{\gamma},\qquad \rho = 0.1,\ \gamma = 1.$$

**Objective (weighted k-means):**
$$\min_{C=\{c_1..c_K\}}\ J(C) = \sum_{i\in\mathcal V} w_i\,\min_k \lVert z_i - c_k\rVert^2. \tag{1}$$

The discrete problem we actually want is weighted **k-medoids**: choose $S\subset\mathcal V$ with $|S|=K$ to minimize $J_{\text{med}}(S)=\sum_i w_i\min_{j\in S}\lVert z_i-z_j\rVert^2$. EMQ solves the continuous relaxation (1) and projects each cluster to its medoid (§3.7).

**What the weights do: optimal allocation.** The following is a standard high-resolution quantization result (Gersho 1979; Zador 1982; Graf & Luschgy 2000), with a heuristic derivation.

Let the tokens be samples of density $p$ on a $d$-dimensional set in $z$-space, with weight function $w$. As $K\to\infty$, the optimal centroid density $\lambda(z)$ (centroids per unit volume) for (1) satisfies

$$\lambda(z)\ \propto\ \big(w(z)\,p(z)\big)^{\frac{d}{d+2}}. \tag{2}$$

*Sketch.* A cell around $z$ of volume $1/\lambda(z)$ contributes distortion of about $c_d\, w p\, \lambda^{-1-2/d}$ per unit volume. Minimize $\int w p\,\lambda^{-2/d}\,dz$ subject to $\int\lambda = K$. The Lagrange condition gives $w p\,\lambda^{-1-2/d}=\text{const}$. ∎

Three consequences:
- **Coverage.** With $\gamma=0$ the weight is the coverage prior alone, and $w^{\text{cov}}p$ is roughly uniform over occupied surface cells by Lemma 1. Then $\lambda$ is roughly uniform over the scene surface. This is a *mean-distortion* analogue of CoVeR's k-center coverage, but it is not dominated by outliers, as FPS is by far walls, ceiling corners and depth noise.
- **Relevance with diminishing returns.** With $\gamma>0$, relevant regions get centroid density $\propto(\rho+\tilde r)^{\gamma d/(d+2)}$. Since $d/(d+2)<1$, this is **sub-linear** in relevance. Highly relevant regions get finer resolution, but never the whole budget. Pure top-$K$ is the hard-threshold limit, which is why it saturates and repeats one object as $K$ grows (the qsel report shows no gain from 1,225 to 3,499 tokens).
- **Floor.** The floor $\rho$ keeps a minimum coverage density everywhere, for context and layout.

*Caveat.* Eq. (2) is asymptotic, and our $n/K$ is small (2–30), so it explains the qualitative behaviour rather than predicting exact allocations. The effective dimension $d$ of the token set is unknown: it is about 2 for surfaces, plus the appearance dimensions.

### 3.6 Optimization: weighted e-means

Our variant of e-means keeps EMA statistics per centroid:
- $N_k$: weighted count.
- $S_k$: weighted sum.
- $E_k$: weighted distortion.
- $c_k = S_k/N_k$: the centroid.

For a mini-batch $\mathcal B$ with step $\alpha_t$, write $a(i)$ for the nearest centroid of token $i$:

$$N_k \leftarrow (1-\alpha_t) N_k + \alpha_t \!\!\sum_{i\in\mathcal B, a(i)=k}\!\! w_i,\quad S_k \leftarrow (1-\alpha_t) S_k + \alpha_t \!\!\sum_{a(i)=k}\!\! w_i z_i,\quad E_k \leftarrow (1-\alpha_t)E_k+\alpha_t\!\!\sum_{a(i)=k}\!\! w_i\lVert z_i-c_k\rVert^2,$$

The step follows the paper's cosine schedule, $\alpha_t=\alpha_0\big(\epsilon+(1-\epsilon)\tfrac12(1+\cos\tfrac{\pi t}{M})\big)$ with $\epsilon=0.1$. The batch size $B$ and $\alpha_0$ come from the paper's laws (Eqs. 6–7), with $T=10$ epochs.

Adaptations to the token regime:
- **Weighted statistics**, as above, so each EMA directly estimates the weighted objective (1).
- **Revival by distortion-proportional splitting.** A cluster is dead when $N_k<\tau\,\overline N$, with $\tau=0.1$. Each dead cluster is replaced by splitting a donor drawn with probability $\propto E_k$: the two children sit at $c\pm\delta\,\text{rms}_k\,u$, with $u$ a random direction and $\delta=0.25$. With relevance weights, this moves resolution toward relevant, poorly fitted regions. The paper draws donors $\propto$ count.
- **Initialization**: weighted sampling without replacement (Efraimidis–Spirakis).
- **Finalization**: one weighted Lloyd step (assign, then weighted means), followed by a final assignment.

**Proposition 2 (finalization never increases $J$).** For fixed centroids, the nearest-centroid assignment minimizes $J$ over assignments. For a fixed assignment, $c_k=\sum_{a(i)=k}w_iz_i/\sum_{a(i)=k}w_i$ minimizes $\sum_{a(i)=k}w_i\lVert z_i-c\rVert^2$, a strictly convex quadratic in $c$. ∎

e-means itself carries no convergence guarantee; neither does the paper's. We run a fixed budget of $T=10$ epochs.

**Measured on real scene tokens** (scene0011_00, $n=5243$, $d=67$, weighted SSE, RTX 6000 Ada):

| K | e-means T=10 | Lloyd + k-means++, 20 iterations |
|---|---|---|
| 787 | **0.1939**, 19 ms | 0.2046, 94 ms |
| 1,225 | **0.1405**, 16 ms | 0.1503, 143 ms |
| 2,450 | **0.0650**, 17 ms | 0.0648, 270 ms |

At these budgets e-means reaches lower or equal distortion 5–16× faster. Streaming batches (one view per batch) are worse, at 0.2230 for $K=787$, because views are not i.i.d. batches. Random batches are the default.

### 3.7 Emission: medoids and an exact budget

For each non-empty cluster $k$, the representative is $m_k=\arg\min_{i:a(i)=k}\lVert z_i-c_k\rVert$. If fewer than $K$ clusters are non-empty, the budget is topped up with the tokens of largest $w_i\lVert z_i-c_{a(i)}\rVert^2$. The LLM receives the original projector features $x_{m_k}$ at their original (view, raster) slots, with one newline token per view, in the standard layout.

**Proposition 3 (exact budget).** If $n\ge K$, the output has exactly $K$ distinct tokens.

*Proof.* There is at most one representative per non-empty cluster, so at most $K$ distinct tokens. The top-up adds $K-|\text{reps}|$ further distinct tokens from the $n-|\text{reps}|\ge K-|\text{reps}|$ remaining ones. ∎

**Proposition 4 (medoid projection loses at most a factor 2).** Let $C$ be a clustering in which each $c_k$ is the weighted mean of its cluster. Let $S$ be the set of nearest-member representatives. Then

$$J_{\text{med}}(S)\ \le\ 2\,J(C), \qquad\text{hence}\qquad J_{\text{med}}(S)\ \le\ 2\,\frac{J(C)}{J(C^\star)}\,J_{\text{med}}(S^\star),$$

where $C^\star$ is the optimum of (1) and $S^\star$ the optimum of weighted k-medoids.

*Proof.*
1. For cluster $k$ with total weight $W_k$ and weighted mean $c_k$, the parallel-axis identity gives, for any point $m$: $\sum_{a(i)=k}w_i\lVert z_i-m\rVert^2 = \sum_{a(i)=k}w_i\lVert z_i-c_k\rVert^2 + W_k\lVert c_k-m\rVert^2$.
2. For $m=m_k$: $\lVert c_k-m_k\rVert^2=\min_{a(i)=k}\lVert z_i-c_k\rVert^2\le \frac{1}{W_k}\sum_{a(i)=k}w_i\lVert z_i-c_k\rVert^2$, because a minimum is at most a weighted average.
3. So cluster $k$'s cost with representative $m_k$ is at most twice its k-means cost.
4. Reassigning each token to its *nearest* representative can only lower the cost. Summing over clusters gives the first inequality.
5. Medoids are feasible centroids, so $J(C^\star)\le J_{\text{med}}(S^\star)$, which gives the second. ∎

The guarantee is relative: the discrete solution is within $2\times$ (e-means suboptimality) of the best weighted k-medoids set. In the code, the representatives come from the final reassignment, under which a centroid is the weighted mean of the previous assignment. So the proposition holds exactly for the clustering before that reassignment.

**Why medoids, not means.** At 14% budget on ScanQA, mean emission scores 28.31 against 28.91 for medoids. Merged-feature pools also lose 4–7 EM on SQA3D. The LLM is trained on single projected patches; an average of a heterogeneous cluster is off-distribution.

### 3.8 Algorithm

```text
Per scene (cached; ~1.3 s once):
  F, X   = SigLIP(views), Projector(F)             # (N,1152), (N,3584)
  P, V   = patch geometry (valid-pixel mean, drop padding, fill depth holes)
  Z      = [P/σp ; sqrt(λ) PCA64(F̂)/σf] on V      # joint embedding
  w_cov  = 1 / |voxel_0.1m(i)|                      # Lemma 1
  cache  = LLM prefill of [sys, user, all views + newlines]   # Prop. 1

Per question q, budget K:
  r      = layer-20 attention of q's tokens over cache   (~25 ms)
  r~     = (1-η) r + η · GaussianKNN_3D(r);  r~ /= mean(r~)
  w      = w_cov · (ρ + r~)^γ
  C, a   = weighted e-means(Z, K, w)   (EMA, cosine step, E-split revival, final Lloyd step)
  S      = {argmin_{a(i)=k} ||z_i - c_k||}  topped up to exactly K     # Props. 2–4
  answer = LLM([sys, user, {x_i : i∈S} in (view, raster) order + newlines, q])
```

Default hyperparameters: $\lambda=1$, $r=64$, $\delta_{\text{vox}}=0.1$ m, $L=20$, $\eta=0.5$, $\sigma=0.5$ m, $\rho=0.1$, $\gamma=1$, $T=10$, $\tau=0.1$, split $\delta=0.25$. None was tuned per budget or per dataset.

**Complexity per question.**
- e-means: $O(T\,n\,K\,d)$ distance FLOPs, about 25–100 ms.
- Probe: $O(L\,|q|\,N\,d_{\text{model}})$, about 25 ms.
- Answer: the same as any method at budget $K$.

## 4. Relation to prior work, and what is new

| work | relevance | coverage / diversity | emits | multi-view / 3D |
|---|---|---|---|---|
| CoVeR (2609.08345) | none | k-center on 3D points (voxel + FPS) | original | yes (3D, question-agnostic) |
| QCPruner (2609.19990) | layer-7 keyword anchors | query-weighted facility location on hidden states | original | per-frame video only |
| GMC (2608.02134) | in-decoder attention messages | facility location, plus transport (merge) | merged hidden states | multi-image |
| Bifocal (2610.18399) | word–patch similarity | coverage plus pooled coarse tokens | mixed | no |
| CDPruner (2506.10967) | instruction similarity | conditional DPP | original | no |
| qsel / p5s (this repo) | layer-20 full probe | none / merged components | original / merged | yes |
| **EMQ** | **layer-20 probe, amortized per scene by causal prefix caching** | **weighted k-means on [3D; appearance] with a voxel coverage prior, solved by weighted e-means** | **original (medoid)** | **yes** |

What is new, stated carefully:
1. **Amortizing the question probe through prefix-KV invariance** (Prop. 1) for multi-question 3D scenes. This gives full-scene question relevance for about 25 ms per question.
2. **A 3D-aware relevance-weighted quantization objective.** It combines a voxel-equalized coverage prior (Lemma 1), joint geometry–appearance distortion, and 3D smoothing of relevance. The allocation behaviour follows Eq. (2).
3. **e-means adapted to tokens.** That means weighted EMA statistics, revival by splitting in proportion to distortion, and a medoid projection with a factor-2 guarantee (Prop. 4).

Relevance-weighted coverage in itself is *not* new: QCPruner's query-weighted facility location is the closest 2D analogue. The novelty is in items 1–3 and in the 3D setting.

## 5. Experimental protocol

- **Model and frames:** LLaVA-OneVision-Qwen2-7B. Twelve uniformly sampled frames, resized and padded to 384, at 729 tokens per view.
- **Intrinsic:** the corrected resize-and-pad intrinsic, used for CoVeR too. This slightly favours CoVeR on ScanQA: 29.09 versus 28.86 with the paper's intrinsic.
- **Decoding:** greedy with repetition penalty 1.05, the model's generation config. The custom greedy decoder gives the same answers as HF `generate` on 24 of 24 questions.
- **Data:**
  - ScanQA val, every 4th question: 1,169 questions, 71 scenes.
  - SQA3D test with the official prompt (situation and question with no separator, as in `eval_sqa.py`), every 3rd question: 1,173 questions, 67 scenes.
- **Metrics:** EM@1 (exact string match against any ground truth). For ScanQA also CIDEr (CIDEr-D) and ROUGE-L. Significance is a two-sided exact McNemar test on paired wins and losses.
- **Harness validity:**
  - The harness rebuilds the official token layout. Its CoVeR variant reproduces the official CoVeR answers on 30 of 30 questions at 40%. At 14% it has identical exact-match outcomes on all 1,169 questions (0 wins, 0 losses).
  - Our CIDEr and ROUGE-L code reproduces the CoVeR paper's 85.5 / 43.4 at 40% (85.49 / 43.43).
- **Variants** (names as in the result files):
  - `cover`: CoVeR.
  - `top:pool=full:e=0`: question top-K with the same cached probe, i.e. cached qsel.
  - `wem:pool=full:fill=1`: **EMQ**.
  - `emq0:fill=1`: EMQ without relevance ($\gamma=0$).

## 6. Main results

### 6.1 ScanQA val (1,169 questions): EM / CIDEr / ROUGE-L

| budget | CoVeR | top-K (cached probe) | **EMQ** | EMQ vs CoVeR (wins / losses, p) |
|---|---|---|---|---|
| 175 (2%) | 18.31 / 58.6 / 33.8 | **28.06** / 84.5 / 42.4 | 27.37 / 82.6 / 42.2 | 138 / 32, p<0.001 |
| 437 (5%) | 25.06 / 75.6 / 40.3 | 28.06 / 83.3 / 41.6 | **29.26 / 86.0 / 43.0** | 93 / 44, p<0.001 |
| 787 (9%) | 27.29 / 79.8 / 41.4 | 29.68 / 85.5 / 42.7 | **29.85 / 86.0 / 43.3** | 66 / 36, p=0.004 |
| 1,225 (14%) | 28.66 / 86.6 / 43.5 | 29.85 / 86.4 / 43.2 | 29.77 / 86.0 / 42.9 | 48 / 35, p=0.19 |
| 2,012 (23%) | 29.60 / **89.4** / 44.1 | 30.28 / 86.9 / 43.8 | 29.68 / 86.5 / 43.4 | 32 / 31, p=1.0 |
| 3,499 (40%) | 29.68 / 86.6 / 43.9 | 29.60 / 84.7 / 42.9 | 29.60 / 85.6 / 43.2 | 26 / 27, p=1.0 |
| 4,724 (54%) | 28.49 / 84.5 / 42.2 | 29.08 / 84.2 / 42.7 | 29.26 / 85.2 / 43.0 | 20 / 11, p=0.15 |
| 8,748 (all) | 29.17 / 85.6 / 42.9 | | | |

### 6.2 SQA3D test (1,173 questions): EM

| budget | CoVeR | top-K | **EMQ** | EMQ vs CoVeR (wins / losses, p) |
|---|---|---|---|---|
| 175 (2%) | 43.48 | **50.98** | 49.19 | 135 / 68, p<0.001 |
| 437 (5%) | 47.57 | 51.83 | **52.00** | 103 / 51, p<0.001 |
| 787 (9%) | 51.32 | 51.41 | **52.43** | 65 / 52, p=0.27 |
| 1,225 (14%) | 52.94 | 52.17 | 52.60 | 49 / 53, p=0.77 |
| 2,012 (23%) | 53.37 | 53.37 | 53.37 | 42 / 42, p=1.0 |
| 3,499 (40%) | 52.69 | 53.79 | 53.45 | 31 / 22, p=0.27 |
| 4,724 (54%) | 53.20 | 53.79 | **53.88** | 24 / 16, p=0.27 |

### 6.3 Reading the curves

- **Extreme budgets are where selection matters.** At 2% CoVeR keeps about 15 tokens per view of geometric samples. EMQ spends them where the question looks. That reaches 93.8% of the full-token model on ScanQA (27.37 / 29.17) and 92.2% of CoVeR's best SQA3D score (49.19 / 53.37); the full-token model was not run on SQA3D.
- **Token efficiency.** On ScanQA, EMQ at 5% (29.26) matches CoVeR at 23–40% (29.60–29.68) and the full model (29.17). On SQA3D, EMQ at 5% (52.00) sits between CoVeR at 9% and at 14%.
- **The plateau is shared.** From 14% upward every method is within noise, and on ScanQA CoVeR's CIDEr is higher at 23%. EMQ does not raise the ceiling; it reaches it with far fewer tokens.
- **EMQ versus plain top-K.** Top-K is better at 2% on both benchmarks, where every token should go to relevance. EMQ is better at 5–9% and at 54%, where coverage under diminishing returns (Eq. 2) starts paying.

### 6.4 Time (ScanQA, mean ms per question, shared GPU)

| budget | CoVeR selector | EMQ e-means | EMQ probe | LLM answer (both methods) |
|---|---|---|---|---|
| 437 | 26 | 32 | 26 | ~110–135 |
| 1,225 | 43 | 27 | 24 | ~185 |
| 3,499 | 304 | 81 | 36 | ~510 |
| 4,724 | 412 | 86 | 36 | ~695 |

On top of these, EMQ pays the per-scene full prefill (about 1.1 s, shared by about 66 questions) and vision (about 0.22 s, which CoVeR also needs). CoVeR's FPS loop grows linearly in $K$; EMQ's selector stays roughly flat.

## 7. Ablations and analyses (ScanQA, 14%, 1,169 questions, vs CoVeR 28.66)

### 7.1 Controls: is it just dropping padding?

| variant | EM | net |
|---|---|---|
| random valid (non-padding) tokens | 27.46 | −14 |
| CoVeR on EMQ's cleaned points (no padding) | 27.72 | −11 |
| EMQ without relevance (emq0) | 29.43 | +9 |

Dropping padding does not explain the gain; it slightly hurts CoVeR.

### 7.2 Seed variance

emq0 with seed 0 scores 29.43 and with seed 1 scores 28.83, a 0.6 EM swing from e-means initialization alone. Differences under about 7 net questions at $n\approx1.2$k are within seed noise.

### 7.3 Components of the question-agnostic part (emq0)

| variant | EM |
|---|---|
| full (joint embedding + coverage prior + hole fill) | **29.43** |
| without depth-hole fill | 28.91 |
| geometry only ($\lambda=0$) | 27.37 |
| no coverage prior | 27.72 |
| mean emission instead of medoid | 28.31 |

### 7.4 Relevance part and question types

The probe source matters more than the selection rule:

| relevance source | EM |
|---|---|
| probe over a 2,450-medoid codebook | 29.51–29.68 |
| full-scene probe | 29.77–29.85 |

| question type (n) | CoVeR | emq0 | top-K |
|---|---|---|---|
| what is (368) | 24.2 | 25.0 | **26.4** |
| how many (61) | 42.6 | **54.1** | 50.8 |
| what color (209) | 61.7 | 62.7 | 62.7 |
| where (248) | 8.9 | 8.1 | 9.3 |

Relevance helps identity questions. The deduplicating coverage helps counting, where each instance gets about one token. "Where" answers are free-form phrases, and EM gives every method about 9% on them.

### 7.5 Variants that did not help (kept for honesty)

- **Stronger relevance** ($\gamma=2$ or $4$, lower floor): 28.9–29.4, worse than $\gamma=1$.
- **Hard budget split** (αK by relevance plus the rest by coverage, α ∈ {0.3, 0.5, 0.7}): 29.08 / 29.26 / 29.60, no better than EMQ.
- **Answering from the scene KV cache** (the question attends only to the kept tokens' full-context KV): faster, about 75 ms per answer, but not more accurate. At 9% it scores 29.00 against 29.85 for EMQ, and CoVeR collapses in that regime (13.77 at 2%). The method therefore stays standard input pruning.
- **More views into the same budget** (24 views, 14%): emq0 drops to 27.72 against 29.08 for CoVeR, so the clustering did not turn extra views into accuracy.
- **p5s-style merged pool:** 30.37 on ScanQA at 14% (the best there), but weaker on SQA3D (partial 186-question run: 52.69 against 54.30 for CoVeR). It is not used, because it averages features.

## 8. Limitations and open items

1. **Subsets.** All numbers use every 4th (ScanQA) or 3rd (SQA3D) question. Final tables should use the full splits (4,675 / 3,519 questions), at least at 2/5/9%.
2. **Probe cost model.** EMQ uses the LLM once per scene (a full prefill) and once per question (a 25 ms probe); CoVeR uses neither. For a single question per scene, EMQ's selection costs about 1.1 s, like a full-sequence probe. Report both amortized and single-question costs.
3. **Plateau.** EMQ ties CoVeR from 14% up on both benchmarks. Its contribution is efficiency at low budgets, not a higher ceiling.
4. **SQA3D coverage.** The question-agnostic part alone is significantly worse than CoVeR on SQA3D (−2.7 to −3.2 EM at 2% and 9%). That probably limits EMQ at 9–14% on SQA3D, and it is the main lever for improvement: a more geometric coverage term, or allowing layout tokens.
5. **Top-K at 2%.** Plain cached top-K beats EMQ at 2% on both benchmarks.
6. **OpenEQA not run.** It needs its frames and an LLM judge, neither of which is set up.
7. **One model, one frame-sampling scheme.** Transfer to Qwen2.5-VL, Qwen3-VL and Video-3D-LLM, which CoVeR reports, is untested.
8. **Theory scope.** Props. 1–4 and Lemma 1 are exact. Eq. (2) is asymptotic and heuristic in our small-$n/K$ regime. There is no guarantee linking the distortion objective to answer accuracy.

## 9. Reproduction

```bash
# ScanQA val, every 4th question: CoVeR, cached top-K, EMQ at all budgets
python scripts/emq_lab.py --budgets 175,437,787 --stride 4 --tag s6_lowbud \
  --variants "cover,top:pool=full:e=0,wem:pool=full:fill=1"
python scripts/emq_lab.py --budgets 1225,2012,3499,4724 --stride 4 --tag s8_scanqa_hibud \
  --variants "cover,top:pool=full:e=0,wem:pool=full:fill=1"

# SQA3D test, every 3rd question (official prompt)
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json \
  --budgets 175,437,787,1225,2012,3499,4724 --stride 3 --tag sqa_ladder \
  --variants "cover,top:pool=full:e=0,wem:pool=full:fill=1"

# paired report with EM / CIDEr / ROUGE-L / McNemar against CoVeR at a budget
python scripts/emq_report.py results/emq/s6_lowbud_scanqa.jsonl --ref cover@437
```

Result files used in this report: `results/emq/s1_k1225_scanqa.jsonl`, `s2a_k1225_scanqa.jsonl`, `s2b_k1225_f24_scanqa.jsonl`, `s4_full_k1225_scanqa.jsonl`, `s5_mix_k1225_scanqa.jsonl`, `s6_lowbud_scanqa.jsonl`, `s7_sqa_lowbud_sqa.jsonl`, `s8_scanqa_hibud_scanqa.jsonl`, `s8_sqa_hibud_sqa.jsonl`.

*Note: the official eval path (`scripts/eval_scanqa.py --method emq`, in `llava_qwen.py:_emq_generate`) implements the same pipeline but has not yet been run end to end. All numbers above come from `scripts/emq_lab.py`, whose CoVeR variant matches the official CoVeR runs answer for answer.*
