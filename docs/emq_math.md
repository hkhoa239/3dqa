# EMQ: Mathematical Specification

*EMQ = e-Means Quantization of the multi-view 3D token field, with a scene-amortized question probe.*

This file gives the mathematics of EMQ as it is implemented. Every quantity the method computes is defined here, with its derivation and, where one exists, a proof. It also restates CoVeR's selection rule in the same notation, so the two can be compared as optimization problems. The experimental report (ablations, timing, protocol) is in [emq.md](emq.md).

| Piece | Code |
|---|---|
| Patch geometry, hole filling | `LLaVA-NeXT/llava/model/emq.py` (`patch_geometry`, `fill_holes`); also `scripts/emq_lab.py` (`Lab.load_scene`) |
| Joint embedding, coverage prior, 3D smoothing | `LLaVA-NeXT/llava/model/emeans.py` (`joint_embedding`, `voxel_density_weights`, `diffuse_3d`) |
| Weighted e-means, revival, finalization | `emeans.py` (`e_means`, `_revive`, `batch_law`, `decay_law`) |
| Medoid emission, exact budget | `emeans.py` (`cluster_representatives`, `exact_budget`) |
| Cached question probe | `scripts/emq_lab.py` (`Lab.prefill`, `Lab.probe`) |
| EMQ variant used for the results | `scripts/emq_lab.py`, variant `wem:pool=full:fill=1` |
| CoVeR baseline | `CoVeR.patch` → `llava_arch.py` (`compute_projection`, `patch_word`, `voxel_skeletons`, `voxel_fps_select`, `cover`) |

---

## 0. The results this document explains

The setup is LLaVA-OneVision-Qwen2-7B with $V=12$ views and $N = 12 \times 729 = 8{,}748$ visual tokens. The budget is the number $K$ of patch tokens kept, shown as a percentage of $N$. EMQ numbers are our runs on the full ScanQA val split (4,675 questions), the full SQA3D test split (3,519) and the ScanNet episodes of OpenEQA (1,079 of 1,636). Every other method's numbers are the published results of the CoVeR paper (Bui et al. 2026, Table 2), which use the same model and views.

**ScanQA EM@1 and SQA3D EM@1** (best per budget in bold)

| Budget | ScanQA: DTC | VisPruner | SeGPruner | CoVeR | **EMQ** | SQA3D: VisPruner | SeGPruner | CoVeR | **EMQ** |
|---|---|---|---|---|---|---|---|---|---|
| 9% | 26.1 | 23.4 | 24.5 | 27.1 | **28.5** | 45.7 | 48.4 | 48.6 | **50.1** |
| 14% | 26.7 | 24.8 | 26.4 | 27.9 | **28.7** | 49.0 | 49.7 | **51.2** | 51.0 |
| 23% | 27.7 | 26.9 | 27.7 | 28.5 | **29.0** | 49.5 | 50.6 | **51.7** | 51.6 |
| 40% | 27.7 | 28.0 | 28.2 | **28.9** | **28.9** | 51.0 | 51.5 | **51.7** | **51.7** |
| 54% | 27.8 | 27.7 | 28.5 | 28.7 | **28.9** | 50.9 | **51.7** | **51.7** | **51.7** |
| all 8,748 tokens | 28.2 | | | | | 51.7 | | | |

DTC reports SQA3D only at 9% (48.0).

**OpenEQA LLM-Match** (GPT-4o judge; EMQ on the ScanNet episodes only, the published scores on all episodes)

| Budget | VisPruner | SeGPruner | CoVeR | **EMQ** |
|---|---|---|---|---|
| 8% | 51.5 | 52.5 | 53.0 | **58.2** |
| 17% | 55.9 | 56.0 | 56.8 | **60.1** |
| 26% | 57.1 | 57.5 | 57.7 | **60.3** |
| 43% | 58.4 | 58.0 | 58.6 | **60.4** |
| 56% | 59.1 | 58.9 | 58.9 | **60.1** |
| all tokens | 59.1 | | | |

Two facts that the rest of the document accounts for:

1. **Small budgets.** EMQ's margin is largest where tokens are scarcest: on ScanQA it grows from $+0.2$ EM over CoVeR at 54% (and $0.0$ at 40%, $+0.5$ at 23%, $+0.8$ at 14%) to $+1.4$ at 9%, and on OpenEQA from $+1.2$ at 56% to $+5.2$ at 8%. §8.4 explains why a relevance-weighted objective helps most at small $K$.
2. **Large budgets.** From 23% upward EMQ is ahead of or tied with CoVeR in ScanQA exact match and within 0.1 points on SQA3D, while CoVeR keeps a higher CIDEr. At large $K$ almost every reasonable selector keeps both the relevant objects and broad coverage.

---

## 1. Problem statement

The vision tower produces $N$ patch tokens for one scene. A selector picks a set

$$S \subseteq \{1,\dots,N\},\qquad |S| = K,$$

and the LLM answers the question from the projected features $\{x_i\}_{i\in S}$, placed in the standard layout (§10.5). What we actually want to maximize is answer accuracy, $\Pr[\text{answer}(S, q) \text{ is correct}]$. That has no closed form, so every method optimizes a surrogate:

| Method | Signals used | Surrogate objective | Solver |
|---|---|---|---|
| CoVeR | 3D points $p_i$ only | k-center: $\min_S \max_i \min_{j\in S} \lVert p_i - p_j\rVert$ | voxel skeletons, then farthest-point sampling (FPS) |
| **EMQ** | $p_i$, appearance $f_i$, $r_i$ | weighted k-medoids: $\min_S \sum_i w_i \min_{j\in S}\lVert z_i - z_j\rVert^2$ | weighted e-means, then medoid projection |

EMQ's surrogate spans two extremes. With relevance switched off ($\gamma = 0$) it is a pure coverage objective, a mean-distortion analogue of CoVeR's. As $\gamma \to \infty$ it approaches pure relevance ranking (§8.4).

---

## 2. Notation

| Symbol | Meaning | Value in the experiments |
|---|---|---|
| $V$ | number of views | 12 |
| $G_{\text{p}}$ | patch grid side; patch size in pixels | $27$; $14$ |
| $N$ | total patch tokens, $V \cdot 27^2$ | 8,748 |
| $i$ | token index, with view $v_i$ and raster slot $u_i \in \{0..728\}$ | |
| $f_i \in \mathbb R^{1152}$ | SigLIP feature before the projector | |
| $x_i \in \mathbb R^{3584}$ | projector output (what the LLM sees) | |
| $p_i \in \mathbb R^3$ | 3D world point of the patch (§3) | |
| $\mathcal V$, $n = \lvert\mathcal V\rvert$ | valid tokens: non-padding, with a 3D position | $n \approx 6.8$k (8,748 minus about 1,950 padding) |
| $z_i \in \mathbb R^{3+r}$ | joint embedding (§4) | $r = 64$ |
| $w^{\text{cov}}_i$ | coverage prior (§5) | voxel side $\delta = 0.1$ m |
| $r_i$ | raw question attention (§6) | layer $L = 20$ |
| $\hat r_i$ | smoothed, mean-1 relevance (§7) | $\eta = 0.5$, $\sigma = 0.5$ m, $k_{\text{nn}} = 32$ |
| $w_i$ | final token weight, $w^{\text{cov}}_i(\rho + \hat r_i)^\gamma$ | $\rho = 0.1$, $\gamma = 1$ |
| $C = \{c_1..c_K\}$, $a(i)$ | centroids; assignment of token $i$ | |
| $K$ | token budget | 175 … 4,724 |

---

## 3. Patch geometry

### 3.1 Back-projection

For view $v$, with intrinsic matrix $\mathbf K$ (adjusted for resize-and-pad), camera-to-world pose $\mathbf T_v = [\mathbf R_v \mid \mathbf t_v]$, and depth map $D_v$, pixel $(u, w)$ maps to

$$X_v(u,w) \;=\; \mathbf R_v\, D_v(u,w)\,\mathbf K^{-1}\begin{bmatrix}u\\ w\\ 1\end{bmatrix} + \mathbf t_v \;\in \mathbb R^3 .$$

A pixel with $D_v(u,w) = 0$ (no depth) maps to $X_v = \mathbf t_v$, the camera centre.

### 3.2 Patch point (EMQ)

Let $\Omega_i$ be the $14\times14$ pixels of patch $i$, and $\Omega_i^+ = \{(u,w)\in\Omega_i : D(u,w) > 0\}$ its pixels with valid depth. Write $\phi_i = \lvert\Omega_i^+\rvert / 196$ for the valid fraction. EMQ uses the mean over valid pixels only:

$$p_i \;=\; \frac{1}{\lvert\Omega_i^+\rvert}\sum_{(u,w)\in\Omega_i^+} X_{v_i}(u,w).$$

### 3.3 The CoVeR point, and why EMQ does not use it

CoVeR (`patch_word` in the patch) divides by all 196 pixels, including the ones with zero depth.

**Lemma 0 (depth dilution of the CoVeR point).**

$$p_i^{\text{CoVeR}} \;=\; \phi_i\, p_i + (1-\phi_i)\,\mathbf t_{v_i}.$$

*Proof.* Every pixel without depth back-projects to $\mathbf t_{v_i}$ (§3.1). Hence $\sum_{\Omega_i} X = \lvert\Omega_i^+\rvert\, p_i + (196 - \lvert\Omega_i^+\rvert)\,\mathbf t_{v_i}$. Divide by 196. ∎

So a CoVeR point lies on the segment from the camera centre to the true surface point, at fraction $\phi_i$ of the way. A patch with no valid depth at all sits exactly on the camera centre. Glass, screens and registration borders are therefore placed in empty space, where FPS, which seeks far-away points, is likely to pick them.

### 3.4 Padding and the valid set

Resize-and-pad adds constant black bars. Patch $i$ is padding when its pixel range is zero over every channel:

$$\pi_i = \mathbb 1\Big[\max_{c,(u,w)\in\Omega_i} I_c(u,w) - \min_{c,(u,w)\in\Omega_i} I_c(u,w) < 10^{-6}\Big].$$

A token is *directly valid* when $\phi_i \ge 0.5$, $\pi_i = 0$ and $p_i$ is finite.

**Hole filling** (`fill=1`, used for every EMQ result). A non-padding token that is not directly valid is real content whose depth is missing. Its position is filled by an iterated 4-neighbour mean on its view's $27\times27$ grid. Let $A^{(0)}$ be the set of directly valid tokens. For $t = 1, \dots, 27$:

$$\text{for each non-padding } i \notin A^{(t-1)} \text{ with } \mathcal N_4(i)\cap A^{(t-1)} \ne \varnothing:\qquad p_i \leftarrow \frac{1}{\lvert\mathcal N_4(i)\cap A^{(t-1)}\rvert}\sum_{j\in\mathcal N_4(i)\cap A^{(t-1)}} p_j,$$

and the filled tokens join $A^{(t)}$. The final valid set $\mathcal V$ is the directly valid tokens plus every filled non-padding token. Because the grid is $27\times27$, 27 iterations reach every patch connected to a valid one.

---

## 4. Joint geometry–appearance embedding

For $i \in \mathcal V$:

1. Normalize the feature: $\hat f_i = f_i / \lVert f_i\rVert$.
2. Centre it: $\bar f = \frac1n\sum_{j\in\mathcal V}\hat f_j$.
3. Take the top $r = 64$ principal directions $U \in \mathbb R^{1152\times 64}$ of $\{\hat f_i - \bar f\}$. They come from randomized PCA (`torch.pca_lowrank`, 3 power iterations), computed per scene.
4. Project: $a_i = U^\top(\hat f_i - \bar f) \in \mathbb R^{64}$.
5. Scale each block to unit mean squared norm:

$$\sigma_p^2 = \frac1n\sum_{i}\lVert p_i - \bar p\rVert^2,\qquad \sigma_f^2 = \frac1n\sum_i \lVert a_i\rVert^2,$$

$$\boxed{\,z_i = \Big[\ \frac{p_i - \bar p}{\sigma_p}\ ;\ \sqrt{\lambda}\,\frac{a_i}{\sigma_f}\ \Big] \in \mathbb R^{3+64},\qquad \lambda = 1.\,}$$

**Properties.**

- *Block balance.* Both blocks have mean zero ($a_i$ is a projection of centred vectors). So the total variance is $\frac1n\sum_i \lVert z_i - \bar z\rVert^2 = 1 + \lambda$, with geometry contributing 1 and appearance contributing $\lambda$. With $\lambda = 1$ they have equal say.
- *Distance decomposition.* $\lVert z_i - z_j\rVert^2 = \dfrac{\lVert p_i - p_j\rVert^2}{\sigma_p^2} + \lambda\dfrac{\lVert a_i - a_j\rVert^2}{\sigma_f^2}$. Two tokens are close only when they are close in space **and** look alike. Two different objects touching each other, or one surface photographed from views with very different appearance, stay separable.
- *Geometry only* ($\lambda = 0$). The code then uses $z_i = (p_i - \bar p)/\sigma_p \in \mathbb R^3$. This ablation costs 2.1 EM on ScanQA at 14% ([emq.md §7.3](emq.md)).

---

## 5. Coverage prior

Voxelize the valid points with side $\delta = 0.1$ m, using voxel id $\nu(i) = \lfloor p_i/\delta\rfloor \in \mathbb Z^3$. Let $m_\nu = \lvert\{j \in \mathcal V: \nu(j) = \nu\}\rvert$ and let $G_\delta$ be the number of occupied voxels. The prior is $1/m_{\nu(i)}$, normalized to mean 1. Since $\sum_{i\in\mathcal V} 1/m_{\nu(i)} = \sum_\nu \sum_{i\in\nu} 1/m_\nu = G_\delta$, this has the closed form

$$w^{\text{cov}}_i \;=\; \frac{1/m_{\nu(i)}}{\frac1n\sum_j 1/m_{\nu(j)}} \;=\; \frac{n}{G_\delta\, m_{\nu(i)}} .$$

**Lemma 1 (voxel mass equalization).** Every occupied voxel carries the same total prior mass, $\sum_{i\in\nu} w^{\text{cov}}_i = n / G_\delta$.

*Proof.* $\sum_{i\in\nu} \frac{n}{G_\delta m_\nu} = m_\nu \cdot \frac{n}{G_\delta m_\nu}$. ∎

**Meaning.** Under the prior, the geometric mass is proportional to occupied surface area, at 10 cm resolution, and not to how many patches happened to observe that area. A table seen by five views carries the same mass as one seen by a single view. Without this, a k-means objective would give the five-view table about five times as many centroids. Inside a voxel, duplicates can still shift the distribution, so the invariance holds at voxel scale only. Removing the prior costs 1.7 EM ([emq.md §7.3](emq.md)).

### 5.1 Resolution of the prior: fixed edge vs budget-adaptive edge

Lemma 1 holds for every edge $\delta$; the edge only decides *which* regions are made equal. Two choices are compared:

- **Fixed:** $\delta$ is a constant (0.1 m in EMQ; 0.3 m in the question-free variant).
- **Budget-adaptive:** for budget $K$ and a constant $c > 0$, $\delta^\star(K, c)$ is the edge at which the scene has about $cK$ occupied voxels, $G_{\delta^\star} \approx cK$. It is found by bisection on $[0.02, 5]$ m with tolerance $\pm 5\%$ (the same search CoVeR uses for its voxel skeleton, with $c = 0.4$). The prior is then Lemma 1's $w^{\text{cov}}$ at that edge; nothing else changes.

**Proposition 5 (properties of the occupied-voxel count).** With the grid origin fixed:
(a) $G_{k\delta} \le G_\delta$ for every integer $k \ge 1$.
(b) If $\delta \le \min_{i\ne j}\lVert p_i - p_j\rVert_\infty$, then $G_\delta = n$ and $w^{\text{cov}} \equiv 1$. If all points fall in one voxel, $w^{\text{cov}} \equiv 1$ as well. The prior is a no-op at both extremes and acts only at intermediate edges.

*Proof.* (a) Each voxel of edge $k\delta$ is the disjoint union of $k^3$ voxels of edge $\delta$ with the same origin. So every occupied coarse voxel contains at least one occupied fine voxel, and distinct coarse voxels contain distinct fine ones. (b) If no two points share a voxel, $m_\nu = 1$ for every occupied voxel and $w^{\text{cov}}_i = n/(n \cdot 1) = 1$. If $G = 1$, $m = n$ and $w^{\text{cov}}_i = n/(1\cdot n) = 1$. ∎

$G_\delta$ is not monotone between non-nested edges (grid alignment). So the bisection is justified only if those local increases are smaller than its tolerance, and this is checked on real scenes below.

**Proposition 6 (what a budget can cover).** For any selection $S$ of $K$ tokens, at least $G_\delta - K$ occupied voxels contain no token of $S$. Under the prior, those voxels carry at least a fraction $1 - K/G_\delta$ of the total mass.

*Proof.* $K$ tokens lie in at most $K$ distinct voxels. By Lemma 1 each of the remaining $\ge G_\delta - K$ voxels has mass $n/G_\delta$, out of a total of $n$. ∎

Hence $G_\delta \le K$ is necessary for any selection to give every equal-mass region a representative. Under the adaptive edge, $G = cK$ by construction. So $c \le 1$ is the boundary, and the average per-voxel budget $K/G = 1/c$ is the same for every scene and every budget. With a fixed edge, $K/G$ depends on the scene's size and on $K$.

**Proposition 7 (cross-view duplicates and the grid).** Let two points differ by $\Delta \in \mathbb R^3$, and let the grid offset be uniform on $[0, \delta)^3$. Then
$$P(\text{different voxels}) \;=\; 1 - \prod_{k=1}^{3}\Big(1 - \min\big(1, |\Delta_k|/\delta\big)\Big) \;\le\; \lVert \Delta\rVert_1/\delta .$$

*Proof.* Along axis $k$, the coordinates $x_k$ and $x_k + \Delta_k$ are in different cells iff a grid plane falls between them. For a uniform offset this happens with probability $\min(1, |\Delta_k|/\delta)$. The three offset components are independent, which gives the product. The bound is the union bound. ∎

Tokens of the same surface seen from different views are near-duplicates at offset $\Delta$. Whenever such a pair is split, each half is weighted as its own region. So the bound gives the rate at which view multiplicity leaks past the prior.

**Checks on real scenes** ([check_avox.py](../scripts/check_avox.py), [check_avox_sel.py](../scripts/check_avox_sel.py)). These use ScanNet scenes with a complete mesh on disk; there are 3: scene0011_00, scene0015_00 and scene0019_00. Token positions are computed exactly as in the harness, and the harness and checker positions agree to $10^{-3}$ m. Tokens lie a median 2.6–3.6 cm from the mesh. $\nu(x)$ is the number of views whose depth map sees surface point $x$ (projection plus a depth test within 10 cm).

- **Bisection:** the achieved $G/(cK)$ lies in 0.951–1.047 for $K \in \{787, \dots, 4724\}$ and $c \in \{0.4, 1\}$. The largest local increase of $G_\delta$ on a 2 mm grid of edges is 3.6%, inside the 5% tolerance. Lemma 1 holds to machine precision.
- **Cross-view offset:** the median distance from a token to the nearest token of another view (for surfaces seen twice or more) is 4.0–5.2 cm.
- **Chosen edges at $K = 2012$:** $c = 0.4$ gives 0.31–0.37 m (fixed 0.3 m lies at the lower end); $c = 1$ gives 0.17–0.22 m. At 9% the edges are coarser and at 54% finer, as intended.

| Prior at $K{=}2012$ | edge (m) | $K/G$ | split rate (bound) | multiplicity bias $E_w[\nu]/E_{\text{area}}[\nu]$ | voxels with no kept token | kept-token distance to surface, median |
|---|---|---|---|---|---|---|
| none ($w \equiv 1$) | — | — | — | 1.06 | — | — |
| fixed 0.1 | 0.10 | 0.50 | 0.54 (0.65) | 0.92 | 0.52 | 8.0 cm |
| fixed 0.2 | 0.20 | 1.15 | 0.31 (0.37) | 0.78 | 0.19 | 8.4 cm |
| fixed 0.3 | 0.30 | 2.14 | 0.25 (0.25) | 0.73 | 0.04 | 8.5 cm |
| fixed 0.4 | 0.40 | 3.48 | 0.17 (0.19) | 0.72 | 0.003 | 8.6 cm |
| adaptive $c{=}1$ | 0.19 | 1.01 | 0.34 (0.40) | 0.80 | 0.22 | 8.3 cm |
| adaptive $c{=}0.4$ | 0.34 | 2.59 | 0.21 (0.22) | 0.72 | 0.02 | 8.6 cm |

(Averages over the 3 scenes. The last two columns come from the actual EMQ selection with no relevance, pca_seed 0. Multiplicity bias 1 means token mass follows observed surface area; above 1 it favours surfaces seen by many views.)

**What this does and does not establish.**

- **Proven, and confirmed on the scenes.** The adaptive edge fixes the per-voxel budget at $1/c$ (Prop. 6), and the search hits it within 5%. With $c = 0.4$, 98% of occupied voxels receive a kept token. With $c = 1$, 22% receive none, fewer than the 37% a Poisson allocation would predict.
- **Not supported.** Coarser edges do *not* make the token mass more area-faithful. Raw tokens are already close to area-proportional (bias 1.06), and every prior over-corrects, increasingly with the edge (0.92 at 0.1 m, 0.72 at 0.3–0.4 m). Nor do coarser edges change how well the kept tokens cover the surface (8.0–8.6 cm in every case). These measurements rule out the explanation "a coarse prior removes view multiplicity better" or "covers the surface better".
- **Still to be explained.** The gain of a 0.3 m prior on SQA3D is an empirical result (2,346 held-out SQA3D questions, never used to choose the edge: +30 net vs 0.1 m, McNemar $p = 0.007$; full test set 51.66 vs 50.38), and the measurements above do not identify its mechanism. Whether the adaptive edge matches or improves on the fixed one is tested directly by accuracy on both benchmarks: [TODO: running].

---

## 6. Scene-amortized question probe

### 6.1 Sequence layout

The official LLaVA-OV prompt places all images before the question:

$$\underbrace{t^{(0)}_{1:a}}_{\text{system + user header}}\ \underbrace{X_1\ \texttt{nl}\ X_2\ \texttt{nl}\ \cdots\ X_V\ \texttt{nl}}_{\text{visual block, } V(729+1) \text{ positions}}\ \underbrace{t^{(1)}_{1:m}}_{\text{question, then chat-template tokens}}$$

Here $X_v$ is the 729 tokens of view $v$ in raster order, and $\texttt{nl}$ is the learned `image_newline` embedding. The prefix length is $s = a + V\cdot 730$, and the suffix holds the $m$ question-and-template tokens. In the probe the visual block is complete (all 8,748 patches, `pool=full`).

### 6.2 Prefix invariance

Consider a decoder-only transformer with causal self-attention, position-wise RMSNorm and MLP, and RoPE. Let $h^{(\ell)}_t$ be the hidden state at position $t$ entering layer $\ell$, and $K^{(\ell)}_t, V^{(\ell)}_t$ its key and value.

**Proposition 1 (prefix KV invariance).** Split a sequence $e_{1:T}$ into a prefix $e_{1:s}$ and a suffix $e_{s+1:T}$. Then:

- (a) For every layer $\ell$ and every $t \le s$, the values $h^{(\ell)}_t$, $K^{(\ell)}_t$ and $V^{(\ell)}_t$ depend only on $e_{1:t}$. In particular they do not depend on the suffix.
- (b) Run the suffix alone, at position ids $s+1..T$, attending to the cached prefix keys and values. This gives exactly the same suffix hidden states and attention rows as one full forward over $e_{1:T}$.

*Proof.* (a) By induction on $\ell$. At $\ell = 0$, $h^{(0)}_t = e_t$. Suppose $h^{(\ell)}_t$ depends only on $e_{1:t}$ for all $t$. Then $K^{(\ell)}_t$ and $V^{(\ell)}_t$ are position-wise functions of $h^{(\ell)}_t$: RMSNorm, a linear projection, and RoPE at the fixed position $t$. So they depend only on $e_{1:t}$. The causal mask makes the attention output at $t$ a function of $\{Q_t\} \cup \{K_j, V_j\}_{j\le t}$. The MLP and the residual are position-wise, so $h^{(\ell+1)}_t$ depends only on $e_{1:t}$.

(b) In the full forward, attention row $t > s$ reads $\{K_j, V_j\}_{j \le t}$. The ones with $j \le s$ equal the cached values by (a). The ones with $s < j \le t$ are computed from the same inputs at the same positions in both runs. Again by induction on $\ell$, the suffix states agree layer by layer. ∎

The question comes after the images, so the visual block's KV cache is **question-independent**. EMQ computes it once per scene, a full prefill of about 8.8k tokens taking about 1.1 s. ScanQA has about 66 questions per scene, and they all reuse it. For each question, only the $m \approx 20$–$60$ suffix tokens are run, through layers $0..L$. After each question the cache is cropped back to length $s$.

### 6.3 The relevance signal

The LLM (Qwen2-7B) has 28 layers, $H = 28$ query heads, $H_{\text{kv}} = 4$ key/value heads (grouped-query attention) and head dimension $d_h = 128$. Query head $h$ reads KV head $g(h) = \lfloor h / (H/H_{\text{kv}})\rfloor$. At layer $L = 20$ (0-indexed), the probe takes the attention input, i.e. the hidden states after that layer's input RMSNorm. It forms $Q^{(L)}_{h,q}$ for the suffix rows $q = 1..m$, applies RoPE at position $s + q$, and computes

$$\alpha_{h,q,j} \;=\; \frac{\exp\!\big(\langle Q^{(L)}_{h,q},\, K^{(L)}_{g(h),j}\rangle / \sqrt{d_h}\big)}{\sum_{j' \le s+q}\exp\!\big(\langle Q^{(L)}_{h,q},\, K^{(L)}_{g(h),j'}\rangle / \sqrt{d_h}\big)},\qquad j \le s+q .$$

The relevance of patch token $i$, located at prefix position $\operatorname{slot}(i)$, is the attention averaged over heads and suffix rows:

$$\boxed{\,r_i \;=\; \frac{1}{H\,m}\sum_{h=1}^{H}\sum_{q=1}^{m} \alpha_{h,q,\operatorname{slot}(i)}\,}$$

Newline positions and header positions are computed but discarded.

**Properties.** $r_i \ge 0$. Every row of $\alpha$ sums to 1, so $\sum_{i=1}^N r_i \le 1$; the remainder goes to the header tokens (attention sinks), the newlines and the suffix itself. Only the *relative* sizes of the $r_i$ matter downstream, because §7 renormalizes.

**Exactness.** By Proposition 1(b), $r_i$ equals the attention a full forward would give. Empirically, answering from the cache with nothing pruned matches a fresh prefill on 24 of 24 questions.

**Cost.** One scene prefill, $O(L\,N^2 d)$, shared by the scene's questions. Then per question, $O(L\, m\, N\, d)$, about 25 ms, compared with about 1 s for a full-sequence probe.

---

## 7. Relevance field and token weights

### 7.1 Restriction and 3D smoothing

Keep $r_i$ for $i \in \mathcal V$. Let $\mathrm{kNN}(i)$ be the 32 nearest valid tokens to $p_i$ in 3D, which includes $i$ itself. Define a row-stochastic Gaussian kernel

$$\mathbf P_{ij} = \frac{g_{ij}\,\mathbb 1[j\in\mathrm{kNN}(i)]}{\sum_{j'\in\mathrm{kNN}(i)} g_{ij'}},\qquad g_{ij} = \exp\!\Big(-\frac{\lVert p_i - p_j\rVert^2}{2\sigma^2}\Big),\quad \sigma = 0.5\text{ m}.$$

Mix it with the raw signal and normalize to mean 1:

$$\tilde r = (1-\eta)\, r + \eta\, \mathbf P r,\qquad \hat r_i = \frac{\tilde r_i}{\frac1n\sum_{j\in\mathcal V}\tilde r_j},\qquad \eta = 0.5 .$$

**Properties.**

- $\mathbf P$ is row-stochastic, so it maps a constant field to itself and satisfies $\min_j r_j \le (\mathbf P r)_i \le \max_j r_j$. Smoothing never creates relevance out of nothing; it moves it to 3D neighbours.
- $\mathbf P$ is not doubly stochastic, so the mean is not preserved. That is why the field is renormalized.
- Smoothing uses 3D distance ($p$), not $z$. Relevance spreads from the object a question names to its physical surroundings, whatever they look like. In ScanQA the answer is often such a neighbour: "what is next to the curtains?" names the curtains, but the answer is another object.

### 7.2 Weights

$$\boxed{\,w_i \;=\; w^{\text{cov}}_i\,\big(\rho + \hat r_i\big)^{\gamma},\qquad \rho = 0.1,\ \gamma = 1\,}$$

The weight factorizes into an area term (Lemma 1) and a question term. Because $\hat r$ has mean 1, $\rho$ has a fixed meaning: a token of average relevance gets weight $(1.1)^\gamma$ times its area mass, and a token of zero relevance keeps the fraction $\rho/(\rho+1) \approx 9\%$ of that. The floor guarantees that no surface region loses all its mass, which preserves context and layout. Within one voxel-mass unit, the largest-to-smallest weight ratio is $\big((\rho + \hat r_{\max})/\rho\big)^\gamma$.

---

## 8. The objective

### 8.1 Discrete target: weighted k-medoids

The selection EMQ actually wants is

$$\min_{S\subseteq\mathcal V,\ \lvert S\rvert = K}\ J_{\text{med}}(S) \;=\; \sum_{i\in\mathcal V} w_i\,\min_{j\in S}\lVert z_i - z_j\rVert^2. \tag{1}$$

Every token is represented by its nearest kept token. Representation error is paid in the joint space and weighted by area mass times question relevance. Problem (1) is NP-hard in general.

### 8.2 Continuous relaxation: weighted k-means

$$\min_{C\subset\mathbb R^{3+r},\ \lvert C\rvert = K}\ J(C) \;=\; \sum_{i\in\mathcal V} w_i\,\min_{k}\lVert z_i - c_k\rVert^2. \tag{2}$$

Medoids are feasible centroids, so $J(C^\star) \le J_{\text{med}}(S^\star)$. EMQ solves (2) approximately (§9) and projects back to (1) with a factor-2 loss (Proposition 4, §10).

### 8.3 Comparison with CoVeR's objective

FPS is Gonzalez's greedy algorithm for the Euclidean k-center problem, $\min_S \max_i \min_{j\in S}\lVert p_i - p_j\rVert$. It is a 2-approximation when run unseeded. CoVeR seeds it with voxel skeletons (§11), so the bound is not formally inherited. The structural differences from (1) are:

| | CoVeR (k-center) | EMQ (weighted k-medoids) |
|---|---|---|
| Aggregation | max over tokens | weighted sum over tokens |
| Distance | 3D Euclidean | squared, in joint space $z$ |
| Effect of one outlier | can decide the objective by itself: FPS picks far corners, ceiling points, depth noise, and the camera-centre points of Lemma 0 | contributes $w_i d_i^2$; it gets its own representative only if that lowers the sum more than any other use of the token |
| Question | ignored | enters through $w_i$ |
| Appearance | ignored | enters through $z_i$ |

### 8.4 What the weights do: optimal centroid allocation

The following is the classical high-resolution quantization result (Gersho 1979; Zador 1982; Graf & Luschgy 2000). The derivation is heuristic.

Model the tokens as samples from a density $\mu$ on a set of intrinsic dimension $d$ in $z$-space, with a smooth weight function $w(z)$. Let $\lambda(z)$ be the density of centroids (centroids per unit volume, $\int\lambda = K$). A Voronoi cell at $z$ has volume about $1/\lambda(z)$, and its mean squared radius scales as $\lambda(z)^{-2/d}$. The distortion is therefore

$$J \;\approx\; c_d\int w(z)\,\mu(z)\,\lambda(z)^{-2/d}\,dz .$$

Minimize over $\lambda$ subject to $\int \lambda = K$. The Lagrange stationarity condition is $\frac{2}{d}c_d\, w\mu\,\lambda^{-1-2/d} = \text{const}$, so

$$\boxed{\,\lambda^\star(z) \;\propto\; \big(w(z)\,\mu(z)\big)^{\frac{d}{d+2}}\,} \tag{3}$$

With $w = w^{\text{cov}}(\rho + \hat r)^\gamma$, this gives three consequences:

- **$\gamma = 0$: pure coverage (the `emq0` ablation).** By Lemma 1, $w^{\text{cov}}\mu$ is roughly constant per unit of occupied surface. So $\lambda^\star$ is roughly uniform over the scene surface (and over appearance modes): a mean-distortion version of CoVeR's coverage that outliers cannot dominate.
- **$\gamma > 0$: relevance with diminishing returns.** At fixed area mass, centroid density scales as $(\rho + \hat r)^{\gamma d/(d+2)}$. Since $d/(d+2) < 1$, this is **sub-linear** in relevance. For example, with $d = 2$ (a surface) and $\gamma = 1$, a region 100 times more relevant gets $\sqrt{100} = 10$ times the centroid density, not 100 times. Relevant objects get finer resolution, but the rest of the scene is never starved.
- **$\gamma \to \infty$: pure relevance ranking (informal).** The weights then concentrate on the most relevant tokens. A medoid set that misses a dominant-weight token pays a cost that swamps every other term, so the optimal $S$ takes the highest-weight tokens first, in relevance order. This hard-threshold limit spends the whole budget on relevance and none on coverage, so as $K$ grows it keeps adding near-duplicates of the same object.

This trade-off explains where EMQ gains most: at small $K$, where a coverage-only selector cannot afford tokens on the object the question asks about, the relevance weight moves resolution there while the floor keeps the rest of the scene represented. Raising $\gamma$ to 2 or 4 lowered EM in the ablations (29.43 against 29.77 at 14% on the ScanQA subset), consistent with too little diminishing return.

*Caveat.* Eq. (3) is asymptotic ($K \to \infty$ with $n/K \to \infty$), while here $n/K$ ranges from about 1.4 to 40, and the intrinsic dimension $d$ of the token set (about 2 for the surface, plus the effective appearance dimensions) is unknown. Eq. (3) explains the qualitative behaviour; it does not predict exact allocations.

*Caveat 2: the seeding decides the allocation between separated regions (measured, §9.9).* Lloyd and e-means updates move a centroid only within the region it starts in. EMQ seeds by sampling in proportion to $w$, so between well-separated regions its allocation stays proportional to mass: on two separated squares of equal area and density 4:1 it ends at a 4.0:1 centroid ratio, not the 2:1 of Eq. (3). Eq. (3) is reached only with $D^2$ seeding (§9.9). On real scenes, which are not separated, the measured allocation exponent of EMQ is 0.83–0.84 (§9.9). That matches Eq. (3) for $d \approx 10$, but since $d$ is unknown this agreement is not a test of Eq. (3).

---

## 9. Optimization: weighted e-means

e-means (arXiv 2611.09501) is mini-batch k-means with exponential-moving-average (EMA) statistics, a cosine-annealed step size, revival of dead clusters, and a final assignment pass. EMQ adapts it to weighted data and to the token regime ($n \approx 10^4$, $n/K \approx 1.4$–$40$).

### 9.1 State

Each cluster $k$ carries EMA statistics:

- weighted count $N_k$,
- weighted sum $S_k \in \mathbb R^{3+r}$,
- weighted distortion $E_k$,

and its centroid is the ratio $c_k = S_k / N_k$.

### 9.2 Initialization

The initial centroids are $K$ tokens sampled without replacement with probability proportional to $w$, by the Efraimidis–Spirakis method: draw $u_i \sim \mathcal U(0,1)$, set $\kappa_i = \log(u_i)/w_i$, and take the $K$ largest $\kappa_i$. The state starts at $N_k = 10^{-10}$ and $S_k = N_k\, z_{\text{init}(k)}$. Sampling by $w$ already places more initial centroids in relevant regions.

### 9.3 Batch size and step size

e-means sets the batch size and initial step size from fitted laws (paper Eqs. 6–7):

$$B = 2^{\operatorname{round}\log_2\left(0.035\, K^{0.13}\, n^{0.88}\, T^{0.81}\right)},\qquad \alpha_0 = \min\!\big(1,\ 0.824\,K^{-0.46}\,B^{0.90}\,n^{-0.45}\,T^{-0.11}\big),$$

The step size anneals on a cosine schedule over $M = T\lfloor n/B\rfloor$ steps, with $\epsilon = 0.1$ and $T = 10$ epochs:

$$\alpha_t = \alpha_0\Big(\epsilon + (1-\epsilon)\tfrac12\big(1 + \cos\tfrac{\pi t}{M}\big)\Big),\qquad t = 0, \dots, M-1 .$$

Concrete values for $n = 6{,}800$:

| $K$ | 175 | 437 | 787 | 1,225 | 2,012 | 3,499 | 4,724 |
|---|---|---|---|---|---|---|---|
| $B$ | 1,024 | 1,024 | 1,024 | 1,024 | 1,024 | 2,048 | 2,048 |
| $\alpha_0$ | 0.57 | 0.38 | 0.29 | 0.23 | 0.19 | 0.27 | 0.24 |
| total steps $M$ | 60 | 60 | 60 | 60 | 60 | 30 | 30 |

### 9.4 Mini-batch update

Each epoch draws a random permutation and splits it into batches of size $B$. For a batch $\mathcal B$ at step $t$, assign each token to its nearest current centroid, $a(i) = \arg\min_k\lVert z_i - c_k\rVert^2$, and update every cluster:

$$\begin{aligned}
N_k &\leftarrow (1-\alpha_t)\,N_k + \alpha_t \sum_{i\in\mathcal B,\ a(i)=k} w_i,\\
S_k &\leftarrow (1-\alpha_t)\,S_k + \alpha_t \sum_{i\in\mathcal B,\ a(i)=k} w_i\, z_i,\\
E_k &\leftarrow (1-\alpha_t)\,E_k + \alpha_t \sum_{i\in\mathcal B,\ a(i)=k} w_i\,\lVert z_i - c_k\rVert^2 .
\end{aligned}$$

**What the centroid is.** Write $n_{k,\tau}$ and $s_{k,\tau}$ for the batch mass and batch sum of cluster $k$ at step $\tau$, and $\beta_{t,\tau} = \alpha_\tau\prod_{\tau<\tau'\le t}(1-\alpha_{\tau'})$. Ignoring the negligible initial state, unrolling the recursion gives

$$c_k(t) \;=\; \frac{\sum_{\tau\le t}\beta_{t,\tau}\, s_{k,\tau}}{\sum_{\tau\le t}\beta_{t,\tau}\, n_{k,\tau}} .$$

So $c_k$ is a weighted mean of every token ever assigned to cluster $k$, where each token counts with its weight $w_i$ and older batches are forgotten geometrically. With $B = n$ and $\alpha_t \equiv 1$ the update is exactly one step of weighted Lloyd. With random batches, $\mathbb E[n_{k,\tau}] = \frac{B}{n}\sum_{a(i)=k} w_i$ for a fixed assignment. So $N_k$, $S_k$ and $E_k$ estimate the cluster's weight, weighted sum and weighted distortion up to the common factor $B/n$, and $\sqrt{E_k/N_k}$ estimates the weighted RMS radius of the cluster.

### 9.5 Revival by distortion-proportional splitting

After every step, cluster $k$ is **dead** when $N_k < \tau\,\bar N$, with $\tau = 0.1$ and $\bar N$ the mean of the $N_k$. Each dead cluster $k'$ is paired with a **donor** $k$ drawn without replacement from the live clusters, with probability $\propto E_k$. The donor is split along a random direction $u$ (uniform on the unit sphere):

$$c_{k'} = c_k + \delta\,\varrho_k\,u,\qquad c_k \leftarrow c_k - \delta\,\varrho_k\,u,\qquad \varrho_k = \sqrt{E_k/N_k},\quad \delta = 0.25,$$

$$N_k, N_{k'} \leftarrow N_k/2,\qquad E_k, E_{k'} \leftarrow E_k/4 .$$

**Why sample donors by $E_k$.** A split can lower a cluster's distortion by at most $E_k$, so $E_k$ bounds what a split can gain. With relevance weights, $E_k$ is large exactly where the question puts weight and the current fit is poor. Revival therefore moves resolution toward the question. The e-means paper draws donors in proportion to count, which ignores both.

**Regime remark.** When $K > B$ (here $K \ge 2{,}012$), at most $B$ clusters receive mass in a step. The $N_k$ of the others decay by the factor $(1-\alpha_t)$, so revival fires often and the EMA statistics are noisy. The deterministic finalization below (§9.6) and the medoid projection (§10) make the output well defined in this regime.

### 9.6 Finalization

Starting from $C^{\text{ema}} = \{S_k/N_k\}$, EMQ runs one weighted Lloyd step and then a final assignment:

$$a_0(i) = \arg\min_k\lVert z_i - c^{\text{ema}}_k\rVert^2,\qquad c_k = \frac{\sum_{a_0(i)=k} w_i z_i}{\sum_{a_0(i)=k} w_i}\ \ (\text{kept unchanged if the cluster is empty}),\qquad a(i) = \arg\min_k \lVert z_i - c_k\rVert^2 .$$

**Proposition 2 (finalization never increases the objective).** Write $J(C, a) = \sum_i w_i\lVert z_i - c_{a(i)}\rVert^2$. Then $J(C, a) \le J(C^{\text{ema}}, a_0) = J(C^{\text{ema}})$.

*Proof.* For a fixed assignment $a_0$, the weighted mean minimizes the strictly convex quadratic $c \mapsto \sum_{a_0(i)=k} w_i\lVert z_i - c\rVert^2$. So $J(C, a_0) \le J(C^{\text{ema}}, a_0)$. For fixed centroids $C$, the nearest-centroid assignment minimizes $J(C,\cdot)$, so $J(C, a) \le J(C, a_0)$. ∎

e-means as a whole has no convergence guarantee, and neither does the original paper. EMQ uses a fixed budget of $T = 10$ epochs. On a real scene (scene0011_00, $n = 5{,}243$), it reaches a lower or equal weighted SSE than 20 iterations of Lloyd with k-means++ initialization, 5–16× faster ([emq.md §3.6](emq.md)).

### 9.7 Complexity

Each epoch computes $n$ token-to-centroid distances against $K$ centroids, so selection costs $O\big((T+2)\, n\, K\, (3+r)\big)$ FLOPs, about 25–100 ms on GPU. For comparison, CoVeR's FPS is $O(K\, M)$ with $M \approx N$ points, computed as a sequential loop of about $0.6K$ steps.

### 9.8 Anchored e-means (question-free variant B)

The objective (1) rewards mean distortion. It never forces a token into a region whose mass is small, so plain EMQ has no worst-case coverage guarantee. Anchored e-means adds a small hard-coverage part and leaves the rest of the objective unchanged.

1. **Skeleton.** Take the adaptive edge $\delta^\star = \delta^\star(K, \alpha)$ of §5.1, at which there are $G \approx \alpha K$ occupied voxels. In each occupied voxel $v$, keep its weighted 1-medoid in the joint space,
$$s_v = \arg\min_{s\in v} \sum_{i\in v} w_i\,\lVert z_i - z_s\rVert^2 .$$
Let $S_0 = \{s_v\}$, with $|S_0| = G$.
2. **Anchored optimization.** Run e-means (§9.1–9.6) with $K - G$ free centroids and the $G$ centroids $z_{s_v}$ frozen. Every point is assigned over all $K$ centroids; only the free ones are updated and revived. The free centroids are initialized by sampling in proportion to $w_i\, D(z_i, S_0)^2$, the k-means++ rule continued from $S_0$.
3. **Emission.** Each frozen cluster emits its skeleton token. A skeleton token is at distance 0 from its own frozen centroid, so it is always that cluster's medoid and never a member of a free cluster. Free clusters emit their medoids, and Proposition 3's top-up makes the budget exact.

**Proposition 8 (exact 1-medoid in linear time).** With $W_v = \sum_{i\in v} w_i$ and $\mu_v = W_v^{-1}\sum_{i\in v} w_i z_i$, we have $\sum_{i\in v} w_i\lVert z_i - z_s\rVert^2 = W_v\lVert z_s - \mu_v\rVert^2 + \sum_{i\in v} w_i\lVert z_i - \mu_v\rVert^2$. So $s_v$ is the member of $v$ nearest to $\mu_v$, and the skeleton costs $O(nd)$.

*Proof.* Expand $z_i - z_s = (z_i - \mu_v) + (\mu_v - z_s)$. The cross term $2(\mu_v - z_s)^\top\sum_i w_i (z_i - \mu_v)$ vanishes by the definition of $\mu_v$. ∎

**Proposition 9 (coverage).** Every valid token $i$ satisfies $\min_{s\in S}\lVert p_i - p_s\rVert \le \sqrt3\,\delta^\star$, for any selection $S \supseteq S_0$.

*Proof.* Token $i$ lies in an occupied voxel $v$, which contains $s_v \in S_0 \subseteq S$. Two points of one cube of edge $\delta^\star$ are at most its diagonal $\sqrt3\,\delta^\star$ apart. ∎

**Proposition 10 (distortion sandwich).** Let $J^\star_m$ be the optimal weighted $k$-medoids distortion with $m$ tokens, and let $J^{\text{anc}} = \min_{|C| = K-G} J(S_0 \cup C)$. Then
$$J^\star_K \;\le\; J^{\text{anc}} \;\le\; J^\star_{K-G}.$$

*Proof.* $S_0 \cup C$ is a feasible $K$-set, which gives the left inequality. For any $C$, adding centres can only shrink each point's distance to its nearest centre, so $J(S_0\cup C) \le J(C)$. Minimizing over $C$ gives the right inequality. ∎

By Zador's theorem $J^\star_m \sim \kappa\, m^{-2/d}$, so asymptotically the worst-case price of the skeleton is a factor $(1-\alpha)^{-2/d}$: 1.07–1.14 for $\alpha = 0.4$ and an intrinsic dimension $d = 8$–$16$. Why the price is expected to be small in accuracy too: EMQ's ScanQA accuracy is nearly flat in the budget (28.5 at 9%, 28.7 at 14%, 29.0 at 23%, 28.9 at 40%; Table 2). The idea of one token per voxel is CoVeR's stage 1 (§11). What is new here is freezing it inside the e-means objective, which yields Propositions 9 and 10.

**Unit checks** (synthetic room, $n = 4000$, $K = 900$, $\alpha = 0.4$). These are run before any accuracy experiment.

- **Plain e-means unchanged:** with `fixed=None` the output is bit-identical to the previous implementation.
- **Proposition 8:** the skeleton equals the brute-force 1-medoid in all 358 voxels.
- **Emission:** all skeleton tokens are emitted, the output is exactly $K$ distinct tokens, and the frozen centroids never move.
- **Proposition 10:** the observed distortions are 32,722 for plain e-means with $K$, 32,857 anchored, and 39,058 for plain e-means with $(1-\alpha)K$. Anchoring costs 0.4% of distortion.
- **Proposition 9:** the 3D covering radius is 0.66 m against the bound $\sqrt3\,\delta^\star = 1.18$ m (plain e-means: 0.75 m).

Accuracy: [TODO: queued, ScanQA and SQA3D at 23%, with ablations A, B, A+B].

### 9.9 Flattening the allocation as the budget grows (variant `rp`)

**Motivation (measured).** Above 23%, the selectors that spread tokens more evenly have the higher CIDEr and ROUGE-L on ScanQA. SigLIP relevance with appearance equalization scores 85.2 / 85.4 CIDEr at 40 / 54%, against 83.8 / 84.7 for EMQ. CoVeR's farthest-point sampling scores 86.6 against 85.6 at 40% (1,169-question subset, same pipeline). Exact match does not show the same ordering. The relevance-ranked selector also stops gaining past 14% because its extra tokens are near-duplicates (qsel). This variant makes EMQ's allocation flatter as $K$ grows, and leaves it unchanged up to 23%.

**Objective.** For $r \ge 2$, let
$$J_r(C) \;=\; \sum_{i} w_i\,\min_k \lVert z_i - c_k\rVert^r .$$
$r = 2$ is (2). The high-resolution derivation of §8.4 with cell distortion $\propto \lambda^{-r/d}$ gives
$$\lambda^\star_r(z) \;\propto\; \big(w(z)\,\mu(z)\big)^{\frac{d}{d+r}}. \tag{4}$$
The exponent falls with $r$. At $r = 2$ (4) is Eq. (3); as $r \to \infty$ it is uniform on the support, which is the $k$-center limit, CoVeR's FPS (§8.3). With the coverage prior, $w^{\text{cov}}\mu$ is roughly constant over the surface (Lemma 1), so $r$ acts on what remains: appearance density and relevance. At fixed area mass, centroid density scales as $(\rho + \hat r)^{\gamma d/(d+r)}$, so a larger $r$ also weakens the relevance concentration. This is the intended direction at large $K$, where relevance ranking only adds near-duplicates.

**The seeding decides the allocation (measured).** Updates alone cannot realize (4). On two separated squares of equal area and density 4:1 ($d = 2$, $k = 300$, three seeds), EMQ's $w$-sampling seeding followed by $r$-power updates gives a centroid ratio of 4.01, 3.94, 3.83 and 3.83 at $r = 2, 3, 4, 6$. That is the mass ratio, against 2.00, 1.74, 1.59 and 1.41 from (4). With $D^r$ seeding (below), the ratios become 2.11, 1.97, 1.89 and 1.71: the predicted ordering, with about 60% of the predicted change at this $n/k$. The variant therefore changes the seeding and the objective together.

**The seeding family.** Seed $k$ tokens with probability $\propto w_i D_i^{\,s}$, where $D_i$ is the distance to the nearest seed so far. $s = 0$ is EMQ's $w$-sampling (its allocation is proportional to mass, which is (4) with $r = 0$); $s = 2$ is $k$-means++; $s \to \infty$ is farthest-point sampling, CoVeR's stage 2. One family thus spans EMQ ($s = 0$) and CoVeR's FPS ($s = \infty$). For the objective $\sum D^\ell$, sequential $D^\ell$ seeding satisfies $\mathbb E[\phi^{[\ell]}] \le 2^{\ell+2}(\ln k + 2)\,\phi^{[\ell]}_{\text{OPT}}$ (Arthur & Vassilvitskii 2007, Theorem 5.5; weights act as point multiplicities). EMQ draws the seeds in 16 rounds of about $K/16$ draws without replacement (Efraimidis–Spirakis keys), refreshing $D$ between rounds. The sequential guarantee is not inherited by this batched form. On the squares the batched and sequential allocations agree (2.13, 1.91, 1.82, 1.68 against 2.11, 1.97, 1.89, 1.71), and at $K = 4{,}724$ the batched seeding takes 5–38 ms on GPU against 600 ms sequential.

**Schedule (fixed in advance, not tuned on QA labels).** $s(K) = 0$ for $K \le K_0 = 2{,}012$ (23%), and $s(K) = 4\,(K - K_0)/(K_1 - K_0)$ above, with $K_1 = 4{,}724$ (54%). So $s = 2.19$ at 40% and $s = 4$ at 54%. The objective exponent is $r = \max(2, s)$. The two ends are the budget up to which EMQ is unchanged and the smallest even exponent above $k$-means.

**Updates.** In each mini-batch, token $i$ assigned to cluster $k$ at squared distance $d_i^2$ enters the centroid statistics with weight $w_i\rho_i$, where $\rho_i = (d_i^2/\bar D_B)^{(r-2)/2}$ and $\bar D_B$ is the batch's weighted mean of $d^2$. That factor is a scale that cancels in every centroid ratio formed from one batch. So $c_k = \tilde S_k/\tilde N_k$ with $\tilde N_k$ and $\tilde S_k$ the EMA of $\sum w\rho$ and $\sum w\rho z$. The mass $N_k = $ EMA of $\sum w$ still decides which clusters are dead. The donor score becomes $E_k = $ EMA of $\sum w\rho d^2$, which is proportional to the cluster's $r$-power distortion. Revival splits $\tilde N$ the same way as $N$, so both children start at the split positions.

**Proposition 11 (assignment).** For every $r > 0$ and fixed centroids, the nearest-centroid assignment minimizes $J_r$.

*Proof.* $t \mapsto t^{r/2}$ is increasing on $[0,\infty)$, so $\arg\min_k\lVert z - c_k\rVert^r = \arg\min_k \lVert z - c_k\rVert^2$. ∎

**Proposition 12 (IRLS fixed points are the cluster minimizers).** For one cluster with members $(z_i, w_i)$, let $f(c) = \sum_i w_i\lVert z_i - c\rVert^r$ with $r \ge 2$. Let $T(c) = \sum_i w_i\rho_i(c)\,z_i / \sum_i w_i\rho_i(c)$ with $\rho_i(c) = \lVert z_i - c\rVert^{r-2}$. Then $f$ is convex, and whenever $\sum_i w_i\rho_i(c) > 0$:
$$T(c) = c \iff \nabla f(c) = 0 \iff c \in \arg\min f .$$

*Proof.* $\nabla f(c) = -r\sum_i w_i\rho_i(c)(z_i - c) = -r\big(\sum_i w_i\rho_i(c)\big)\big(T(c) - c\big)$, which gives the first equivalence. $\lVert x\rVert^r = g(\lVert x\rVert)$ with $g(t) = t^r$ convex and nondecreasing on $[0,\infty)$, and a norm is convex, so $f$ is convex. For a convex differentiable function, a stationary point is a global minimizer. If $\sum_i w_i\rho_i(c) = 0$, every member coincides with $c$ (for $r > 2$) and $c$ minimizes $f$ trivially. ∎

**The finalization step.** EMQ's finalization takes the damped step $c' = c + \frac{1}{r-1}\big(T(c) - c\big) = c - \nabla f(c)/\bar H$, with $\bar H = r(r-1)\sum_i w_i\rho_i(c)$. Since $\nabla^2 f(c) = r\sum_i w_i\rho_i\big(I + (r-2)u_iu_i^\top\big) \preceq \bar H\,I$ (with $u_i$ the unit direction of $z_i - c$), this is a gradient step preconditioned by an upper bound on the Hessian at $c$; in one dimension it is Newton's step. With backtracking, the step $c + t(c' - c)$ is accepted only if $f$ does not increase. $t$ is halved up to six times, and if no step is accepted the centroid stays.

**Proposition 13 (monotone finalization).** Let $a_0$ be the nearest assignment to $C$ and $a'$ the nearest assignment to the finalized $C'$. Then $J_r(C', a') \le J_r(C, a_0)$. At $r = 2$ the full step is exact weighted Lloyd ($T(c)$ is the weighted mean, $\frac{1}{r-1} = 1$), so Proposition 2 is the special case.

*Proof.* The acceptance rule gives $f_k(c'_k) \le f_k(c_k)$ for every cluster under $a_0$, so $J_r(C', a_0) \le J_r(C, a_0)$. Proposition 11 gives $J_r(C', a') \le J_r(C', a_0)$. ∎

**Proposition 14 (medoid projection, $r$-power).** With $m_k$ the member nearest $c_k$, $J_{r,\text{med}}(S) \le 2^r J_r(C, a)$.

*Proof.* By convexity of $t \mapsto t^r$, $\lVert z - m\rVert^r \le (\lVert z - c\rVert + \lVert c - m\rVert)^r \le 2^{r-1}(\lVert z - c\rVert^r + \lVert c - m\rVert^r)$. A minimum is at most a weighted average, so $W_k\lVert c_k - m_k\rVert^r \le \sum_{a(i)=k} w_i\lVert z_i - c_k\rVert^r$. Sum over the cluster. ∎

The factor is loose (16 at $r = 4$); it is stated so that the emission step has a guarantee at all.

**Unit checks** (CPU, before any accuracy run).

- **$r = 2$ unchanged:** the output is bit-identical to the previous implementation in 6 of 6 configurations (random and streaming batches, weights, two seeds).
- **Proposition 13:** 0 increases of $J_r$ in 60 finalization steps, for both $r = 3$ and $r = 4$.
- **Proposition 12:** after 300 steps at a fixed assignment, the largest relative gradient $\lVert\nabla f_k\rVert / \sum w d^{r-1}$ is $2.6\cdot10^{-4}$ ($r = 3$) and $2.4\cdot10^{-4}$ ($r = 4$).
- **Allocation:** the numbers above.

**Real-scene checks** (7 scenes, 3 of them with a ScanNet mesh). These use the question-free weights, compare against plain EMQ ($s = 0$) with the same seed, and use no QA labels. The allocation exponent $\alpha$ is the slope of $\log$(distance to the 8th nearest selected token) on $\log$(distance to the $8n/K$-th nearest token), over unselected tokens. $d$ cancels in this slope: $\lambda \propto \mu^\alpha \iff r_{\text{sel}} \propto r_{\text{data}}^{\alpha}$. $\alpha = 1$ is mass-proportional and $\alpha = 0$ is uniform.

| | 40% ($s = 2.19$) | 54% ($s = 4$) |
|---|---|---|
| allocation exponent $\alpha$, EMQ → `rp` | 0.84 → 0.79 (lower in 6/7 scenes) | 0.83 → 0.72 (lower in 7/7) |
| $k$-means distortion $J_2$ of the selection | −0.5% | −8.4% (lower in 7/7) |
| covering radius in $z$ | +3.6% | −5.7% (lower in 5/7) |
| median nearest-selected distance | +0.6% | +2.3% |
| 3D mesh coverage, median / p90 | 6.15 / 12.2 → 6.14 / 12.2 cm | 5.32 / 10.8 → 5.36 / 10.8 cm |
| selection time | 16 → 23 ms | 19 → 23 ms |

The flattening is realized and grows with $s$. 3D coverage is unchanged because the coverage prior already equalizes area. At 54% the $D^4$-seeded selection even has the lower $k$-means distortion, consistent with $k$-means++-type seeding beating random seeding.

Accuracy: [TODO: running, `rp=auto` against seed-0 EMQ at 40% and 54%, full ScanQA and SQA3D].

### 9.10 OT e-means: the equal-mass transport constraint inside the e-means loop (variant `ot`)

CoverPrune (arXiv 2608.13226) selects tokens by optimal transport. Each kept token has fixed mass $1/K$, the original tokens carry a target capacity, and the transport cost combines feature, 3D and time terms. Its solvers are a greedy over semi-relaxed OT problems and, in the Lite version, a Morton-curve partition into $K$ equal-capacity groups followed by a capacity-weighted medoid per group. This section puts the same constraint inside e-means as one mechanism, not as a stage after it.

**Proposition 16 ($k$-means is free-mass OT quantization).** With $\bar w = w/\sum w$ and $\mu_w = \sum_i \bar w_i\delta_{z_i}$,
$$\sum_i \bar w_i\min_k\lVert z_i - c_k\rVert^2 = \min_{b\in\Delta_K} W_2^2\Big(\mu_w,\ \sum_k b_k\delta_{c_k}\Big).$$

*Proof.* For fixed atoms and free masses $b$, any plan's cost is at least $\sum_i \bar w_i\min_k\lVert z_i - c_k\rVert^2$, since each unit of mass at $z_i$ pays at least its nearest-atom cost. The nearest-atom plan, with $b_k$ the mass of cell $k$, attains this value. ∎

So EMQ already solves an OT problem. CoverPrune's objective is the same with the masses fixed at $b_k = 1/K$, here with our squared joint-space cost and the coverage prior $w$ as the capacity of the original tokens:
$$J_{\text{OT}}(C) = W_2^2\Big(\mu_w,\ \tfrac1K\sum_k\delta_{c_k}\Big).$$

**Mechanism.**
- **Prices.** Every centroid carries a price $g_k$. Tokens are assigned to power cells, $a(i) = \arg\min_k \lVert z_i - c_k\rVert^2 - g_k$.
- **Mini-batch step.** In every e-means step:
  1. the batch is assigned with the current prices;
  2. the centroids take the usual EMA step (§9.4) on their power cells;
  3. the prices take one dual-ascent step, $g_k \leftarrow g_k + \alpha_t\,\bar D_B\,(1 - K\,N_k/\textstyle\sum N)$. Here $N_k$ is e-means' own EMA cell mass and $\bar D_B$ the batch's mean squared distance, so the step is scale-free.
- **No revival.** Prices replace revival: a starving cell raises its price until it captures mass.
- **Finalization.** 50 dual-ascent steps on the cached $n\times K$ distance matrix (steps $0.5\,\bar D/\sqrt{t+1}$, best iterate kept), one cell-mean step, and a final power assignment.
- **Cost.** The extra cost per step is $O(K)$ plus one subtraction inside the distance computation. No Sinkhorn matrix is iterated in the loop.

**Proposition 17 (prices give the OT assignment).** For fixed centroids, the dual
$$h(g) = \sum_k \frac{g_k}{K} + \sum_i \bar w_i\min_k\big(\lVert z_i - c_k\rVert^2 - g_k\big)$$
is concave, its supergradient is $1/K - m_k(g)$ with $m_k$ the mass of power cell $k$, and $\max_g h$ equals the balanced OT cost (Kantorovich duality in semi-discrete form; Aurenhammer, Hoffmann & Aronov 1998). At a maximizer every cell has mass $1/K$ up to tokens on cell boundaries, and the power assignment is an optimal plan.

*Proof.* $h$ is a linear function plus a weighted sum of minima of affine functions of $g$, hence concave. A supergradient of $\min_k(\cdot - g_k)$ at $g$ is $-e_{a(i)}$, which gives $1/K - m(g)$. Strong duality is the discrete Kantorovich theorem: the LP $\min\{\langle D, P\rangle : P\mathbf 1 = \bar w,\ P^\top\mathbf 1 = \mathbf 1/K,\ P\ge0\}$ has dual $\max_{f,g}\{\sum\bar w_i f_i + \sum g_k/K : f_i + g_k \le D_{ik}\}$, and eliminating $f_i = \min_k(D_{ik} - g_k)$ gives $h$. ∎

**Proposition 18 (the centroid step).** For a fixed plan, $J_{\text{OT}}$ in $C$ is $\sum_k\sum_{i\in\text{cell}(k)}\bar w_i\lVert z_i - c_k\rVert^2$, which is minimized by the cell means. So e-means' EMA statistics on power cells are the exact block update. A fixed point (centroids equal to cell means, cell masses $1/K$) is a stationary point of $J_{\text{OT}}$: by the envelope theorem, $\partial J_{\text{OT}}/\partial c_k = \tfrac2K(c_k - \text{mean of cell }k)$.

Emission is unchanged: one medoid per cell plus the top-up of Proposition 3. Proposition 4 holds because the centroids are cell means.

**Unit checks** (CPU).
- **`ot=False` unchanged:** bit-identical output in 6 of 6 configurations.
- **Proposition 17:** dual value 3.411410 against the exact LP OT cost 3.411420 ($n = 60$, $K = 6$, `scipy` HiGHS).
- **Allocation on a connected 2D Gaussian:** the exponent $\alpha$ rises from 0.91 (plain) to 0.96.
- **Equal masses with whole tokens on synthetic data** cost +18% / +32% / +74% $k$-means distortion at $n/K$ = 10 / 4 / 1.7. Exact balance would need tokens split between cells.
- **A KL-relaxed version** ($\rho\,\mathrm{KL}(m\Vert b)$ instead of the hard constraint, closed-form price $g_k = -\rho\log(Km_k)$) oscillates with hard assignments (10% duality gap). It is not used.
- **Limitation:** from a deliberately skewed start on separated regions, prices do not restore the balanced allocation, because centroids cannot cross empty space. EMQ's $w$-sampling seeding already starts mass-proportional.

**Real-scene checks** (the 7 scenes of §9.9, question-free weights, plain and OT e-means with the same seed, no QA labels). Cell imbalance is the mean of $\lvert K m_k - 1\rvert$; 0 means every kept token carries $1/K$ of the weighted mass.

| | 9% | 14% | 40% | 54% |
|---|---|---|---|---|
| cell imbalance, plain → OT | 0.39 → 0.06 | 0.42 → 0.09 | 0.43 → 0.22 | 0.44 → 0.32 |
| allocation exponent $\alpha$ | 0.88 → 0.95 | 0.84 → 0.92 | 0.84 → 0.87 | 0.83 → 0.87 |
| $k$-means distortion $J_2$ | +1.2% | +2.2% | −6.7% | −2.9% |
| covering radius in $z$ | +2.9% | +2.8% | +5.2% | +2.4% |
| empty cells before top-up | 0 → 0 | 0 → 0 | 0.2 → 1.3% | 1.8 → 3.2% |
| mesh coverage, median | 12.6 → 12.3 cm | 10.2 → 10.1 cm | 6.15 → 6.08 cm | 5.32 → 5.27 cm |
| selection time | 24 → 30 ms | 26 → 31 ms | 20 → 52 ms | 22 → 70 ms |

Unlike the synthetic data, on real scenes the price of equal masses is small (+1–2% $J_2$ at 9–14%), and at 40–54% the OT solution even has lower $k$-means distortion. Balance is nearly exact at 9–14%. At 40–54% it is partial, because with $n/K$ = 1.7–2.4 whole tokens cannot be split evenly.

Accuracy, measured before the run was stopped:
- **SQA3D, complete (3,519 questions):** 47.12 at 9% and 49.59 at 14%. That is significantly below CoVeR rerun in the same pipeline (−54 and −44 net, $p < 0.01$, on 2,994 shared questions).
- **ScanQA, partial (2,325 questions):** +25 at 9% and +15 at 14% net against the CoVeR rerun, not significant.
- **Plain question-free EMQ:** on 1,173 SQA3D questions at 9%, `ot` matches the older plain run (48.34 against 48.08), so the SQA3D deficit is not caused by `ot`.

The variant is not pursued.

### 9.11 CoVeR-anchored e-means: a covering-radius guarantee for question-free EMQ (variant `afps`)

**Diagnosis (measured, 7 scenes).** At 9% and 14%, question-free EMQ loses to CoVeR on SQA3D. The loss is on questions that name a direction (−39 net, $p = 0.013$, on 2,994 questions at 9%), on direction answers (−18) and on count answers (−17). It is not on object or attribute answers.

The two selections differ in 3D worst-case coverage: the largest distance from a valid token to the nearest kept token is 0.91 m for EMQ against 0.61 m for CoVeR at 9% (0.80 against 0.56 m at 14%). Mesh p90 coverage is 24.2 cm against 20.7 cm. EMQ is more even across views (coefficient of variation of per-view counts 0.14 against 0.32) and slightly better on per-view 2D layout. CoVeR's farthest-point stage closes the large 3D holes that EMQ's mean-distortion objective leaves. Those holes are where instances and directions get lost.

**Rule.** Let $A$ be CoVeR's own geometric selection (voxel skeleton with $\approx 0.4|A|$ voxels, then 3D farthest-point sampling) of $|A| = \operatorname{round}(\alpha K)$ tokens over EMQ's valid-token positions. $A$ is frozen as centroids, and anchored e-means (§9.8) places the remaining $K - |A|$ centroids. Emission keeps every anchor (an anchor is its own frozen cluster's medoid), plus the medoids of the free clusters and the top-up.

**Proposition 19 (coverage inherited).** Let $R(S) = \max_i\min_{s\in S}\lVert p_i - p_s\rVert$ be the 3D covering radius of a selection $S$. Then $R(S_{\text{afps}}) \le R(A)$, the covering radius of CoVeR's selection with $\alpha K$ tokens.

*Proof.* $A \subseteq S_{\text{afps}}$, and adding tokens can only decrease every point's distance to the selection. ∎

Gonzalez's factor-2 guarantee for unseeded FPS is not formally inherited, because CoVeR seeds FPS with voxel skeletons (§8.3). The bound is relative to CoVeR's own $\alpha K$ selection.

**Proposition 10 still applies.** $J^\star_K \le J^{\text{anc}} \le J^\star_{K-|A|}$, since that proof holds for any frozen set.

**Choice of $\alpha$ (label-free, fixed before the accuracy runs).** Take the smallest $\alpha \in \{0.25, 0.5, 0.75\}$ whose 3D tail coverage (mesh p90 and the token-level p90 distance) is within about 5% of CoVeR's at the same $K$. The values below are means over the 7 scenes; mesh p90 uses the 3 scenes that have a mesh.

| 9% (14% in brackets) | largest 3D gap (m) | 3D gap p90 (m) | mesh p90 (m) | $k$-means distortion $J_2$ | per-view CV |
|---|---|---|---|---|---|
| CoVeR | 0.61 (0.56) | 0.189 (0.149) | 0.207 (0.166) | 0.394 (0.311) | 0.32 (0.29) |
| EMQ, question-free | 0.91 (0.80) | 0.215 (0.170) | 0.242 (0.197) | 0.298 (0.230) | 0.14 (0.14) |
| B: voxel anchors, 0.4 (§9.8) | 0.47 (0.38) | 0.205 (0.165) | 0.236 (0.191) | 0.312 (0.242) | 0.18 (0.16) |
| `afps`, $\alpha = 0.25$ | 0.43 (0.35) | 0.208 (0.165) | 0.237 (0.194) | 0.305 (0.237) | 0.17 (0.14) |
| `afps`, $\alpha = 0.5$ | 0.31 (0.24) | 0.194 (0.156) | 0.220 (0.178) | 0.317 (0.246) | 0.20 (0.16) |
| **`afps`, $\alpha = 0.75$** | **0.25 (0.19)** | **0.181 (0.143)** | **0.204 (0.165)** | 0.336 (0.260) | 0.24 (0.21) |

The rule selects $\alpha = 0.75$; $\alpha = 0.5$ misses by 6–7% on mesh p90. At $\alpha = 0.75$ the selection matches or beats CoVeR on every coverage measure, with 15–16% lower $k$-means distortion. Against EMQ it pays +13% distortion for 3D holes 3–4 times smaller. $\alpha = 0.5$ is run alongside to show how accuracy changes with $\alpha$.

Checks:
- exactly $K$ distinct tokens at both budgets and every $\alpha$;
- all anchors kept;
- no scene prefill and probe time ≈ 0 in the smoke test.

CoVeR's selector is not bit-deterministic on GPU: its voxel-skeleton tie-breaking uses scatter operations, so two calls can return different anchors.

Accuracy: none. The run was stopped after a few minutes because the method is a fusion of CoVeR and e-means and its novelty is weak.

### 9.12 Region-tilted e-means: a tilted risk over 3D regions (variant `tilt`)

**Candidates screened on the coverage proxies.** These are question-free, use no QA labels, and were measured on the 7 scenes:
- **Kernel herding** (greedy MMD minimization toward the weighted token measure, Gaussian kernel at the budget's spacing).
- **Density-adaptive maximal Poisson-disk sampling** (variable radius set by the weighted mass within it, exact $K$ by bisection on the radius scale).

Neither has been used for token selection, as far as the survey found. Both fail the proxies: at 9% the largest 3D gap is 1.07 m and 0.99 m against EMQ's 0.91 m and CoVeR's 0.61 m, with higher $k$-means distortion than EMQ. They fill holes in the joint space $z$, not in 3D.

**Objective.** Let the regions $g$ be the 3D voxels at the adaptive edge with about $0.4K$ occupied voxels. Let $\pi_g$ be a region's share of the weight and $D_g(C) = \sum_{i\in g} w_i\min_k\lVert z_i - c_k\rVert^2 / \sum_{i\in g} w_i$ its mean distortion. For $t \ge 0$,
$$J_t(C) = \frac1t\log\sum_g \pi_g\, e^{t D_g(C)}.$$
- **$t \to 0$:** $J_t \to \sum_g \pi_g D_g = J/\sum w$, which is EMQ's objective (2).
- **$t \to \infty$:** $J_t \to \max_g D_g$, so no region of the room is badly represented.
- **Monotone in $t$:** by Jensen's inequality, $\sum_g\pi_g D_g \le J_t \le \max_g D_g$, and $J_t$ is nondecreasing in $t$ (Li, Beirami, Sanjabi & Smith 2021).

**Proposition 20 (gradient = region reweighting).** $\nabla_{c_k} J_t = \sum_g \psi_g\,\pi_g\,\nabla_{c_k} D_g$ with $\psi_g = e^{tD_g}/\sum_h \pi_h e^{tD_h}$. So for fixed $\psi$, the centroid step of $J_t$ is the weighted-mean step of $k$-means with token weights $w_i\,\psi_{g(i)}/W_{g(i)}$ (up to a constant).

*Proof.* Chain rule on $\log\sum_g \pi_g e^{tD_g}$. ∎

EMQ keeps $\psi$ from EMA region statistics (region weight and weighted distortion, updated with e-means' own step $\alpha_t$). It applies $\psi$ to the batch weights in the same loop, with $t = \tau/\bar D$ so that $\tau$ is dimensionless. The extra cost is $O(n)$ per step. With $\tau = 0$ the code path is unchanged (bit-identical, 6 of 6 configurations).

**Proxy check** (7 scenes; 9% / 14% / 40%):

| | largest 3D gap (m) | 3D gap p90 (m) | mesh p90 (m) | $k$-means distortion $J_2$ |
|---|---|---|---|---|
| CoVeR | 0.61 / 0.56 / 0.48 | 0.189 / 0.149 / 0.074 | 0.208 / 0.167 / 0.108 | 0.394 / 0.311 / 0.113 |
| EMQ, question-free | 0.91 / 0.80 / 0.36 | 0.215 / 0.170 / 0.089 | 0.242 / 0.197 / 0.122 | 0.298 / 0.230 / 0.076 |
| `tilt`, $\tau = 1$ | 0.86 / 0.58 / 0.33 | 0.212 / 0.169 / 0.088 | 0.243 / 0.198 / 0.121 | 0.297 / 0.231 / 0.073 |
| **`tilt`, $\tau = 2$** | **0.65 / 0.60 / 0.31** | 0.213 / 0.170 / 0.088 | 0.242 / 0.198 / 0.121 | **0.299 / 0.232 / 0.071** |
| `tilt`, $\tau = 4$ | 0.62 / 0.57 / 0.39 | 0.218 / 0.171 / 0.090 | 0.255 / 0.204 / 0.118 | 0.303 / 0.236 / 0.070 |

The tilt closes the worst 3D holes to about CoVeR's level at essentially no distortion cost; CoVeR's distortion is 30–50% higher. It does not move the bulk tail (p90, mesh p90). With finer regions ($\approx K$) or a stronger tilt, the largest gap reaches CoVeR's (0.60 m at $\tau = 8$) but p90 and $J_2$ get worse.

The diagnostic question is which proxy drives CoVeR's SQA3D advantage on direction and count questions. $\tau = 2$ is the smallest tilt that brings the largest gap within about 7% of CoVeR's at both 9% and 14%.

**Novelty.** Tilted losses (TERM) and tilted $k$-means for individual fairness exist (Zhu et al. 2024). A tilted risk over 3D regions inside the token quantizer is new for token selection.

Accuracy, SQA3D test, complete (3,519 questions), seed 0, paired on the same questions:

| | 9% | 14% |
|---|---|---|
| `tilt=2` | 48.62 | 50.10 |
| against plain question-free EMQ (the `ot` run, which matches the older plain run) | +53 net, $p = 0.002$ (direction questions +27) | +18 net, $p = 0.27$ |
| against CoVeR, our rerun (2,994 questions) | −5 net, $p = 0.81$ | −19 net, $p = 0.23$ |
| against SigLIP + app (uses the question) | −9 net, $p = 0.65$ | −8 net, $p = 0.67$ |
| CoVeR, published (full split, other pipeline) | 48.6 | 51.2 |

Closing the largest 3D holes recovers most of CoVeR's SQA3D advantage at 9%. Plain question-free EMQ was −54 net ($p = 0.004$) against CoVeR there; `tilt` is −5, a tie. At 14% the gap shrinks from −44 ($p = 0.006$) to −19 (not significant). It does not beat CoVeR. ScanQA was not run.

`tilt_geo` (option `tg=1`) measures $D_g$ in 3D only, as the mean squared 3D distance from a region's tokens to their representatives. It targets 3D holes directly. Propositions 20 and 21 hold unchanged.

### 9.13 Auto-balanced two-view e-means (variant `bal`)

$z$ has two blocks, geometry $z^{\text{g}}$ (3 coordinates) and appearance $z^{\text{a}}$ (64 coordinates), each scaled to unit total variance (§4). Plain EMQ minimizes the sum $J_{\text{g}} + J_{\text{a}}$ of the per-block distortions. That sum lets the block that is harder to quantize dominate, and at a given $K$ the appearance block has the larger distortion: $J_{\text{a}}/J_{\text{g}} \approx 10$–$50$ on test data. Following parameter-free auto-weighted multi-view clustering (Nie et al.), `bal` treats the two blocks as two views and minimizes
$$F(C, a) = \sqrt{J_{\text{g}}(C, a)} + \sqrt{J_{\text{a}}(C, a)} .$$

**Proposition 22 (majorize–minimize).** Let $\lambda_b = 1/(2\sqrt{J_b(C^0, a^0)})$ at the current point. Then for any $(C, a)$,
$$F(C, a) \le F(C^0, a^0) + \sum_b \lambda_b\big(J_b(C, a) - J_b(C^0, a^0)\big).$$
So any step that does not increase $G = \sum_b \lambda_b J_b$ does not increase $F$. A $k$-means step in the metric $\sum_b \lambda_b\lVert\cdot\rVert_b^2$ is such a step: the assignment is nearest in that metric, and the centroids are the plain weighted means, because the block weights do not change a block's mean.

*Proof.* $\sqrt{\cdot}$ is concave, so $\sqrt x \le \sqrt{x_0} + (x - x_0)/(2\sqrt{x_0})$. Apply this to each block and sum. ∎

At a fixed point, $\nabla F = \sum_b\lambda_b\nabla J_b$ vanishes, so $(C, a)$ is a stationary point of $F$. The effective weight of appearance relative to geometry is $\lambda_{\text{a}}/\lambda_{\text{g}} = \sqrt{J_{\text{g}}/J_{\text{a}}}$. It is set by the data, with no hand-tuned $\lambda$.

In e-means, $\lambda$ comes from EMA block distortions and is applied in the same loop. Emission takes medoids in the learned metric.

Checks:
- **Proposition 22:** 0 increases of $F(C, a)$ in 30 MM steps (1.166 → 0.881).
- **Objective:** `bal` reaches a lower $F$ than plain e-means (0.888 against 0.948 at $K = 300$; 0.722 against 0.772 at $K = 1200$). It cuts $J_{\text{g}}$ about 5-fold for +15–18% $J_{\text{a}}$.
- **Learned ratio:** $\lambda_{\text{a}}/\lambda_{\text{g}} \approx 0.13$–$0.14$.
- **Default path:** unchanged when `bal` is off (bit-identical).

### 9.14 The 8-perspective study (SQA3D, 14% and 40%)

Each perspective is one hypothesis about what a question-free token set must preserve for 3D QA. All are built on e-means, use no question and no LLM before selection, and use the coverage-prior weights $w$.

| # | perspective | variant | hypothesis | guarantee |
|---|---|---|---|---|
| 1 | robust optimization | `tilt=2` | no 3D region may be badly represented | Prop. 20 (tilted risk) |
| 2 | multi-view learning | `bal=1` | geometry and appearance must be balanced by their own distortions | Prop. 22 (MM) |
| 3 | quantization theory | `rp=4` | flatter, k-center-like allocation | Props. 11–14 |
| 4 | imaging physics | `bv=1` | each region shown from its best view | Prop. 15 |
| 5 | object-centric | `obj=1` | every object-like segment needs representation | Lemma 2 |
| 6 | egocentric / situated | `ego=1` | every direction around the room needs representation | Lemma 2 |
| 7 | graph signal processing | `gsp=1` | cluster on surface-coherent appearance | Prop. 23 |
| 8 | visual saliency | `sal=0.5` | salient patches matter more | Eq. (3) with $w \propto s^{0.5}$ |

**Lemma 2 (group $\sqrt{}$-mass equalization).** For a partition into groups $g$ with area mass $A_g = \sum_{i\in g} w_i$, the weights $w'_i = w_i A_{g(i)}^{-1/2}$ satisfy $\sum_{i\in g} w'_i = \sqrt{A_g}$ exactly, and inside a group they keep Lemma 1's voxel equalization.

*Proof.* $\sum_{i\in g} w_i A_g^{-1/2} = A_g\cdot A_g^{-1/2}$. ∎

The exponent $\tfrac12$ is the geometric mean between area-uniform mass ($A_g$) and group-uniform mass (1), so a tiny segment or sector cannot take the whole budget. Checks: on test data, $\sum_g w'/\sqrt{A_g}$ has max/min ratio 1.000000 for segments and 1.000001 for sectors.

- **`obj` groups:** connected components of the 3D $k$NN graph ($k = 8$). An edge joins two tokens closer than $2\delta$ (0.2 m) and more similar in appearance than the scene's median $k$NN pair. This gives 471–769 segments per scene.
- **`ego` groups:** 16 azimuth sectors around the area centroid, with ScanNet $z$ up.

**Proposition 23 (graph Tikhonov low-pass).** $A' = (I + \alpha L)^{-1}A$ is the unique minimizer of $\lVert X - A\rVert_F^2 + \alpha\,\mathrm{tr}(X^\top LX)$, where $L$ is the combinatorial Laplacian of the symmetrized Gaussian 3D $k$NN graph ($k = 10$, $\sigma$ the median $k$NN distance). In the eigenbasis of $L$ it scales each component by $1/(1 + \alpha\mu)$: appearance is smoothed along surfaces, and edges between surfaces with weak links are kept.

*Proof.* The objective is strictly convex. Its gradient $2(X - A) + 2\alpha LX$ vanishes at $X = (I + \alpha L)^{-1}A$, and $I + \alpha L \succ 0$ because $L \succeq 0$. ∎

$\alpha = 1/\text{median degree}$ (the one-hop smoothing scale). $A'$ is solved by conjugate gradient (relative residual $4$–$7\cdot10^{-6}$ on all 7 scenes), recentred and rescaled to unit total variance. e-means then runs on $[z^{\text{g}}, A']$, and the original patches are emitted.

Checks:
- with $\alpha = 0$, $A' = A$ exactly;
- the Laplacian energy $\mathrm{tr}(A^\top LA)$ drops 4.4-fold on test data.

**Proxy check** (7 scenes, no QA labels; 14% / 40%):

| | largest 3D gap (m) | 3D gap p90 (m) | mesh p90 (m) | $J_2$ | per-view CV |
|---|---|---|---|---|---|
| CoVeR | 0.56 / 0.48 | 0.149 / 0.074 | 0.167 / 0.108 | 0.311 / 0.113 | 0.30 / 0.18 |
| 1 `tilt=2` | 0.57 / 0.35 | 0.170 / 0.089 | 0.200 / 0.121 | 0.231 / 0.071 | 0.16 / 0.13 |
| 2 `bal` | 0.59 / 0.35 | 0.167 / 0.088 | 0.195 / 0.122 | 0.236 / 0.078 | 0.13 / 0.10 |
| 3 `rp=4` | 0.71 / 0.38 | 0.171 / 0.089 | 0.198 / 0.123 | 0.231 / 0.073 | 0.15 / 0.11 |
| 4 `bv` | 0.89 / 0.40 | 0.174 / 0.089 | 0.207 / 0.124 | 0.236 / 0.077 | 0.14 / 0.09 |
| 5 `obj` | **0.46 / 0.25** | 0.205 / 0.095 | 0.237 / 0.123 | 0.280 / 0.080 | 0.36 / 0.23 |
| 6 `ego` | 0.61 / 0.38 | 0.173 / 0.089 | 0.196 / 0.122 | 0.232 / 0.077 | 0.17 / 0.13 |
| 7 `gsp` | 0.82 / 0.34 | **0.160 / 0.084** | **0.188 / 0.118** | 0.245 / 0.079 | 0.14 / 0.11 |
| 8 `sal=0.5` | 0.67 / 0.34 | 0.171 / 0.088 | 0.203 / 0.123 | 0.249 / 0.090 | 0.12 / 0.10 |

Every idea has exactly $K$ distinct tokens, and selection takes 40–85 ms. No idea reaches CoVeR's bulk 3D coverage (p90). `obj` closes holes best and `gsp` has the best bulk coverage among the EMQ variants.

**Accuracy** (SQA3D test, complete, 3,519 questions, seed 0). CoVeR runs in the same job. "Net" is questions gained minus lost against it, with an exact McNemar $p$. "Dir" is the net on questions that name a direction.

| | 14% EM | net vs CoVeR (dir) | 40% EM | net vs CoVeR (dir) |
|---|---|---|---|---|
| CoVeR (same run) | 50.92 | – | 51.38 | – |
| 1 `tilt=2` | 50.18 | −26, $p = 0.11$ (−23) | 50.87 | −18, $p = 0.19$ (−19) |
| 2 `bal` | 49.70 | −43, $p = 0.015$ (−39) | **51.72** | **+12**, $p = 0.39$ (+9) |
| 3 `rp=4` | 49.33 | −56, $p = 0.001$ (−36) | 50.70 | −24, $p = 0.07$ (−23) |
| 4 `bv` | 49.10 | −64, $p < 0.001$ (−39) | 51.24 | −5, $p = 0.74$ (+1) |
| 5 `obj` | 49.96 | −34, $p = 0.045$ (−31) | 51.24 | −5, $p = 0.76$ (−12) |
| 6 `ego` | 49.79 | −40, $p = 0.017$ (−32) | 51.41 | +1, $p = 1.0$ (−1) |
| 7 `gsp` | 49.64 | −45, $p = 0.010$ (−38) | 51.29 | −3, $p = 0.88$ (−6) |
| 8 `sal=0.5` | **51.32** | **+14**, $p = 0.43$ (−7) | 51.26 | −4, $p = 0.81$ (−8) |
| CoVeR published (full split, other pipeline) | 51.2 | | 51.7 | |

At 14%, only saliency (`sal`) is ahead of CoVeR (+14, not significant). Against plain question-free EMQ on the same questions, it gains +61 net ($p < 0.001$); the next best, `tilt`, gains +21. At 40%, `bal` (+12) and `ego` (+1) are ahead and the rest are within −5 of CoVeR, except `tilt` and `rp`. No idea is significantly better than CoVeR at either budget. The best idea depends on the budget: `sal` at 14%, `bal` at 40%.

**ScanQA follow-up (the two budget winners, full val split, 4,675 questions, seed 0, CoVeR in the same job).** EM / CIDEr / ROUGE-L, with EM wins − losses against CoVeR and the exact McNemar $p$:

| | 14% EM / CIDEr / ROUGE-L | net, $p$ | 40% EM / CIDEr / ROUGE-L | net, $p$ |
|---|---|---|---|---|
| CoVeR (same run) | 27.49 / **82.85** / **42.21** | – | **29.09** / 85.49 / **43.43** | – |
| 2 `bal` | 27.21 / 82.40 / 42.18 | −13, $p = 0.51$ | 29.03 / **86.00** / 43.42 | −3, $p = 0.88$ |
| 8 `sal=0.5` | **27.79** / 81.17 / 41.68 | +14, $p = 0.48$ | 28.88 / 84.13 / 42.90 | −10, $p = 0.52$ |
| CoVeR published (other pipeline) | 27.9 / 82.4 / 42.2 | | 28.9 / 85.5 / 43.4 | |

Neither winner carries over. `sal` keeps a non-significant EM lead at 14% but loses CIDEr (−1.7) and ROUGE-L (−0.5); `bal` ties at 40%. Every difference is within noise. Selection costs 233 ms (14%) and 101–103 ms (40%) against CoVeR's 45–52 ms; generation is 10–20 ms shorter.

**Headroom note.** On ScanQA the full 8,748-token model is not above CoVeR: 29.17 against CoVeR's 29.77 (14%) and 29.60 (40%) on the same 1,169-question subset (§2 of emq.md). Any question-free method that only makes the kept set a more faithful stand-in for the full scene is capped near the full model, which CoVeR already matches on ScanQA. The full-token model has not been run on SQA3D.

---

## 10. Emission: from centroids to tokens

### 10.1 Medoid per cluster

For every non-empty cluster $k$, EMQ emits the member closest to its centroid (lowest index on ties):

$$m_k = \arg\min_{i:\ a(i)=k}\lVert z_i - c_k\rVert^2 .$$

### 10.2 Exact budget

Let $R = \{m_k\}$. If $\lvert R\rvert < K$, because some clusters ended empty, the budget is topped up with the tokens not in $R$ that have the largest weighted residual $w_i\lVert z_i - c_{a(i)}\rVert^2$. These are the tokens the current solution represents worst.

**Proposition 3 (exact budget).** If $n \ge K$, EMQ outputs exactly $K$ distinct tokens.

*Proof.* There is one medoid per non-empty cluster, at most $K$, and medoids of different clusters are different tokens. The top-up adds $K - \lvert R\rvert$ further tokens chosen from the $n - \lvert R\rvert \ge K - \lvert R\rvert$ tokens not yet chosen. ∎

### 10.3 The cost of projecting to medoids

**Proposition 4 (medoid projection).** Fix an assignment $a$ and centres $c_1..c_K$. Let $m_k$ be the member of cluster $k$ nearest to $c_k$, and let $S = \{m_k\}$.

- (a) If every $c_k$ is the weighted mean of its cluster under $a$, then $J_{\text{med}}(S) \le 2\,J(C, a)$.
- (b) For arbitrary centres, $J_{\text{med}}(S) \le 4\,J(C, a)$.
- (c) Consequently, in case (a), $J_{\text{med}}(S) \le 2\,\dfrac{J(C,a)}{J(C^\star)}\; J_{\text{med}}(S^\star)$, where $C^\star$ is optimal for (2) and $S^\star$ is optimal for (1).

*Proof.* Let $W_k = \sum_{a(i)=k} w_i$ and $D_k = \sum_{a(i)=k} w_i\lVert z_i - c_k\rVert^2$. A minimum is at most a weighted average, so

$$W_k\lVert c_k - m_k\rVert^2 = W_k \min_{a(i)=k}\lVert z_i - c_k\rVert^2 \le D_k. \tag{*}$$

(a) When $c_k$ is the weighted mean, the parallel-axis identity gives $\sum_{a(i)=k} w_i\lVert z_i - m_k\rVert^2 = D_k + W_k\lVert c_k - m_k\rVert^2 \le 2D_k$, by $(*)$.

(b) In general, $\lVert z - m\rVert^2 \le 2\lVert z - c\rVert^2 + 2\lVert c - m\rVert^2$. Summing over the cluster and applying $(*)$ gives $\sum_{a(i)=k} w_i\lVert z_i - m_k\rVert^2 \le 2D_k + 2D_k = 4D_k$.

In both cases, each token's cost to its *nearest* element of $S$ is at most its cost to its own cluster's medoid. Summing over clusters gives the bound on $J_{\text{med}}(S)$. Extra top-up tokens only add candidate representatives, so they can only lower $J_{\text{med}}$.

(c) Medoids are feasible centroids, so $J(C^\star) \le J_{\text{med}}(S^\star)$. Combine this with (a). ∎

In the code, medoids are chosen under the final assignment $a$, while the centroids are the weighted means of the previous assignment $a_0$ (§9.6). So (b) applies to the code exactly. (a) applies to the pair $(C, a_0)$, and by Proposition 2 the reassignment $a$ can only lower $J$.

**Why medoids and not means.** Emitting the cluster-mean feature would be optimal for (2), but the LLM was trained on single projected patches. The average of a heterogeneous cluster is off-distribution. Measured at 14% on the ScanQA subset, mean emission scores 28.31 and medoid emission 28.91; the CoVeR paper also reports that merged features lose to pruning. **EMQ never averages features**: every emitted $x_{m_k}$ is an original patch.

### 10.4 The full EMQ pipeline in one formula

$$S_{\text{EMQ}}(q) \;=\; \operatorname{TopUp}_K\Big(\operatorname{Medoid}\big(\,\text{e-means}_K\big(\{z_i\},\ \{w^{\text{cov}}_i(\rho + \hat r_i(q))^\gamma\}\big)\big)\Big).$$

Only $\hat r(q)$ depends on the question. The geometry, $z$, $w^{\text{cov}}$ and the prefix KV cache are computed once per scene.

### 10.5 Layout of the answer pass

The LLM receives, for each view $v$ in order, the kept tokens of $v$ in raster order followed by one $\texttt{nl}$ token, between the unchanged header and suffix. Position ids are consecutive. This is the official LLaVA-OneVision layout, so a selector only changes the set $S$.

### 10.6 Best-view emission (variant `bv`)

A cluster's medoid (§10.1) is chosen in $z$ alone, and ignores how well the member's view samples its surface. When a cluster contains patches from several views, or patches of one view at different depths and angles, the plain medoid can be a distant, grazing or boundary patch. This variant keeps the clustering and changes only which member is emitted. It is inspired by the within-voxel view selection of Geo3DPruner (CVPR 2026) and the view-quality finding of cdViews (ICML 2025).

**View quality.** Let $P(u, v)$ be the grid of patch centres of one view, from the *measured* depth. The patch footprint is $A_i = \lVert\partial_u P \times \partial_v P\rVert$, using central differences on the grid (one-sided at the border or next to an invalid patch). Set $q_i = 1/A_i$, the number of patches per m² with which the view samples the surface.

For a pinhole camera with patch pitch $s$, focal length $f$, depth $z$, off-axis angle $\varphi$ and incidence angle $\theta$:
$$A = \frac{s^2 z^2\cos\varphi}{f^2\cos\theta}.$$
A patch subtends the solid angle $s^2\cos^3\varphi/f^2$ at ray length $z/\cos\varphi$, and the surface is inclined by $\theta$ to the ray. So $q$ rewards near, frontal views. At a depth discontinuity the finite difference spans the gap, $A$ is large and the mixed patch is penalized.

Checks on synthetic planes:
- frontal plane: $A = a^2$ exactly;
- plane tilted by 60°: $A = 2a^2 = a^2/\cos 60°$;
- a depth step gives 10 times the interior $A$ at the edge;
- an invalid patch gives undefined quality.

Hole-filled patches (§3.4) copy a neighbour's position, so their footprint is an artefact. On the first real-scene run they had $A \approx 0$, and therefore the largest $q$, in 4 of 7 scenes. They now get the lowest quality, as do patches with no valid neighbour in $u$ or $v$. Measured $\log q$ is clipped to the scene's [5%, 95%] quantiles $[\ell_{\text{lo}}, \ell_{\text{hi}}]$, and $\Delta = \ell_{\text{hi}} - \ell_{\text{lo}}$ (2.7–3.4 on 7 scenes, a factor of 15–30 in sampling density).

**Rule.**
$$m'_k = \arg\min_{i:\,a(i)=k}\Big[\lVert z_i - c_k\rVert^2 - \eta\, s_k \log q_i\Big],\qquad s_k = \frac{\sum_{a(i)=k} w_i\lVert z_i - c_k\rVert^2}{\sum_{a(i)=k} w_i},\qquad \eta = \frac{1}{\Delta}.$$
$\eta = 0$ is the plain medoid. With $\eta = 1/\Delta$, going from the worst to the best view quality is worth exactly one mean squared radius of the cluster. This is scale-free and fixed without QA labels.

**Proposition 15 (bounded detour).** $\lVert z_{m'_k} - c_k\rVert^2 \le \lVert z_{m_k} - c_k\rVert^2 + \eta\, s_k\Delta \le (1 + \eta\Delta)\, s_k = 2 s_k$. Consequently, Proposition 4 holds with factor $2 + \eta\Delta = 3$ in case (a) and $2 + 2(1 + \eta\Delta) = 6$ in case (b).

*Proof.* Optimality of $m'$ against $m$ gives $\lVert z_{m'} - c\rVert^2 - \eta s\log q_{m'} \le \lVert z_m - c\rVert^2 - \eta s\log q_m$. So $\lVert z_{m'} - c\rVert^2 \le \lVert z_m - c\rVert^2 + \eta s(\log q_{m'} - \log q_m) \le \lVert z_m - c\rVert^2 + \eta s\Delta$. A minimum is at most the weighted mean, so $\lVert z_m - c\rVert^2 \le s$. For (a), the parallel-axis identity gives $\sum w\lVert z - m'\rVert^2 = D_k + W_k\lVert c - m'\rVert^2 \le D_k + (1 + \eta\Delta)W_k s_k = (2 + \eta\Delta) D_k$, since $W_k s_k = D_k$. For (b), $\lVert z - m'\rVert^2 \le 2\lVert z - c\rVert^2 + 2\lVert c - m'\rVert^2$, which sums to $2D_k + 2(1 + \eta\Delta)D_k$. ∎

**Real-scene checks** (same 7 scenes and weights as §9.9; one clustering is shared, so only the emission differs).

| | 40% | 54% |
|---|---|---|
| non-singleton clusters with members from more than one view | 35% (20–52%) | 30% (17–47%) |
| representatives changed | 8.1% (5.8–10.7%) | 4.4% (3.4–6.0%) |
| changed representatives that switch view | 28% | 26% |
| mean gain in $\log q$ of changed representatives | +0.81 (×2.2 sampling density) | +0.77 (×2.2) |
| largest $\lVert z_{m'} - c\rVert^2 / s_k$ (bound 2) | 1.54 | 1.57 |
| $k$-means distortion $J_2$ | +1.0% | +0.8% |
| 3D mesh coverage, median / p90 | unchanged (6.14 / 12.4 cm) | unchanged (5.32 / 10.8 cm) |

The cross-view overlap of 12 uniform views is larger than the earlier estimate of one other view per surface point. About a third of the clusters span views, but only 4–8% of representatives change. So the variant can move accuracy by at most a small amount, and its cost in distortion is about 1%.

Accuracy: [TODO: running, `bv=1` against seed-0 EMQ at 40% and 54%, full ScanQA and SQA3D].

---

## 11. CoVeR in the same notation

This section restates CoVeR's selection rule from its code (`CoVeR.patch`), for comparison with EMQ's objective. All CoVeR numbers in this document are the published ones (§0).


1. **Points.** $p^{\text{CoVeR}}_i$ (Lemma 0). A point is kept if it is finite and $\lVert p^{\text{CoVeR}}_i\rVert_1 > 10^{-6}$. Padding is *not* removed. Call the kept set $\mathcal M$, with $M = \lvert\mathcal M\rvert$.
2. **Voxel size by bisection.** Target $G^\circ = \max(1, \lfloor 0.4K\rfloor)$ occupied voxels. Bisect $\delta \in [0.02, 5]$ m for at most 16 iterations, stopping when $G(\delta) \in [0.95, 1.05]\,G^\circ$.
3. **Skeletons.** In each voxel, take the token nearest to the *leave-one-out* centroid of the others, $\bar p_{-i} = (\Sigma_\nu - p_i)/(m_\nu - 1)$, where $\Sigma_\nu$ is the voxel's point sum. This is the same as the token nearest to the voxel centroid $\bar p_\nu$, because

$$p_i - \bar p_{-i} = \frac{(m_\nu - 1)p_i - m_\nu\bar p_\nu + p_i}{m_\nu - 1} = \frac{m_\nu}{m_\nu - 1}\,(p_i - \bar p_\nu),$$

   and the factor $m_\nu/(m_\nu - 1)$ is the same for every token of the voxel.
4. **FPS.** Starting from the skeleton set $S_0$ of size $G$, add $K - G$ points one at a time: $s_{t+1} = \arg\max_{i\in\mathcal M\setminus S_t}\ \min_{j\in S_t}\lVert p_i - p_j\rVert$.

**What this means at small budgets.** At small $K$, CoVeR places every token by geometry alone (about 40% voxel skeletons, 60% FPS points), and FPS favours extremes: far walls, ceiling corners, depth noise, and the camera-centre points from Lemma 0. In EMQ's terms CoVeR has $\gamma = 0$, so it cannot concentrate on the object the question asks about, while EMQ puts centroid density $\propto (\rho + \hat r)^{\gamma d/(d+2)}$ there. This is consistent with EMQ's margin over the published CoVeR results growing as the budget shrinks (§0).

---

## 12. Evaluation mathematics

**Exact match.** For a predicted answer $\hat y$ and ground-truth set $\mathcal G$, $\ \mathrm{EM} = \mathbb 1\big[\operatorname{lower}(\hat y) \in \{\operatorname{lower}(g) : g\in\mathcal G\}\big]$. The table reports the mean over questions, $\times 100$.

**LLM-Match (OpenEQA).** A judge model (GPT-4o, with OpenEQA's official prompt) grades each answer against the reference with an integer $\sigma \in \{1,\dots,5\}$; the score is $\frac{1}{n}\sum_q 100\,(\operatorname{clip}(\sigma_q,1,5)-1)/4$.

**Avg. and Rel. (published convention).** Avg. is the mean over the three benchmarks, with ScanQA counted once as the mean of EM, CIDEr and ROUGE-L. Rel. is the mean over benchmarks of the ratio to the all-token model, with ScanQA's ratio the mean of its three metric ratios. These definitions reproduce the published columns.

---

## 13. Hyperparameters

All hyperparameters are fixed across budgets and datasets; none was tuned per budget or per dataset.

| Symbol | Value | Role | Where |
|---|---|---|---|
| valid-depth fraction | 0.5 | a patch is directly valid if $\phi_i \ge 0.5$ | `--valid_frac` |
| hole fill | on | `fill=1` | variant option |
| $r$ | 64 | PCA rank of the appearance block | `--rank` |
| $\lambda$ | 1 | appearance weight in $z$ | `--lam` |
| $\delta$ | 0.10 m | coverage-prior voxel side | `--voxel` |
| $L$ | 20 | probe layer (0-indexed, of 28) | `--layer` |
| query rows | all suffix tokens | rows averaged in $r_i$ | `--query all` |
| $\eta,\ \sigma,\ k_{\text{nn}}$ | 0.5, 0.5 m, 32 | 3D smoothing of relevance | `--eta`, `--sigma`, `diffuse_3d` |
| $\rho,\ \gamma$ | 0.1, 1 | floor and exponent of the weight | `--floor`, `--gamma` |
| $T$ | 10 | e-means epochs | `--T` |
| $B,\ \alpha_0$ | from the laws in §9.3 | batch size, initial step | `batch_law`, `decay_law` |
| $\epsilon$ | 0.1 | final step fraction of the cosine schedule | `e_means(eps)` |
| $\tau$ | 0.1 | dead-cluster threshold | `e_means(tau)` |
| split $\delta$ | 0.25 | child offset in RMS radii | `e_means(split_delta)` |
| final Lloyd steps | 1 | finalization | `e_means(final_lloyd)` |
| seed | 0 | initialization and batches | `quantize(seed)` |
| $s(K)$ (variant `rp` only) | 0 up to 23%, then $4(K - 2012)/2712$ | seeding exponent; objective $r = \max(2, s)$ | `rp_schedule`, `dpow_seed(rounds=16)` |
| $\eta$ (variant `bv` only) | $1/\Delta$ | best-view penalty | `Lab.log_quality`, `cluster_representatives(bonus)` |

---

## 14. What is proved and what is not

| Statement | Status |
|---|---|
| Lemma 0 (CoVeR depth dilution) | exact, from the code |
| Lemma 1 (voxel mass equalization) | exact |
| Proposition 1 (prefix KV invariance; cached probe = full probe) | exact for causal decoder-only transformers; checked on 24 of 24 questions |
| Proposition 2 (finalization never increases $J$) | exact |
| Proposition 3 (exactly $K$ distinct tokens) | exact for $n \ge K$ |
| Proposition 4 (medoid projection, factor 2 with means, factor 4 in general) | exact; relative to how well e-means solves (2) |
| Leave-one-out skeleton = nearest-to-centroid | exact |
| Eq. (3) (allocation law) | asymptotic and heuristic in this small-$n/K$ regime; qualitative only; between separated regions the allocation follows the seeding (§9.9) |
| Eq. (4) ($r$-power allocation) | as Eq. (3); direction and ordering confirmed with $D^r$ seeding, about 60% of the predicted change |
| Propositions 11–13 (assignment, IRLS fixed points, monotone finalization) | exact |
| Proposition 14 ($r$-power medoid projection, factor $2^r$) | exact, loose |
| Batched $D^s$ seeding | sequential guarantee (A&V Thm 5.5) not inherited; matches sequential on test data |
| Proposition 15 (best-view detour, factors 3 / 6) | exact |
| Propositions 16–18 ($k$-means = free-mass OT; prices give the OT assignment; cell-mean step) | exact; the joint loop has no global convergence guarantee (like e-means) |
| $q = 1/A$ as view quality | exact as sampling density; its link to accuracy is a hypothesis |
| $\gamma\to\infty$ gives pure relevance ranking | informal |
| e-means convergence | none (fixed epoch budget) |
| Any link from distortion (1) to answer accuracy | none; supported only empirically (§0) |

---

## References

- Gersho, A. (1979). Asymptotically optimal block quantization. *IEEE Trans. Information Theory* 25(4).
- Zador, P. (1982). Asymptotic quantization error of continuous signals and the quantization dimension. *IEEE Trans. Information Theory* 28(2).
- Graf, S. & Luschgy, H. (2000). *Foundations of Quantization for Probability Distributions*. Springer LNM 1730.
- Gonzalez, T. (1985). Clustering to minimize the maximum intercluster distance. *Theoretical Computer Science* 38.
- Arthur, D. & Vassilvitskii, S. (2007). k-means++: The advantages of careful seeding. *SODA* (Theorem 5.5: $D^\ell$ seeding).
- Wang, F. et al. (2025). 3D Question Answering via only 2D Vision-Language Models (cdViews). *ICML*.
- Ling, P. et al. (2026). CoverPrune: Coverage-Driven Token Pruning for 3D VLMs via Optimal Transport. arXiv 2608.13226.
- Aurenhammer, F., Hoffmann, F. & Aronov, B. (1998). Minkowski-type theorems and least-squares clustering. *Algorithmica* 20.
- Li et al. (2026). Geometry-Guided 3D Visual Token Pruning for Video-Language Models (Geo3DPruner). *CVPR*.
- Lloyd, S. (1982). Least squares quantization in PCM. *IEEE Trans. Information Theory* 28(2).
- Efraimidis, P. & Spirakis, P. (2006). Weighted random sampling with a reservoir. *Information Processing Letters* 97(5).
- e-means: arXiv 2611.09501.
- CoVeR: arXiv 2609.08345.
