# Geometry-corrected question cut (cut3d)

This method belongs to the user-approved in-LLM track (2026-12-07). The code is in `llava/model/two_level.py` (`view_bias`, `fuse3d`) and `scripts/eval_cut3d.py`.

## Measured motivation (dev only, 100 questions; `results/two_level/view_bias.json`)

- **View-order bias.** CORA's layer-16 top-B keeps the last two views at 1.23–1.30 times their share of the pool. Views 5–7 get 0.84–0.89 times. ScanQA's view 1 gets 1.14 times. These are recency and primacy biases of a causal decoder.
- **Weak agreement across views.** 22–25% of the pool has a token from another view within 0.10 m. The rank agreement of their attention is only +0.10 on SQA3D and +0.20 on ScanQA, against about 0 for random pairs.

## Model

The mean question attention a_t of pool token t, seen in view v(t) at 3D point x_t, is modelled as

  log a_t = β_v(t) + log ρ(x_t) + ε_t,   with E[ε_t] = 0,

where β_v is a per-view positional bias and ρ is a single relevance field over the scene.

## Identifying the bias (proposition)

Let 𝒫 be the set of duplicate pairs (t, u): v(t) ≠ v(u) and ‖x_t − x_u‖ < r. Assume ρ(x_t) = ρ(x_u) for every pair, which is the meaning of a duplicate.

Then d_tu = log a_t − log a_u = β_v(t) − β_v(u) + (ε_t − ε_u).

The least-squares estimator β̂ = argmin_β Σ_𝒫 (d_tu − β_v(t) + β_v(u))² satisfies the normal equations L β = b.
- L is the Laplacian of the view graph whose edges are the duplicate pairs.
- b_v = Σ_{(t,u)∈𝒫} d_tu ([v(t) = v] − [v(u) = v]).

**Claim.** If the view graph is connected, L has rank V − 1 and β̂ is unique up to a constant, fixed by Σ β = 0. It is unbiased, because E[d_tu] = β_v(t) − β_v(u). It is consistent as the number of pairs per edge grows.

**Proof.** This is the standard least-squares estimate on a connected graph. The null space of L is spanned by the all-ones vector, and E[b] = L β. ∎

A small ridge, (L + λI)β = b with λ = 10⁻³, keeps views with no duplicates at β = 0.

**Not claimed.** At 3D boundaries a "duplicate" can show a different surface, so ρ(x_t) ≠ ρ(x_u). That adds noise to b, but it does not bias b when such errors are symmetric across views.

## Fusion

  ρ̂_t = Σ_u K(‖x_t − x_u‖) ã_u / Σ_u K(‖x_t − x_u‖),   ã_u = a_u e^(−β̂_v(u)),

where K is Gaussian with σ = r = 0.10 m and the sum runs over all views. This is the Nadaraya–Watson estimate of the field. Averaging over n_t observations of the same spot divides the noise variance by about n_t.

## Cut

Run facility location with mass ρ̂ in the joint space [3D; layer-16 keys and values], with τ = 1 × the nearest-neighbour scale and the `fl_greedy_fast` solver. Greedy is guaranteed at least (1 − 1/e) of the optimal gain.

One token covers its 3D and decoder-space neighbourhood, so duplicate views stop consuming the budget.

**Ablation `cut3d_topk`.** Top-B by ρ̂ alone, with no facility location.

## Unit checks (synthetic, CPU)

- **Recovery of planted view biases (true spread 0.4, noise 0.6):** correlation 0.957, mean absolute error 0.079 (about 670 pairs per scene).
- **Fusion:** rank correlation with the true field rises from 0.654 (raw) to 0.849 (fused).
