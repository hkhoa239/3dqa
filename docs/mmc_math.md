# Question-weighted minimax coverage with a proxy probe (mmc)

This method belongs to the user-approved in-LLM track; the probe pass was approved on 2026-12-07. The code is in `scripts/eval_mmc.py`.

## Motivation, in terms of the mutual-information chain rule I(S; V, Q) = I(S; Q) + I(S; V | Q) (cf. TOPS)

**ScanQA is limited by relevance.** We compared on the same 3,506 ScanQA questions at 9%:

| Method | EM |
|---|---|
| Our single-stage method | 26.50 |
| Our pool + CORA's cut | 27.21 |
| Question relevance over the whole scene (EMQ, full prefill) | **28.09** |

**SQA3D is limited by coverage.**
- Whole-scene relevance gives no gain there.
- CoVeR-anchored coverage gave +53 net questions (p = 0.002), most of them direction questions.
- CORA's lead at 8% sits in the stage that composes the pool.

## Objective (weighted k-center)

  min_{|S| = K₂} max_j w_j · d(j, S),   with d(j, S) = min_{s∈S} ‖p_j − p_s‖ (3D)

- **Uniform w:** this is CoVeR-style farthest-point coverage.
- **Strongly peaked w:** this approaches top-k by relevance.
- **At the optimum, the local covering radius is ρ(x) ∝ 1/w(x).** The token density is then ∝ w^d on a surface of intrinsic dimension d.
- **Choice of w:** w = (floor + r)^(1/4). With d = 2 this gives density ∝ r^(1/2), the high-resolution distortion-optimal density for relevance-weighted squared error (Zador: density ∝ weight^(d/(d+2))). Without this choice, minimax would collapse onto top-k.
- **Solver:** greedy farthest-first on w_j · d(j, S). For weighted k-center this has a constant-factor approximation guarantee. The constant and its proof still have to be written down. Isolated 3D points (the top 2% of nearest-neighbour distance) are excluded.

## Relevance for the whole scene from a probe

**Proxies.** Our DIEM selection keeps P = K/2 tokens. Every valid token belongs to its nearest proxy in z = [3D; layer-0 decoder feature]. At layer 0, the DIEM theorem bounds the expected squared difference in attention logits between a token and its proxy by their distance in z.

**Probe.** LLM layers 0–15 run on [system; proxies; question]. The relevance of proxy p is the mean question attention r_p at layer 16.

**Spreading relevance.** Each token takes its proxy's relevance, r_j = r_proxy(j). It is then diffused in 3D (σ = 0.5 m, η = 0.5, the EMQ defaults) and normalized to mean 1.

## Compute

  28·K₂ + 16·(P + 12 + n_text) = 28·K

The probe's text and newline tokens are counted. So K₂ ≈ 0.65K: 457 tokens at SQA3D 8% and 538 at ScanQA 9%.

## Check (label-free, 2 SQA3D + 2 ScanQA test scenes; `results/mmc/check.json`)

**First version: farthest-first in the joint space z.** It spreads tokens in appearance, not in 3D. Its 90th-percentile 3D gap is 0.25–0.39 m, against 0.17–0.30 m for DIEM, so coverage was moved to 3D.

**3D version:**
- **Better coverage:** the 90th-percentile 3D gap is 0.14–0.25 m, against 0.17–0.30 m for DIEM, even with 32–35% fewer tokens.
- **Concentration on relevance:** 25–40% of the tokens fall in the top-10% relevance region, against 7–11% for DIEM.

## Ablation

`mmc_u`: uniform weights, K tokens, no probe (3D farthest-point coverage, question-free).

## Outcome (2026-12-07): abandoned

| Data | Budget | n | Single s0 | Pool + CORA's cut s0 | mmc_u | mmc | mmc vs pool + CORA's cut (net, p) |
|---|---|---|---|---|---|---|---|
| SQA3D | 4% | 3519 (full) | 47.77 | 48.45 | 45.67 | 48.62 | +6 (0.80) |
| SQA3D | 8% | 3519 (full) | 50.07 | 49.19 | 48.76 | 50.36 | +41 (0.03) |
| ScanQA | 4.5% | 1008 (partial) | 30.36 | 31.05 | 28.27 | 28.47 | −26 (0.03) |
| ScanQA | 9% | 1008 (partial) | 33.83 | 35.91 | 33.04 | 32.74 | −32 (<0.01) |

The ScanQA run was stopped at 1,046 of 4,675 questions; the loss was already significant.

**Why it failed:**
- **3D coverage throws away appearance.** On ScanQA, mmc_u falls below DIEM, whose space joins 3D position and decoder features.
- **The probe costs about 35% of the tokens.** The flat weight w^(1/4) does not win them back: on ScanQA, mmc ≈ mmc_u.
- **ScanQA needs sharp relevance; SQA3D needs coverage.**
