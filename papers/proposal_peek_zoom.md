# Peek-and-Zoom (PnZ): a question-guided zoom on an exactly reused coverage prefix

**Status.** Candidate proposal, written 2026-12-13, after VDA was refuted at its first gate (`papers/proposal.md`, Outcome section). Nothing here is a result.

**Track.** PnZ is in the user-approved in-LLM track: the question is read by the LLM before part of the token set is chosen, as in CORA. The coverage prefix itself is question-free.

**Budgets and rules.**
- Budgets: ScanQA 4.5% and 9% (K = 394 and 787); SQA3D 4% and 8% (K = 350 and 700).
- One method and one configuration for every dataset and budget.
- Other methods' numbers come only from their published tables.
- No seed selection.
- Proofs come before runs.

---

## 0. Summary

**Two steps.**
1. **Peek.** Run the LLM on a question-free coverage prefix: [system; P DIEM tokens], with P about half the budget. Append the question and read its attention at layer 16. Because attention is causal, every state of the prefix is *exactly* what it would be in any longer sequence that starts with it (Proposition 1). So the peek costs only the question's rows, 2–5% of the budget, against mmc's 35% probe tax.
2. **Zoom.** Drop the peek question. Append Q more tokens, chosen from the whole scene: the members of the DIEM cells (each cell is the set of scene tokens nearest one prefix token) that the question attended to most. Then append the question again and decode.

**What the final pass contains.**
- The final sequence [system; P; Q; question] is computed exactly as if it had been processed in one pass.
- Every token is computed fully from layer 0 and stays to layer 27. VDA showed this is necessary.
- Total compute equals the single-stage method at K tokens, plus the peek.

**Why one method could serve both datasets.**
- **SQA3D** needs coverage and full depth: single-stage beats our pool + CORA's cut at 8% (49.94 vs 49.58), and visual tokens matter until about layer 24. The P prefix supplies coverage, and every token in P ∪ Q has full depth.
- **ScanQA** needs sharp relevance from the whole scene: EMQ's whole-scene relevance gave +0.88 over pool + CORA's cut at 9%. The Q block adds detail exactly where the question looks, from anywhere in the scene, not only from a pool. CORA's cut can only *remove* tokens from its pool; PnZ *adds* tokens from anywhere.

**What is new**, within the search boundary in §9:
- Attention-guided zoom exists in 2D (ViCrop), but it re-encodes crops in a second full pass.
- Recoverable tokens exist (Reroute), but they re-enter with stale states.
- Cache reuse across conversation turns exists (REFILL).
- None of these zooms on a token budget with an exact, compute-matched prefix.

**Main risks.**
- The two-block layout [P; Q] is unusual for LLaVA-OV.
- Relevance read on the prefix may not transfer to the zoom tokens.
- The KL-to-full criterion penalises ScanQA's denoising. Gate G1 tests all three with controls, using dev EM as a co-criterion.

---

## 1. Constraints from our experiments (what any new idea must respect)

| # | Constraint | Evidence |
|---|---|---|
| C1 | Tokens the answer uses must be **fully computed from layer 0**. Stale, frozen, merged, pooled or bias-perturbed states all hurt. | VDA stage A: freezing from layer 12 → KL 0.33, and freezing beats dropping for only 0.4–8% of attention. Log-mass bias KL 0.32 → 0.44. Pooled coarse tokens KL 0.81 vs 0.24. Merging lost 4–7 EM on SQA3D. |
| C2 | Visual tokens are used **until about layer 24**. | VDA: withdrawing all of them at 20 → KL 0.27; at 24 → 0.09. |
| C3 | SQA3D at 8% needs **coverage in the deep layers**. Cutting half the tokens at 16 hurts. | Single-stage 49.94 > pool + CORA's cut 49.58 (3 seeds, full test). |
| C4 | Relevance-weighted coverage **from the whole scene** helps SQA3D 8%. Sharp relevance from the whole scene helps ScanQA. | mmc +41 net over pool + CORA's cut at SQA3D 8% (p = 0.03). EMQ whole-scene relevance +0.88 at ScanQA 9%. |
| C5 | **No probe tax.** Spending 35% of the budget on a separate probe pass loses. | mmc: K₂ ≈ 0.65K. ScanQA −26 and −32 net. |
| C6 | **Relevance must stay sharp, in an appearance-aware space.** 3D-only, flattened weighting fails on ScanQA. | mmc and mmc_u on ScanQA. |
| C7 | Report the **format / content** split. Answer style moves EM. | mmc vs single at SQA3D 4%: +33 format / −3 content. |

How PnZ is built against these:
- C1, C2: every token in P ∪ Q is computed fully, through all 28 layers.
- C3: no tokens are cut.
- C4: Q comes from the whole scene.
- C5: the peek costs only the question rows.
- C6: cells live in DIEM's joint space [3D; decoder feature], and the zoom allocation can be made sharp (γ in §5).

---

## 2. The method

**Prompt layout.** t0 is the system prompt. The visual block is per view: kept tokens in raster order, then that view's newline.

```
pass 1 (peek, question-aware):   [t0][P block: DIEM(P) tokens of views 1..12, newline each][question rows]
        -> run layers 0..l_p (l_p = 16) on the question rows only (the prefix is computed once and cached),
           read r_c = attention of the question rows on prefix token c at layer l_p
pass 2 (answer):                 [t0][P block (cached, reused)][Q block: zoom tokens of views 1..12, newline per non-empty view][question][template]
        -> prefill the Q block and the question against the cached prefix; layers 0..27 for everything; greedy decode
```

**The P block** (question-free, chosen before the LLM): the report's DIEM at budget P. Its medoids define cells, Cell(c) = the valid scene tokens whose nearest medoid in DIEM's joint space z is c. This is the same Voronoi assignment as DIEM's transported mass.

**Relevance on the prefix** (r_c, from the peek):
- *Absolute (default):* the mean attention at layer ℓ_p, averaged over heads and question rows.
- *Relative (ablation):* the same quantity divided by its value for a fixed generic question (ViCrop's "relative attention"). This removes attention sinks and view or position bias. With the prefix cached it costs only that question's rows, about 8 tokens × ℓ_p.

**The Q block** (question-aware, from the whole scene):
- Allocate q_c new tokens to each cell by the water-filling rule of §5.
- Inside a cell, add members by farthest-point order in z, starting from the medoid. This covers the cell's 3D and appearance spread first.
- Order the Q block by view, then raster, with one newline per non-empty view.

**Positions.** Everything is contiguous, as in the report's pipeline: prefix rows 0..p−1, the Q block next, then the question.

**Seed.** DIEM's seed, as in the report.

**Ablation variants** (pre-declared):
- `pnz:cut`: the stage-2 sequence also gets CORA-style top-B pruning at layer 16, compute-matched. This tests whether the cut still helps at 4% (it did for pool + cut).
- `pnz:after`: zero-tax ordering [t0; P; question; Q; template]. The question computed in pass 1 is kept, and the Q block follows it. The question rows never see Q; only the template rows and the answer do.

---

## 3. Proposition 1: exact prefix reuse

Let x = (x_1, …, x_T) be the input embeddings with positions 1..T. The model is a decoder with causal self-attention, position-wise RMSNorm and MLP, and RoPE at fixed positions.

**Statement.** For every layer ℓ and every t, the hidden state h_t^{(ℓ)} and the keys and values K_t^{(ℓ)}, V_t^{(ℓ)} depend only on x_{1:t}. In particular:
1. The prefix [t0; P] has the same states in the peek sequence, in the answer sequence, and alone.
2. The answer pass computed with the cached prefix equals one forward pass over [t0; P; Q; question] (exact arithmetic).

**Proof.** Induction on ℓ; this is the same argument as `docs/emq_math.md`, Proposition (a).
- *Base case:* h_t^{(0)} = x_t.
- *Inductive step:* assume h_s^{(ℓ)} depends only on x_{1:s} for every s ≤ t. Then K_t^{(ℓ)}, V_t^{(ℓ)} and Q_t^{(ℓ)} are position-wise functions of h_t^{(ℓ)} (RMSNorm, a linear map, RoPE at the fixed position t). Under the causal mask, the attention output at t uses only Q_t and {K_s, V_s}_{s ≤ t}. The MLP and the residual are position-wise. So h_t^{(ℓ+1)} depends only on x_{1:t}.
- *Consequences:* (1) is the statement for t ≤ |prefix|. (2) holds because the cache stores K and V of exactly those prefix states, at the same positions. ∎

**In bf16.** A chunked prefill (prefix, then continuation) and a one-shot prefill use different kernel tilings, so they agree only to rounding. Unit test U1 bounds the difference.

---

## 4. Compute accounting and operating points

**Visual token-layers.** PnZ's visual token-layers are those of single-stage DIEM at |P| + |Q| tokens. There are three extras:
- the Q block's newlines (at most 12);
- the peek, ℓ_p · n_q question rows;
- optionally, the relative-attention peek, ℓ_p · n_g rows.

**Matching rule.** Under the token-layer accounting used for CORA:

  |P| + |Q| + V_Q + ℓ_p (n_q [+ n_g]) / 28 = K.

**Question lengths and peek cost** (tokenizer counts, `question + " \n\n"`; ℓ_p = 16):

| Dataset | Median n_q | p90 n_q | Peek cost (token-equivalents) |
|---|---|---|---|
| SQA3D test | 29 | 39 | 16.6 |
| ScanQA val | 11 | 15 | 6.3 |

**Operating points:**

| Budget | K | P + Q (absolute peek) | CORA, layers 0–15 / 16–27 | Visual tokens in deep layers |
|---|---|---|---|---|
| ScanQA 4.5% | 394 | 376 | 501 / 250 | 376 vs CORA 250 |
| ScanQA 9% | 787 | 769 | 1,002 / 501 | 769 vs 501 |
| SQA3D 4% | 350 | 321 | 445 / 222 | 321 vs 222 |
| SQA3D 8% | 700 | 671 | 891 / 446 | 671 vs 446 |

The pre-declared split is ρ_P = P/(P + Q) ∈ {0.5, 0.65}. Each test row records its exact MACs relative to single-stage at K and to CORA's configuration, using the counter in `llava/model/vda.py` (`layer_macs`), which U4 validated.

**KV memory** is P + Q visual tokens in every layer: at most single-stage's, and below CORA's early-layer cache.

**Amortisation (bonus, not used for the claim).** The P block does not depend on the question. In a multi-question deployment it is computed once per scene, and each further question costs only the peek, Q and its own rows.

---

## 5. Proposition 2: zoom allocation by water-filling (derivation)

**Model.** Inside cell c, with n_c members and spread σ_c² (the mean squared z-distance of members to the medoid), adding q members by farthest-point order lowers the cell's quantisation distortion as

  D_c(q) = n_c σ_c² (q + 1)^{−2/d}.

This is the high-resolution (Zador) rate for intrinsic dimension d. We use d = 2, because scene surfaces are 2D. Weight each cell by w_c = r_c^γ, where γ is the attention sharpness: γ = 1 is the measured attention, and γ → ∞ fills the most-attended cells first.

**Problem.** Minimise Σ_c w_c D_c(q_c) subject to Σ_c q_c = Q and 0 ≤ q_c ≤ n_c − 1.

**Solution.**

  q_c = clip( κ (w_c n_c σ_c²)^{d/(d+2)} − 1, 0, n_c − 1 ),

with κ set by bisection so that Σ q_c = Q. For d = 2 the exponent is 1/2. The q_c are rounded by largest remainder.

**Proof.** Each term w_c D_c(q) is strictly convex and decreasing in q (for q > −1), and the constraints form a box plus one equality, so the KKT conditions are necessary and sufficient. Stationarity, for an interior q_c, is

  w_c n_c σ_c² (2/d)(q_c + 1)^{−(d+2)/d} = λ,

which gives (q_c + 1) ∝ (w_c n_c σ_c²)^{d/(d+2)}. Clipping at the box bounds is the standard water-filling form. The total Σ q_c is monotone in κ, so bisection finds the unique κ. ∎

**Interpretation.**
- γ = 1 gives density ∝ r^{1/2}, the mmc-style flat weighting that C6 says fails on ScanQA.
- γ = 2 makes the allocation linear in relevance.
- γ = ∞ is greedy fill.
- The P block already gives coverage, so the Q block is free to be sharp. The pre-declared grid is γ ∈ {2, ∞}.

---

## 6. Predictions (conditional, not results)

Let PnZ\* be the configuration chosen in G1.

| Dataset and budget | Prediction | Basis |
|---|---|---|
| SQA3D 8% | PnZ\* ≥ single-stage (49.94), likely 50.3–50.8; at or around CORA (50.75) | Full-depth coverage of 671 tokens (C3) plus a relevance zoom from the whole scene. mmc's relevance-weighted coverage reached 50.36 while paying a 35% tax. |
| SQA3D 4% | PnZ\* ≈ pool + CORA's cut (48.45) | The cut helped at 4%, and PnZ has none. `pnz:cut` tests adding it. |
| ScanQA 4.5% and 9% | PnZ\* > pool + CORA's cut, by 0.3–0.9 | The EMQ ceiling's whole-scene relevance (+0.88 at 9%) without a tax, but with relevance read on the prefix rather than the whole scene. |

**What would count against it:**
- PnZ\* ≤ single-stage on SQA3D.
- PnZ\* ≤ pool + CORA's cut on ScanQA.
- Random zoom ≈ PnZ (the relevance is not doing the work).

---

## 7. Rival explanations and controls (G1)

| Candidate | What it predicts on dev | Control that tells them apart |
|---|---|---|
| **H (zoom works)**: the prefix's attention finds the right cells, and adding their members helps | PnZ beats single and `cut16`; random zoom is clearly worse than PnZ | `zoom:rand` (same P, same counts q_c, random cells) |
| **R-a: layout cost.** The two-block [P; Q] order confuses the model | The same token set in raster order beats PnZ by a wide margin | `pnz:raster`: the same P ∪ Q in raster order (a diagnostic; not compute-matched, since it re-pays the peek) |
| **R-b: the prefix alone explains any gain** | P-only ≈ PnZ | `ponly`: DIEM(P), raster |
| **R-c: attention sinks or view bias mislead the zoom** | Relative attention beats absolute | `pnz:rel` |
| **R-d: KL-to-full penalises denoising** (ScanQA prefers pruning) | KL improves but dev EM falls, or the reverse | Dev EM is a co-criterion |
| **R-e: format effects** | Gains vanish in the content part of the split | Format / content split; chatty rate |
| **R-f: the question needs to see Q** | `pnz:after` (zero tax) is much worse than PnZ | `pnz:after` |

---

## 8. Gated plan

The dev data is the same as two-level phase 1 and VDA: SQA3D val and the ScanQA dev split (ScanQA-train scenes), 15 scenes × at most 20 questions per split, at the four budget cells. Test labels are never used for configuration.

**G0: correctness (under 1 GPU-hour)**
- U1: chunked [prefix | Q + question] vs a one-shot forward over the same sequence: KL < 1e-3 and the same answer.
- U2: the peek's attention equals question attention from a one-shot forward of [t0; P; question] at layer ℓ_p.
- U3: with ρ_P = 1 (no zoom), PnZ equals single-stage on DIEM(P): bit-identical logits, since the peek never touches the answer pass.
- U4: the MAC counter matches §4's accounting.
- U5: the water-filling hits Σ q_c = Q exactly, respects the box, and on a toy example matches brute force.

**G1: dev (about 1 GPU-hour)**
- *Configurations per cell:* `single`, `cut16`, `ponly`, `pnz(ρ_P, γ)` for ρ_P ∈ {0.5, 0.65} and γ ∈ {2, ∞}, `zoom:rand`, `pnz:raster`, `pnz:rel`, `pnz:after`, `pnz:cut`. The last five use the best ρ_P and γ.
- *Metrics:* KL to the full model, first-token and answer agreement, dev EM, chatty rate.
- *Rule* (pre-declared): the PnZ configuration with the lowest mean KL **passes** if all of these hold:
  1. its KL is below `cut16`'s in at least 3 of 4 cells, *and* below `single`'s in at least 3 of 4;
  2. its mean dev EM is at least `cut16`'s;
  3. its chatty rate is at most `cut16`'s + 1 point;
  4. `zoom:rand` is worse than it on mean KL (otherwise the peek is not doing the work).
- *If an ablation wins:* if `pnz:rel` or `pnz:cut` passes and beats the main configuration on all four criteria, it becomes the configuration. This is decided once, before any test run.

**G2: full test splits, seed 0 (about 2 h for SQA3D and 2.5 h for ScanQA, one stream at a time)**
- Paired comparisons against pool + CORA's cut and single-stage, with the format / content split.
- ScanQA CIDEr and ROUGE-L.
- Exact MACs and wall-clock time.
- Go to G3 if PnZ\* ≥ CORA published at 3 or more of the 4 budgets **and** paired net ≥ 0 against pool + CORA's cut at 3 or more of the 4.

**G3: seeds 1–2.** All seeds are reported.

---

## 9. Related work and novelty boundary

**Search date:** 2026-12-13. The tools were a general web search plus arXiv API metadata. This search builds on `papers/proposal.md` §11.

| Work | File | Relation |
|---|---|---|
| ViCrop, "MLLMs Know Where to Look" (ICLR 2025) | `2502.17422_ViCrop_MLLMsKnowWhereToLook.pdf` | MLLM attention finds the right region even when the answer is wrong. Training-free crops are re-encoded in a second pass, and relative attention uses a generic-question pass. **The motivation for the peek; PnZ differs in having an exact prefix, a matched budget, and zooming into the existing token pool rather than re-encoding** |
| AdaFocus (2603.00171), Zoom-Refine (2506.01663), HiDe (2510.00054) | (not downloaded) | Zooms in 2D for small details, with extra passes and no token-budget matching |
| REFILL (Dec 2026) | `2612.14464_REFILL.pdf` | Cache reuse and completion across turns of a conversation. Its pruning uses the first question; there is no question-free prefix plus zoom |
| Reroute (2606.12412) | `2606.12412_Reroute.pdf` | Deferred tokens can re-enter later. In our setting re-entry means stale states, which VDA (C1) shows is costly |
| CORA (2611.39210) | `CORA.pdf` | Question attention at layer 16 can only **remove** tokens from a pool. PnZ uses the same kind of signal to **add** tokens from the whole scene |
| Our mmc, EMQ | `docs/mmc_math.md`, `docs/emq_math.md` | Whole-scene relevance helps (EMQ), but a separate probe pass costs 35% (mmc). PnZ removes that tax through Proposition 1 |

Within this boundary we did not find token-budget pruning that zooms into the existing token pool from attention read on an exactly reused, question-free prefix. Not finding it here does not show that none exists; the claim must be re-checked before any write-up.

---

## 10. Risks

1. **R-a, layout.** OV saw multi-image and AnyRes layouts (global view, then crops), which is close to [P; Q]. But a second, partial pass over the same 12 views is new. `pnz:raster` measures the cost.
2. **Relevance read on the prefix.** For an object the prefix barely contains, the peek cannot point at it. This is the coverage-before-relevance trade-off that ρ_P controls.
3. **Small budgets.** At SQA3D 4% the peek and the newlines cost about 8% of the tokens, and `pnz:cut` may be needed there.
4. **Noise.** Differences of 0.3–0.9 EM are within one seed's spread. G3's three seeds are required before any claim.

## 11. Files (planned)

- `LLaVA-NeXT/llava/model/peek_zoom.py`: cells, water-filling, the two-pass driver with prefix-cache reuse.
- `scripts/check_pnz_unit.py` (G0), `scripts/calib_pnz.py` (G1), `scripts/eval_pnz.py` (G2), `scripts/pnz_report.py`.
- The math above goes to `docs/pnz_math.md` before G2.

---

## Outcome (2026-12-13): the dev gate failed; ScanQA test run as a user-requested exploratory override

**Gates run.**
- G0 passed (`results/pnz/unit.json`).
- G1 ran on all four dev cells, 300 or 292 questions each (`results/pnz/calib_summary.json`).
- One deviation, logged in the summary: answers of the "after" variant were decoded with at most 16 tokens from the second scene on.

**G1 results** (KL to the full model, and dev EM):

| Config | Mean KL | Dev EM | KL wins vs `cut16` | KL wins vs `single` |
|---|---|---|---|---|
| Our pool + CORA's cut (`cut16`) | 0.181 | 34.0 | — | — |
| Single-stage | 0.247 | 32.8 | — | — |
| Best PnZ (`pnz0.5,2`) | 0.192 | 35.3 | 1 of 4 | 4 of 4 |
| Random-zoom control | 0.303 | 32.9 | — | — |

- The rule needs at least 3 of 4 wins against `cut16`, so it **fails**.
- The peek does real work: the random-zoom control is far worse.
- The two-block layout costs a little: the same tokens in raster order reach KL 0.161–0.175 against 0.184 for PnZ.
- Dead ends:
  - `after` is catastrophic: KL 2.9–5.4, chatty answers 64–70%.
  - `rel` is worse than plain attention.
  - γ = ∞ is worse than γ = 2.

**ScanQA test** (`pnz0.5,2`, seed 0, 4,675 questions; `results/pnz/test_report.json`; **exploratory, not gated**):

| Budget | PnZ | Our pool + CORA's cut, s0 | PnZ vs the cut (net, p, format / content) | Single-stage, s0 | PnZ vs single | CORA (published) |
|---|---|---|---|---|---|---|
| 4.5% | 25.41 | 25.33 | +4 (p 0.89), +26 / −22 | 24.09 | +62 (p < 0.01) | 25.58 |
| 9% | 26.80 | 27.76 | **−45 (p 0.02), +2 / −47** | 26.93 | −6 | 27.81 |

CIDEr at 4.5% / 9%: PnZ 75.3 / 79.4; our pool + CORA's cut 76.5 / 82.3.

**SQA3D test:** not run, because the gate failed. On dev, PnZ's KL is worse than the cut's at both SQA3D budgets, while its dev EM is higher at 8% (50.0 vs 46.3, 300 questions).

**Verdict.** PnZ works as a mechanism: it beats single-stage at small budgets, and the peek finds relevant regions. But it does not beat our pool + CORA's cut. At ScanQA 9% it loses significantly, all of it content. The wide early pool of the two-level cut is worth more than the full-depth zoom.

---

## ZnC novelty boundary (re-checked 2026-12-14)

**What was checked.**
- **Read for mechanism:** a sub-agent read these papers' method sections and quoted them. Its notes are in the session scratchpad.
  - BtsPruner (`2611.04537_BtsPruner.pdf`)
  - GeoGR (`2610.13035_GeoGR.pdf`)
  - LVLM_CSP (`2504.10854_LVLM_CSP.pdf`)
  - QCPruner (`2609.19990_QCPruner.pdf`)
  - Bifocal (`2610.18399_Bifocal.pdf`)
  - Reroute
  - REFILL
  - CORA
  - ViCrop
- **Abstract level only:**
  - CatchUp (`2610.23324_CatchUp.pdf`)
  - Recoverable Compression (`2409.01179_RecoverableCompression.pdf`)
  - SwiftVLM (`2602.03134_SwiftVLM.pdf`)
  - SparseVILA (`2510.17777_SparseVILA.pdf`)
  - VideoTree (`2405.19209_VideoTree.pdf`)
  - Squeezed Attention (`2411.09688_SqueezedAttention.pdf`)
  - ClusterKV (`2412.03213_ClusterKV.pdf`)
- **Tool:** an extended web search.

| ZnC component | Already known from |
|---|---|
| Question-free coverage clustering (prefix P, cells) | CORA Stage 2 (FPS plus facility location). GeoGR assigns cells for merging. Our DIEM is the specific selector |
| Cached question-free visual prefix, exact by causality | REFILL §3.3 (the same argument). SparseVILA keeps a question-agnostic pool |
| Question attention read against a cached visual KV | REFILL's later turns. It narrows the pool and does not expand it |
| LLM attention decides where to add fresh tokens | ViCrop (two passes, re-encoded crop, no budget) |
| Coarse set, then add more tokens, then attention pruning | LVLM_CSP (re-introduces **all** remaining tokens; the question plays no part in the choice) |
| Representative, then expand its members | BtsPruner (vision-encoder attention, fixed count per parent). Squeezed Attention, ClusterKV and Quest (text KV centroids). VideoTree (frame clusters, relevance by LLM) |
| Re-admitting deferred tokens | Recoverable Compression (before the LLM, text similarity). Reroute, SwiftVLM and GeoGR (stale states). CatchUp (estimated state correction) |
| Layer-16 cut by peak + mean question attention | **CORA Stage 3, used unchanged** |

**What remains distinctive.** No paper in this boundary has all three of the following:
1. A question-only peek on a cached, question-free medoid prefix, where each medoid's attention is read as the relevance of its whole cell.
2. Expansion into cell members the LLM has never processed, with a per-cell budget set by relevance-weighted water-filling (Proposition 2).
3. Added tokens computed from layer 0 against the cached prefix. This is exact (no stale or estimated states) and matched in compute to CORA's two-level schedule.

The novelty is this combination and the allocation rule. No single component is new. The last stage is CORA's cut, unchanged.

**Limits.** One search engine was used and there was no forward-citation search. Seven of the papers were read at abstract level only. Re-check before any write-up.

**Dev grid round 2 (2026-12-14, stopped by the user at about 45%).** Prefix shares 0.7 and 0.8 (γ 2, cut at 16) were run on ScanQA devL (1,628 of 3,596 questions) and SQA3D val (1,313 of 3,261), seed 0. Partial results are in `results/znc/grid2_{scanqa,sqa}.jsonl`.

On the same ScanQA questions:

| Prefix share | ScanQA EM |
|---|---|
| 0.5 | 21.99 |
| 0.65 | 23.24 |
| 0.7 | 21.49 (−28 net vs 0.65, p 0.01) |
| 0.8 | 21.49 (−28 net vs 0.65, p 0.01) |

On SQA3D the four settings were within 0.6 points of each other. Most of the losses were content errors, and long answers were twice as frequent. No selection was made and nothing was run on test, so r0.65g2l16 remains the configuration. The 0.65 numbers come from the round-1 run. A same-run control to confirm that the two runs are comparable was planned but cancelled with the stop.
