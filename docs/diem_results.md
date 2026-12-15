# DIEM: SQA3D results

*Status: complete. Both budgets ran on the full SQA3D test split, with all 3,519 questions aligned by question id across the three methods (2026-11-27; 14% run 14:17–16:11, 40% run 15:47–17:16).*

Method and proofs: [diem_math.md](diem_math.md). Research question: can a decoder-induced metric make e-means select more useful visual tokens, without training, question conditioning, or an LLM forward pass before pruning?

## 1. Configuration

| Setting | Value |
|---|---|
| Dataset | SQA3D test split, `data/SQA/SQA_test.json`, 3,519 questions |
| Backbone | LLaVA-OneVision-Qwen2-7B (`model/llava-onevision-qwen2-7b-ov`), fp16, flash-attention-2 |
| Views / tokens | 12 uniformly sampled views (`data/scannetv2/SQA_uniform12`), 27×27 = 729 tokens each, 8,748 total |
| Budgets | 1,225 (14%) and 3,499 (40%) |
| Seed | 0 (`--pca_seed 0`, e-means `seed=0`) |
| Methods, all in the same job per budget | `cover`; `wem:pool=full:fill=1:rel=none` (original question-free EMQ); `wem:pool=full:fill=1:rel=none:diem=128` (DIEM) |
| DIEM | rank 128, $\lambda = 1$, key/value $\tfrac12/\tfrac12$ after trace normalization, 151,647 vocabulary rows |
| Question conditioning / training / LLM before selection / attention edits | none / none / none / none |
| Decoding | greedy, the same fresh-prefill decoder (`Lab.answer_fresh`) for every method; same prompt template, image preprocessing and EM metric as all earlier CoVeR/EMQ runs |

**Why the original EMQ was rerun.** No complete result for plain `rel=none` EMQ existed on SQA3D at 1,225 or 3,499 tokens. The earlier plain run covered 1,173 questions at 9%. The 14% "plain" reference in emq_math §9.14 was the `ot` variant, which is not plain EMQ. By the reuse rule, the baseline was therefore rerun, in the same job as CoVeR and DIEM.

## 2. Commands and outputs

```bash
# correctness checks (3 SQA3D test scenes, no QA labels)
python scripts/check_diem.py --scenes 3                  # -> results/diem_check.json
# primary experiment, one job per budget (logs/run_diem_1225.sh, logs/run_diem_3499.sh)
R="wem:pool=full:fill=1:rel=none"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 1225 --settle_s 0 --pca_seed 0 \
  --diag --out results/emq/diem/sqa_1225.jsonl --variants "cover,$R,$R:diem=128"
python scripts/emq_lab.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 3499 --settle_s 0 --pca_seed 0 \
  --diag --out results/emq/diem/sqa_3499.jsonl --variants "cover,$R,$R:diem=128"
# paired report
python scripts/diem_report.py results/emq/diem/sqa_1225.jsonl results/emq/diem/sqa_3499.jsonl --json results/diem_report.json
```

| Output | Path |
|---|---|
| Per-question predictions (all three methods, answer, EM, kept, timings, peak memory, selection hash) | `results/emq/diem/sqa_1225.jsonl`, `results/emq/diem/sqa_3499.jsonl` |
| Run logs | `logs/diem_1225.log`, `logs/diem_3499.log`, `logs/diem.log` |
| Cached decoder metric ($B$, spectrum, traces) | `results/emq/diem/metric_r128.pt` |
| Verification | `results/diem_check.json` |
| Paired report (JSON) | `results/diem_report.json` |

## 3. Implementation changes

- **New module** `LLaVA-NeXT/llava/model/diem.py`:
  - `build_metric`: $C_E$, $C_{Q,h}$ with the query bias, $M_K$, $M_V$, trace normalization, eigendecomposition, $B$;
  - `load_or_build`: the disk cache;
  - `decoder_features`: $f = B\,\mathrm{RMSNorm}_0(x)$;
  - `joint_embedding`.
- **`scripts/emq_lab.py`, additive only** (`diff` against the pre-DIEM copy shows 0 removed or changed lines):
  - `Lab.diem_metric` and `Lab.diem_space`. The latter returns a new space with the same tokens, geometry block, coverage prior and batches, and replaces `Z`; the base space is not modified.
  - The metric is built or loaded once before the question loop, outside every timed region.
  - A guarded hook in the `wem` / `rel=none` branch runs only when the variant contains `diem=` and asserts `rel=none`.
  - New record fields: `t_diem` on DIEM rows; `peak_gb` and `sel_hash` only with the new `--diag` flag.
- **Unchanged:** `emeans.py` (e-means, revival, final Lloyd, medoids, exact budget), every existing variant, and the prompt, positions and decoding.
- **New scripts:** `scripts/check_diem.py` (verification) and `scripts/diem_report.py` (paired report).
- **Bugs found during implementation:** none in the optimizer. The verification script first ran out of GPU memory because autograd was tracking parameter-derived tensors inside its Prop. 1 loop; `torch.set_grad_enabled(False)` fixed it. The metric construction itself always ran under `no_grad`.

## 4. Verification (before the benchmark; `results/diem_check.json`)

| # | Check | Result |
|---|---|---|
| 1 | $M_K$, $M_V$, $M$ symmetric PSD | min/max eigenvalue $-8.0\times10^{-17}$, $-9.3\times10^{-17}$, $-5.3\times10^{-17}$ (zero to fp64 rounding); raw $C_{Q,h}$ asymmetry $\le 5\times10^{-16}$; $\operatorname{tr}M = 1$ ✔ |
| 2 | factorized distance = Mahalanobis ($M_r$), Prop. 4 bound | relative error $\le 2.6\times10^{-6}$ on 1,500 real pairs; gap $\ge 0$ and $\le 0.12\,\lambda_{129}\lVert\delta\rVert^2$ ✔ |
| 3 | Prop. 1, exact over all 151,647 vocabulary rows via `q_proj`/`k_proj` + `repeat_kv` | relative error $\le 2.4\times10^{-14}$ (12 pairs, 3 scenes); a wrong head map gives 4–90% ✔ |
| 4 | grouped-query map | $g(h) = \lfloor h/7\rfloor$ equals HF `repeat_kv` for all 28 heads ✔ |
| 5 | exactly $K$ distinct original tokens | 1,225 / 1,225 and 3,499 / 3,499 distinct on 3 scenes; emitted rows bit-identical to `sc["proj"]` ✔ |
| 6 | no decoder layer before selection | 0 decoder or layer calls during the metric build and during selection (3 scenes); the same hooks count 87 calls when the LLM answers ✔ |
| 7 | question independence | the selection API has no question input; one selection hash for all 40 questions of a scene in the pipeline smoke run ✔ |
| 8 | determinism (seed 0) | repeated DIEM selections identical; repeated EMQ selections identical ✔ |
| 9 | original EMQ unchanged | additive diff; existing variant `rel=none:sal=0.5@1225` reproduces its earlier answers 40/40 ✔ |
| 10 | NaN/Inf, zero variance, memory | $f$ and $z$ finite; $\sigma_D$ = 0.354–0.397; metric build 7.5–8.2 s, under 1 GB extra; per-scene projection 4–14 ms ✔ |

Spectrum: $\lambda_1 = 0.295$, $\lambda_{128} = 1.219\times10^{-3}$, $\lambda_{129} = 1.216\times10^{-3}$. Rank 128 holds 61.7% of $\operatorname{tr}M$ and about 75% of $\delta^\top M\delta$ on real token pairs. Raw traces: $\operatorname{tr}M_K = 3.69$, $\operatorname{tr}M_V = 27.4$.

**Selection overlap with original EMQ** (same scenes, seed 0): 31–42% of tokens shared at 14%, 68–71% at 40%. The decoder metric changes the selected set substantially.

## 5. Results (SQA3D test, 3,519 questions, 67 scenes, seed 0)

The three methods ran in the same job per budget, and predictions are aligned by question id. "Net" = newly correct − newly incorrect against the reference; *p* = exact two-sided McNemar test.

| Method | Budget | EM (%) | Δ vs CoVeR (pp) | Δ vs original EMQ (pp) | Newly correct / newly incorrect vs CoVeR | Net vs CoVeR | McNemar *p* vs CoVeR | Net vs EMQ | McNemar *p* vs EMQ | Selection time (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| CoVeR | 14% (1,225) | **50.92** | – | +1.48 | – | – | – | +52 | 0.003 | 71.9 |
| Original EMQ | 14% (1,225) | 49.45 | −1.48 | – | +118 / −170 | −52 | 0.003 | – | – | 285.8 |
| DIEM | 14% (1,225) | 50.07 | −0.85 | **+0.63** | +117 / −147 | −30 | 0.074 | **+22** | 0.170 | 288.8 |
| CoVeR | 40% (3,499) | 51.38 | – | −0.06 | – | – | – | −2 | 0.934 | 17.0 |
| Original EMQ | 40% (3,499) | 51.44 | +0.06 | – | +74 / −72 | +2 | 0.934 | – | – | 39.8 |
| DIEM | 40% (3,499) | **51.80** | **+0.43** | **+0.37** | +84 / −69 | **+15** | 0.258 | **+13** | 0.271 | 42.0 |

**Reference (Move 0, same pipeline):** the unpruned 8,748-token model scores **51.61**. That is +8 net against CoVeR 40% ($p = 0.66$) and +24 net against CoVeR 14% ($p = 0.25$); `results/emq/full/sqa_full.jsonl`.

### Cost and budget accounting

| Quantity | 14% CoVeR / EMQ / DIEM | 40% CoVeR / EMQ / DIEM |
|---|---|---|
| Retained tokens (min–max over all questions) | 1,225 / 1,225 / 1,225 (exactly $K$ on every question) | 3,499 / 3,499 / 3,499 (exactly $K$) |
| Selection time, mean (ms) | 71.9 / 285.8 / 288.8 | 17.0 / 39.8 / 42.0 |
| Generation time, mean (ms) | 412 / 397 / 390 | 474 / 460 / 460 |
| Selection + generation, mean (ms) | 484 / 683 / 679 | 491 / 500 / 502 |
| Peak GPU memory per variant (GB) | 15.75 / 15.75 / 15.82 | 16.19 / 16.19 / 16.19 |
| DIEM one-time metric construction | 7.5 s, under 1 GB extra, once per backbone; loaded from cache in both runs | same |
| DIEM per-scene projection (first question of each scene; then cached) | mean 3.2 ms, max 4.5 ms | mean 1.6 ms, max 3.8 ms |

**Notes on these numbers.**
- *Contention.* The 14% job shared the GPU with two other jobs (the full-token run until 15:47, the 40% job from 15:47), so its absolute times are inflated. The 40% job ran mostly alone after 16:11. Methods within one job are equally affected.
- *What the latencies cover.* "Selection + generation" excludes vision encoding and projection, which are identical for all methods and computed once per scene.
- *Peak memory* is dominated by the model weights and the prefill.

### Determinism in the long runs

The `--diag` selection hash was constant across all questions of a scene for 67/67 scenes at 14%, and for 66/67 at 40%, for every method. The exception is DIEM on scene0565_00 at 40%: 43 questions got one selection and 7 another, interleaved.
- The selection call takes no question input, so this is not question dependence.
- Re-running that scene's selection 20 times in isolation gave identical selections for EMQ and DIEM at both budgets.
- It is therefore occasional floating-point nondeterminism in GPU kernels during the long multi-job run. It affected 7 of 3,519 questions at one budget.

## 6. Interpretation

1. **DIEM improves on the original question-free EMQ at both budgets in the same direction:** +0.63 pp (+22 net) at 14% and +0.37 pp (+13 net) at 40%. Neither difference is significant ($p = 0.17$, $0.27$). Because the decoder-induced metric is the only methodological change, the evidence that it helps e-means is consistent but weak.
2. **DIEM does not outperform CoVeR at both budgets:**
   - At 14% it remains below CoVeR: −0.85 pp, −30 net, $p = 0.074$. It recovers about 40% of the original EMQ's significant deficit (−52 net, $p = 0.003$), but not all of it.
   - At 40% it is above CoVeR, +0.43 pp (+15 net), but not significantly ($p = 0.26$). 51.80 is the highest 40% question-free score in this repository: `bal` 51.72, the full-token model 51.61.
3. **Ceiling.** The unpruned model (51.61) is itself within noise of CoVeR at 40% (+8 net, $p = 0.66$). Any question-free selector that aims to preserve the scene faithfully has little measurable room above CoVeR on SQA3D. A significant win would need roughly +45 net.
4. **Cost.** DIEM adds a 7.5 s one-time build per backbone, about 2–3 ms per scene, and essentially no selection time over EMQ: the e-means dimension is 131 instead of 67. Its selection is slower than CoVeR's, as for EMQ.

**Answer to the research question.** Measuring redundancy with the frozen decoder's first-layer attention metric made e-means select somewhat more useful tokens than the PCA-SigLIP metric, at both budgets and without training, the question, or an LLM pass. The improvement is not statistically significant. It is not enough to beat CoVeR at 14%, and its advantage over CoVeR at 40% is within noise. The configuration was fixed before the runs and was not changed after seeing SQA3D results.

## 7. Limitations of this evaluation

- One seed, as instructed. EMQ and DIEM are seeded and deterministic in isolation (§4, §5), but CoVeR's selector is nondeterministic on GPU.
- SQA3D only. ScanQA was not run for DIEM.
- The mathematical guarantees cover the selection construction (diem_math §3–§8), not QA accuracy (diem_math §9).

## 8. ScanQA (DIEM vs CoVeR, same job, seed 0)

Run with the same fixed DIEM configuration. Plain question-free EMQ was not rerun on ScanQA, per the user's standing rule.

| ScanQA val | Questions | Method | EM | CIDEr | ROUGE-L | Net vs CoVeR | McNemar *p* |
|---|---|---|---|---|---|---|---|
| 14% (1,225) | 4,675 (full) | CoVeR | 27.49 | **82.85** | **42.21** | – | – |
| | | DIEM | **27.55** | 81.79 | 41.85 | +3 | 0.91 |
| 40% (3,499) | 2,748 (first 59%; stopped by the user) | CoVeR | **28.49** | **86.36** | **42.91** | – | – |
| | | DIEM | 27.58 | 84.08 | 42.17 | −25 | 0.024 |

**Notes.**
- At 14% DIEM ties CoVeR on EM and is lower on CIDEr (−1.1) and ROUGE-L (−0.4).
- On the completed part of the 40% run, DIEM is behind on all three metrics, with $p = 0.024$ on EM. The run was stopped to start DIEM-Q, so this is a partial, scene-ordered subset.
- On ScanQA, DIEM's 40% advantage on SQA3D does not carry over.
- Outputs: `results/emq/diem/scanqa_{1225,3499}.jsonl`.

## 9. DIEM-Q on SQA3D (question-conditioned layer-0 relevance, no decoder layer run)

Method: diem_math §11. The variant is `wem:pool=full:fill=1:rel=l0:diem=128`, run with CoVeR in the same job: `results/emq/diem/sqa_q_{1225,3499}.jsonl`, `logs/run_diemq_sqa.sh`, 14% then 40% sequentially, 19:47–21:19. DIEM and original EMQ are paired by question id from §5; both are deterministic. CoVeR in this job reproduced its earlier scores exactly: 50.92 and 51.38.

| Budget | CoVeR | DIEM-Q | DIEM | Original EMQ | DIEM-Q vs CoVeR (+/−, net, *p*) | DIEM-Q vs DIEM | DIEM-Q vs EMQ |
|---|---|---|---|---|---|---|---|
| 14% (1,225) | **50.92** | 50.53 | 50.07 | 49.45 | +131 / −145, −14, 0.434 | +16, 0.310 | **+38, 0.023** |
| 40% (3,499) | 51.38 | 51.46 | **51.80** | 51.44 | +84 / −81, +3, 0.876 | −12, 0.303 | +1, 1.000 |

| Cost (mean per question) | 14% DIEM-Q / CoVeR | 40% DIEM-Q / CoVeR |
|---|---|---|
| Relevance (layer-0 projections) | 2.2 ms / – | 1.4 ms / – |
| Selection | 118.5 / 7.5 ms | 42.8 / 7.1 ms |
| Generation | 223 / 238 ms | 447 / 454 ms |
| Peak GPU memory | 15.88 / 15.82 GB | 16.26 / 16.26 GB |
| Retained tokens | exactly 1,225 | exactly 3,499 |

**Interpretation.**
- At 14%, each step moves e-means toward CoVeR: EMQ −52 → DIEM −30 → DIEM-Q −14 (net vs CoVeR). DIEM-Q is significantly better than the original EMQ (+38, $p = 0.023$), but still not better than CoVeR.
- At 40%, the layer-0 question relevance gives nothing: −12 vs DIEM, not significant. DIEM-Q is level with CoVeR.
- The first-layer question signal is weak. Its top 10% of tokens hold only about 27% of the relevance mass (§11.4 of diem_math). It helps a little when the budget is tight and not at all when it is not.
- Neither DIEM nor DIEM-Q beats CoVeR significantly at either budget. This is consistent with the ceiling measured in Move 0: the unpruned model is within noise of CoVeR.
