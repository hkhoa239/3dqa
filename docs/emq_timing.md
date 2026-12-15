# EMQ: inference cost

*Benchmark: `scripts/bench_time.py`. Raw data: `results/timing/bench_time.jsonl`. Log: `logs/bench_time.log`. GPU load during the run: `logs/bench_time_gpu.csv`. Run on 2026-11-23/24.*

This document reports EMQ's own inference time, stage by stage. It does not compare with other methods' timings; accuracy comparisons with published methods are in the report (`docs/emq-report/`).

## 1. Bottom line

- **Per question, EMQ adds 80–120 ms** for relevance and selection (the probe plus weighted e-means and medoid emission), roughly flat across budgets.
- **Per scene, EMQ adds one prefill of the full visual prefix** (1.27 s for 8,748 tokens). Shared by ScanQA's 65.8 questions per scene, that is about 23 ms per question.
- **The answer prefill on the K kept tokens grows linearly with K** and dominates from 23% of the tokens upward.
- **With a single question per scene, the whole prefill falls on that question**, so EMQ's selection costs as much as processing every token once. EMQ is designed for benchmarks and applications in which a scene is asked many questions.

## 2. Setup

- **Hardware and software:** NVIDIA RTX 6000 Ada (48 GB), torch 2.1.2, FlashAttention-2, LLaVA-OneVision-Qwen2-7B, 12 views (8,748 visual tokens).
- **Sample:** 18 ScanQA questions in 6 scenes (and 18 SQA3D questions in 6 scenes), at all 7 budgets.
- **Code:** the benchmark calls the same functions as `scripts/emq_lab.py`, the harness that produced the accuracy results (variant `wem:pool=full:fill=1`).
- **Timing:** each stage is wrapped in `torch.cuda.synchronize()` and timed with `perf_counter`. Values are medians over repeats (3 for the probe and selection, 2 for scene stages and the answer prefill), then medians over questions. One untimed warm-up pass runs first.
- **Not timed:** disk I/O, CPU preprocessing of images, depth and poses, and model loading.
- **Contention:** the GPU was shared with other jobs (70–81% utilization before the run, median 99% during it), so the absolute numbers are upper bounds.

## 3. Per-stage costs

Medians in ms (ScanQA / SQA3D).

| Stage | Runs | Time |
|---|---|---|
| Vision tower + projector | once per scene | 196 / 194 |
| Geometry: back-projection, hole fill, PCA-64 embedding, voxel prior | once per scene | 25.7 / 22.7 |
| Prefill of the header and visual prefix (KV cache for the probe) | once per scene | 1,268 / 1,270 |
| Question probe (layer 20, over the cached prefix) | once per question | 37.7 / 37.6 |
| Weighted e-means + medoid emission | per question and budget | 44–81 |
| Answer prefill on K tokens | per question and budget | 51 (2%) to 642 (54%) |

## 4. Per-question totals (ScanQA)

Totals include vision, geometry and the scene prefill (1,490 ms per scene), the probe, selection and the answer prefill.

| Budget | Relevance + selection | Answer prefill | Total, amortized over 65.8 questions/scene | Total, one question per scene |
|---|---|---|---|---|
| 2% (175) | 82 | 51 | 156 | 1,623 |
| 5% (437) | 98 | 72 | 193 | 1,660 |
| 9% (787) | 97 | 119 | 239 | 1,706 |
| 14% (1,225) | 117 | 160 | 300 | 1,767 |
| 23% (2,012) | 119 | 266 | 408 | 1,875 |
| 40% (3,499) | 90 | 457 | 569 | 2,037 |
| 54% (4,724) | 102 | 642 | 767 | 2,234 |

Formula, for a scene that serves $q$ questions:

$$T_{\text{EMQ}} = \frac{t_{\text{vision}} + t_{\text{geometry}} + t_{\text{prefill}}}{q} + t_{\text{probe}} + t_{\text{selection}} + t_{\text{answer prefill}}(K).$$

SQA3D (52.5 questions per scene) gives the same picture: relevance and selection 82–107 ms, scene work about 1.49 s.

## 5. Notes

1. **Selection stays flat in K.** e-means runs a fixed number of batched steps (10 epochs of $\lfloor n/B \rfloor$ batches), so its time hardly depends on the budget.
2. **The cache is used only for the probe.** The answer is decoded from a fresh prefill of the K kept tokens. Answering directly from the scene cache is faster but was less accurate in our tests (report appendix), so it is not used.
3. **Reproducibility.** `em.joint_embedding` calls `torch.pca_lowrank`, which draws its random projection from PyTorch's global, unseeded RNG, so EMQ's selections depend on what ran earlier in the process: a re-run reproduced 224 of 252 logged answers exactly. Seeding the projection (or an exact eigendecomposition of the 1,152×1,152 covariance) fixes this, at the cost of re-running the evaluation.

## 6. Reproduce

```bash
./logs/run_bench_time.sh                     # about 30 min with the model load
python scripts/bench_time_report.py results/timing/bench_time.jsonl
```
