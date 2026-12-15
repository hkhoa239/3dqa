# ZnC on Qwen3-VL-4B: port and protocol

**Code.** The port is `scripts/qwen_znc.py`. It runs in `.venv-qwen3` (torch 2.5.1, transformers 4.57.6). The selection code (`llava/model/emeans.py`, `diem.py`, `two_level.py`) is imported by path and depends only on torch. The launcher is `logs/run_znc_qwen.sh` and results go to `results/znc_qwen/`.

## Setting, from CORA Table 2 and §3 (Qwen3-VL-4B rows)

| Item | Value |
|---|---|
| Views | 12 per scene; the same 320×240 frames, depth and poses as the LLaVA runs (`data/scannetv2/{ScanQA,SQA}_uniform12`) |
| Image size | Each frame resized (bicubic) to 640×480 |
| Visual tokens | 15×20 merged tokens of 32 px per view, 300 per view, **3,600** in total (CORA's count) |
| Budgets | ScanQA 4.5% / 9% → K = 162 / 324. SQA3D 4% / 8% → K = 144 / 288 |
| Cut layer | L = ⌊16 · 36 / 28⌋ = **20** (CORA's rule) |
| Early / late counts | M = 36K / (20 + 16 · ½) and B = M/2 (`tl.compute_M`). This gives M = 208 / 417 (ScanQA) and 185 / 370 (SQA3D) |
| CORA's own counts on Qwen | **Larger**, because CORA's Stage 1 prunes inside the vision encoder and spends the saving on more LLM tokens. ZnC has no encoder stage, so it runs at the reference cost E + F(M) (CORA Eq. 2) with fewer LLM tokens than CORA |
| ZnC settings | ρ = 0.65, γ = 2. **Fixed on LLaVA-OV and not tuned on Qwen** |
| Question-length medians (`nq_med`) | 19 (ScanQA) and 38 (SQA3D), from the dev splits with the Qwen tokenizer, instruction included |

## What changes from the LLaVA implementation

- **Positions.** Qwen uses 3D (t, h, w) multimodal rotary positions. Every kept token keeps its original position, as in CORA ("the kept tokens retain their positions"). The zoom tokens come after the prefix in sequence order but keep their original positions.
  - LLaVA needed a newline row after each view's zoom tokens. Qwen has no newline tokens, so nothing extra is needed and P = round(ρ(M − nq_med)), Q = M − nq − P.
- **DeepStack.** Qwen3-VL adds three vision-encoder feature levels to the visual rows after LLM layers 0, 1 and 2. Each kept or zoomed token carries its own DeepStack features into the chunk where it is computed.
- **Attention masks.** Every chunk that follows a cached prefix gets an explicit mask: all cached rows, plus causal attention within the chunk. Without one, SDPA's built-in causal mode aligns the triangle to the wrong corner. First passes with no cache use the built-in causal mode.
- **DIEM metric.** It is built from Qwen3's layer-0 parameters as in `diem.py`, cached at `results/emq/diem/qwen3vl4b_metric_r1024.pt`.
  - Qwen3 applies an RMSNorm over each head's query and key. The metric is linear in the projections, so **the norms' weights are folded into W_Q and W_K, and their 1/rms scaling is ignored.** This is an approximation and affects only how the question-free prefix is clustered.
- **Unchanged:** question attention for CORA's score uses the layer's own q/k projections with q_norm/k_norm, rotary positions, and causal softmax over all earlier rows. The cells, water-filling and farthest-point zoom are LLaVA's code (`peek_zoom.waterfill` / `zoom_tokens`).
- **Decoding:** greedy, no repetition penalty, at most 64 new tokens.

## Unit checks (`results/znc_qwen/unit.json`, on a ScanQA dev scene)

- **U0:** the hand-written forward pass matches the transformers forward (first-token KL about 1e-9), and the greedy answers equal `generate` on all 3 questions.
- **U1:** staged ZnC equals one pass over [prefix; Q; tail] with the same kept set (KL 1.7e-3, same answer).
- **U2:** the peek against the cached layer-20 prefix equals the one-pass peek within bf16 rounding (max relative difference 4.5%, identical top-10 cells).
- **U3:** no-zoom ZnC (P = M) equals our pool + CORA's cut up to **0–3 boundary tokens out of 104–208**, with the same answer.
  - Cause: the staged path uses masked SDPA and the one-pass path uses causal SDPA, so their bf16 rounding differs. CORA's min-max score turns that rounding into flips at the top-B boundary, where the score gaps are about 1e-4 and the cross-path score differences are 0.01–0.1.
  - Measured on 12 dev cases with `scratchpad/u3diag.py`. The pass criterion is at least 97% kept overlap, KL < 1e-2 and the same answer.
- **U4:** the compute ratio to CORA's two-level schedule is 0.9997.

## Protocol caveat: how SQA3D numbers are written

- **Prompt.** We use the Qwen chat template with 12 images, then the question (SQA3D: situation + question), then "\nAnswer the question using a single word or phrase." CORA does not publish its Qwen prompt.
- **Metric.** EM is strict lower-case exact match, the same metric as all LLaVA results.
- **The problem.** On the first 500 SQA3D test questions with all tokens, Qwen answers counts as digits ("2") while the references use words ("two"). This alone costs **7.4 EM points** (41.8 vs 49.2 if numbers were normalized). ScanQA is unaffected, since its references use digits.
- **Where that leaves the all-token reference.** LLaVA's first 500 questions run 1.8 points above its full split. By that offset, Qwen's all-token SQA3D EM should be about 40 under strict EM and about 47 with numbers normalized, bracketing CORA's 43.90. For ScanQA, the first 500 questions give 35.2, against LLaVA's own first-500 offset of about +7 over the full split. That is consistent with CORA's 26.93.
- **How we report:**
  1. Strict EM is primary.
  2. A number-normalized EM is secondary, computed post hoc from the stored answers.
  3. Each method's gap to our own all-token reference is compared with CORA's gap to its all-token number. This comparison does not depend on the protocol.
  4. The paired comparison against our pool + CORA's cut, run in the same process, does not depend on the protocol at all.

**Update, from the all-token reference on the full splits (2026-12-14).**
- Under the protocol above, strict EM with all 3,600 tokens is **26.95 on ScanQA and 43.90 on SQA3D**. CORA reports **26.93 and 43.90**, so the protocol reproduces CORA's all-token numbers.
- The 500-question estimate (about 40 strict on SQA3D) was wrong: the first 500 questions are not representative. CORA's Qwen numbers evidently have the same digit-vs-word behaviour.
- **Strict EM is therefore directly comparable to CORA's published Qwen numbers.** Number-normalized EM is kept only as a secondary view.
- Results: `results/znc/multi_report.json` (`scripts/znc_multi_report.py`).
