# ZnC low-latency zoom: same outputs, fewer host round trips

**What changes.** Only the implementation of ZnC's zoom step changes, not the method. The evaluated functions in `LLaVA-NeXT/llava/model/peek_zoom.py` stay as they are. Each has a replacement that returns exactly the same tensor:

| Evaluated | Low-latency | Why the original is slow |
|---|---|---|
| `waterfill` | `waterfill_fast` | 200 bisection steps, each reading a device sum back to the host |
| `zoom_tokens` | `zoom_tokens_fast` | per cell a `torch.where`; per farthest-point step an `int(argmax)` read-back |
| `q_block` (+ the token mask loop in `eval_znc.znc`) | `q_block_fast` | per view a boolean-mask selection and an `int(...)` read-back |

Every accuracy number reported for ZnC (test runs, dev grid) was produced by the evaluated functions. Propositions F1–F3 show the replacements return the same outputs. `eval_znc.py --mode zoomcheck` checks this on every test question.

## F1. `waterfill_fast` returns `waterfill`'s output

**Setting.** Let `a` (length C, all entries ≥ 0) and `cap` be the float64 device tensors that `waterfill` builds, and let Q ≥ 1 be its clipped target. For a double k ≥ 0 define

  tot(k) = float(((k * a − 1).clamp(min=0).minimum(cap)).sum()),

which is the exact expression `waterfill` evaluates. `waterfill` runs 200 steps of the following, starting from lo = 0.0 and hi = hi0:

  mid = 0.5·(lo + hi);  (lo, hi) ← (mid, hi) if tot(mid) < Q, else (lo, mid).

Its output is a function of the final hi only.

**Lemma 1 (monotonicity).** Over doubles k ≥ 0, tot is nondecreasing.

*Proof.*
- Each step of the per-entry computation is nondecreasing in its input:
  - k ↦ fl(k·a_c), because a_c ≥ 0 and round-to-nearest of a nondecreasing function is nondecreasing;
  - y ↦ fl(y − 1);
  - the clamp at 0;
  - the minimum with cap_c.
- So each summand is nondecreasing in k.
- The device reduction adds the C summands in a fixed order, which depends only on the tensor's size and the device. Floating-point addition is nondecreasing in each argument, since rounding is monotone.
- A fixed tree of nondecreasing operations is nondecreasing. ∎

**Lemma 2 (the test is a threshold).** Assume tot(hi0) ≥ Q, and let k* be the smallest double in [0, hi0] with tot(k*) ≥ Q. For every double m in [0, hi0], tot(m) < Q if and only if m < k*.

*Proof.*
- If m ≥ k*, then tot(m) ≥ tot(k*) ≥ Q by Lemma 1.
- If m < k*, then tot(m) < Q by the minimality of k*. ∎

If instead tot(hi0) < Q, then by Lemma 1 every m ≤ hi0 has tot(m) < Q. Setting k* = +∞ makes the same statement hold.

**Proposition F1.** `waterfill_fast` computes k* exactly. It then replays `waterfill`'s loop on the host, with the test tot(mid) < Q replaced by mid < k*. By Lemma 2 and induction over the 200 steps, the replay visits the same (lo, hi) pairs, so it ends at the same hi. The tail that turns hi into the integer allocation (floor, then the largest-remainder correction) is the same code. So the outputs are equal.

**How k* is found.**
1. A float64 host bisection gives an estimate k̂. Its summation order may differ from the device's; it is used only as a starting point.
2. The bracket [k̂(1 − ε), k̂(1 + ε)] is widened by ×1000 until tot(lo) < Q ≤ tot(hi), using the device tot. With ε ≥ 1 the bracket is [0, hi0], which is always valid because tot(0) = 0 < Q.
3. A bisection over the integer representations of the doubles in the bracket ends at adjacent L < U with tot(L) < Q ≤ tot(U). For non-negative doubles, the integer representation preserves order. By Lemma 1, U = k*.

This takes about 25 device evaluations instead of 200. ∎

## F2. `zoom_tokens_fast` returns `zoom_tokens`'s output

**Proposition F2.** The two functions produce the same member lists and run the same device kernels on tensors of the same shapes and values, so their outputs are bitwise equal.

*Proof.*
- **Cell order.** `zoom_tokens` visits the cells with q_c > 0 in increasing c (`torch.where`).
- **Members.** For each cell it takes the indices i with cell_i = c in increasing order and removes the cell's medoid. `zoom_tokens_fast` builds the same lists on the host from one copy of (cell, medoid, q): a stable argsort groups each cell's members in increasing index order, and the medoid is removed by value.
- **Short cells.** When q_c ≥ |members|, both return all members.
- **Farthest-point steps.** Otherwise both evaluate, on the same [m, D] float32 tensors:
  - d = (Z_m − z_med)².sum(1);
  - then q_c times:
    - j = argmax d;
    - d ← min(d, (Z_m − Z_m[j])².sum(1));
    - d[j] = −1.
- **The only differences are where the indices live:**
  - `z_med` and `Z_m[j]` are indexed with a one-element device tensor, giving shape [1, D] instead of [D]. Broadcasting gives the same elementwise differences, and each difference is a single correctly rounded subtraction.
  - The squared-difference tensor is a fresh contiguous [m, D] tensor in both, so `sum(1)` runs the same reduction with the same order.
  - j stays on the device instead of being read back to the host.
  - `index_fill(0, j, −1)` writes the same value as `d[j] = −1`.
- **Ties.** `argmax` returns the first maximal index in both.
- So d is bitwise equal at every step, the chosen j are equal, and the concatenated outputs are equal in value and order. ∎

The argument assumes the kernels are deterministic, which reproducing the original also requires.

**Why not batch across cells.** A batched version over a padded [cells, m_max, D] tensor would cut the kernel launches further. But PyTorch picks the reduction's thread layout from both the reduction length (D ≈ 1,027) and the number of outputs. For small cells the summation order, and hence the rounding, can then differ from the original, which could flip an argmax at a near-tie. So we do not batch.

## F3. `q_block_fast` returns `q_block`'s output and `eval_znc.znc`'s token mask

**Proposition F3.**
- **The rows.** `q_block` emits, for each view in increasing order, the view's zoom tokens in increasing index order, then that view's newline, skipping empty views. `q_block_fast` sorts the zoom indices once, which groups them by view in increasing order. It gathers the same rows from `proj` and splits them by the per-view counts. It inserts the same newline row after each non-empty view.
- **The mask.** It is True on token rows and False on each view's newline row. `eval_znc.znc` builds the same positions with its offset loop. ∎

## Checks

- **Exactness on the full test splits:** `python scripts/eval_znc.py --mode zoomcheck --grid r0.65g2l16 --budgets 394` for ScanQA, and the same with `--dataset sqa --json_path data/SQA/SQA_test.json --budgets 350` for SQA3D. For every question this runs the evaluated and the low-latency zoom on the same peek output and compares:
  - the allocation q;
  - the zoom indices, in order;
  - the Q block rows and newline count;
  - the token mask.

  It also confirms that the evaluated path reproduces the test run's stored Q and cell counts. Results go to `results/znc/zoomcheck_{ds}.json`.
- **Timing and answers:** `scripts/bench_znc.py` times ZnC with both zooms in the same run. It checks every answer and the integer outcomes (P, Q, cells, kept-from-zoom) against the test run.

## Results (2026-12-14)

**Exactness (`results/znc/zoomcheck_{scanqa,sqa}.json`).** Every test question was checked: ScanQA 4,675 and SQA3D 3,519 (configuration r0.65g2l16). On every one, the allocation q, the zoom indices, the Q block and the token mask were identical. There were 0 mismatches.

The evaluated path also reproduced the test run's stored Q and cell counts on 3,519 of 3,519 SQA3D questions and 4,672 of 4,675 ScanQA questions. The 3 differences come from the DIEM selection itself, not the zoom: in rare scenes it is not bit-repeatable run to run (one SQA3D scene changed 2 of its 257 prefix tokens between runs; see `scripts/bench_znc.py` logs). That behavior predates ZnC.

**Latency (`results/timing/bench_znc_{ds}_summary.json`).** Times are in ms, the median over 100 questions, measured on an RTX 6000 Ada with nothing else running on it.

| | ScanQA 4.5%: original zoom | ScanQA 4.5%: fast zoom | SQA3D 4%: original zoom | SQA3D 4%: fast zoom |
|---|---|---|---|---|
| Zoom total | 45.6 | 9.2 | 42.8 | 8.9 |
| … water-fill | 14.1 | 1.9 | 13.9 | 1.9 |
| … farthest-point members | 29.0 | 6.6 | 27.4 | 5.9 |
| … Q block | 1.1 | 0.3 | 1.0 | 0.3 |
| ZnC time to first token, no reuse | 290.5 | 256.4 | 283.6 | 252.8 |
| ZnC answer match with the test run | 100% | 100% | 100% | 100% |
