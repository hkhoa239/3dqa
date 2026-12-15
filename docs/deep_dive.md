# Deep dive: why DIEM-exact + dynamic voxel wins where it wins, loses where it loses, and what to change

Date: 2026-11-29. Method analysed: **DIEM-exact + dynamic voxel** (question-free e-means in the exact decoder metric,
coverage prior at a budget-adaptive voxel, `wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4`), seeds 0/1/2,
against CoVeR (our run, deterministic) and DIEM r128 (3 seeds). Budgets: ScanQA 9/14/23% (787/1225/2012 tokens),
SQA3D 8/17/26% (700/1487/2274).

Scripts (all reproducible): `scripts/deep_dive_pred.py` (predictions), `scripts/deep_dive_sel.py` (selections,
component statistics, attention diagnostic), `scripts/deep_dive_rel.py` (relevance signals), `scripts/deep_dive_agg.py`
(tables, figures), `scripts/deep_dive_qual.py` (qualitative). Raw outputs: `results/deep_dive/`. Figures:
`docs/figs/deep_dive/`.

**About the attention diagnostic.** Sections 4 and 5 use the full-context LLM's attention (all 8,748 tokens, question
tokens' attention at layers 8/12/16/20, heads- and question-averaged) purely as a *measuring instrument* after the
fact. No method uses it. "Question-specific attention" = this attention minus the scene's mean attention over its
questions, clipped at 0 (removes question-independent sinks).

---

## 0. Summary

1. **The gains are small and largely within selection noise.** The three seeds share only 33–47% of their tokens and
   disagree on 120–300 answers per budget. That is 3–10× our net gain over CoVeR (+20 to +45 questions).
2. **The methods are highly complementary but cancel on average.** Taking a question as correct when either CoVeR or
   our seed 0 is right gives 30.5–31.7 EM on ScanQA (vs 26–28 for each alone) and 54 on SQA3D (vs 49–51). Which tokens
   are kept decides many individual answers, but there is no systematic advantage.
3. **We win attribute and count questions and lose spatial ones.** Consistent wins: "what color", "how many", "what
   (other)". Consistent losses or no gain: "where" and "what … on / next to", plus SQA3D "what" questions with
   egocentric wording at 17/26%. The −0.98 CIDEr gap at ScanQA 23% comes from "where" (−0.78) and spatial-relation
   questions (−0.33).
4. **About half of our EM gain is wording, not content.** Our selections make the LLM answer more tersely (1.42–1.50
   words vs CoVeR 1.52–1.69; never sentence-style). That matches exact-match references more often but costs CIDEr on
   "where" answers. Excluding wording-only flips, the net gain at ScanQA 9% drops from +24 to +7, and at SQA3D 8% from
   +43 to +22.
5. **No question-free selection keeps what the LLM uses.** The LLM's question-specific attention is concentrated: the
   top 9% of tokens hold 79–83% of it. CoVeR, ours and DIEM r128 all keep only about the K/N share (≈10% at 9%), the
   same as a random subset. CoVeR keeps slightly more (4–8% relative) in every question group, consistent with its
   better 3D coverage (our 3D p90 gap is 25–30% worse).
6. **Our objectives are only weakly tied to accuracy.** We beat CoVeR on what e-means optimises: 8–9% lower
   appearance error in the decoder metric, and a 25–45% smaller largest 3D gap. Neither predicts per-scene accuracy
   differences (|Spearman| ≤ 0.35). Making the question-free representation objective "more exact" has hit diminishing
   returns.
7. **The headroom is question relevance, and our relevance signal is the wrong one.** DIEM-Q's layer-0 relevance is
   uncorrelated with the LLM's mid-layer question-specific attention (Spearman +0.03; its top 9% keeps 8.6%, the same
   as uniform). SigLIP text–patch relevance does track it (Spearman +0.19/+0.24; its top 9% keeps 26–39%, 3–4×
   uniform). Earlier work used SigLIP only as a soft weight (±0.25 EM).

---

## 1. Headline numbers (3 seeds)

| | CoVeR published | CoVeR (our run) | DIEM-exact + dynamic voxel (mean ± std) | net vs our CoVeR per seed |
|---|---|---|---|---|
| ScanQA 9% EM / CIDEr / ROUGE | 27.1 / 81.4 / 41.5 | 26.42 / 80.12 / 41.00 | 26.99±0.16 / 80.30±0.22 / 41.17±0.09 | +24, +37, +19 |
| ScanQA 14% | 27.9 / 82.4 / 42.2 | 27.49 / 82.85 / 42.21 | 28.12±0.24 / 82.83±0.48 / 42.31±0.21 | +45, +26, +18 |
| ScanQA 23% | 28.5 / 85.5 / 43.2 | 28.45 / 85.36 / 43.29 | 28.71±0.22 / 84.38±0.45 / 42.88±0.20 | +20, +19, −2 |
| SQA3D 8% EM | 48.6 | 48.85 | 49.94±0.17 | +43, +30, +42 |
| SQA3D 17% | 51.2 | 50.78 | 50.44±0.34 | −21, −20, +5 |
| SQA3D 26% | 51.7 | 51.26 | 51.34±0.29 | −2, −7, +17 |

---

## 2. Where it wins and loses (predictions by group)

![ScanQA by question group](figs/deep_dive/groups_scanqa.png)

![SQA3D by question group](figs/deep_dive/groups_sqa.png)

**ScanQA.** "what color" gains at 9% and 23% in every seed (+0.8 to +1.0 pp), and slightly loses at 14%. "how many"
gains strongly at 14% and 23% (+3.5 to +6 pp, every seed), as does "what (shape/type/material)" at 14%. "what (other)"
and "other" gain at 9–14%. Spatial groups never gain: "where" ranges from −0.3 to 0.0 pp, and "what (spatial
relation)", the largest group (1,407 questions), sits between −0.2 and 0 pp. DIEM r128 shows the same pattern, so it is
a property of question-free e-means in the decoder metric, not of the exact metric or the dynamic voxel.

**SQA3D.** At 8% the gains are broad: "what", "yes/no", "which", "can" and "other" all win in every seed. At 17% and
26% the losses concentrate in "what" questions (−0.7 to −0.9 pp; at 26% in every seed for both DIEM variants) and in
questions with egocentric wording ("my left", "in front of me", "o'clock"). At 17%: −19/−17/+4 on 2,047 egocentric
questions vs −2/−3/+1 on the rest. Many SQA3D flips are binary toggles in both directions (left↔right, odd↔even,
yes↔no, one↔two), i.e. noise around a near-chance decision.

**Where the CIDEr gap comes from (ScanQA).** CIDEr-D is the mean of per-question scores with corpus document
frequencies, so the gap splits exactly into group shares:

![CIDEr gap decomposition](figs/deep_dive/cider_decomposition.png)

At 23% the −0.98 gap is "where" −0.78, spatial relation −0.33, "what (other)" −0.23, shape −0.14 and "other" −0.12,
partly offset by "what color" +0.37 and "how many" +0.25.

**Wording, not content, drives a large share of the differences.**

![answer length](figs/deep_dive/answer_length.png)

| | ScanQA 9% | 14% | 23% | SQA3D 8% | 17% | 26% |
|---|---|---|---|---|---|---|
| mean answer words, CoVeR / ours (references: 2.43 on ScanQA) | 1.69 / 1.50 | 1.66 / 1.44 | 1.52 / 1.43 | 1.57 / 1.11 | 1.22 / 1.16 | 1.27 / 1.09 |
| sentence-style answers (EM always 0), CoVeR / ours | 1.8% / 0.4% | 1.8% / 0.0% | 0.6% / 0.1% | 1.8% / 0.0% | 0.5% / 0.1% | 0.6% / 0.0% |
| net vs CoVeR (seed 0) | +24 | +45 | +20 | +43 | −21 | −2 |
| net excluding wording-only flips (one answer's content words contain the other's; number words = digits) | **+7** | **+26** | **+15** | **+22** | −24 | −5 |

On "where" questions both methods start about 92% of answers with a spatial word, so we do not drop the preposition.
Our answers name fewer landmarks (28.5% vs 32.1% have ≥3 words at 23%) and differ in which landmark they name; often
both are wrong. CIDEr per answer rises with matched length, so shorter answers cost CIDEr exactly where the references
are long ("where": 3.81 words).

---

## 3. How noisy are the differences?

| | ScanQA 9% | 14% | 23% | SQA3D 8% | 17% | 26% |
|---|---|---|---|---|---|---|
| same answer, seed vs seed | 79–80% | 82–83% | 87% | 88% | 91% | 93% |
| correctness flips per seed pair | 240–251 | 220–243 | 150–153 | 211–231 | 154–177 | 121–131 |
| our net gain vs CoVeR (3 seeds) | +19…+37 | +18…+45 | −2…+20 | +30…+43 | −21…+5 | −7…+17 |
| EM if either CoVeR or ours (seed 0) is right | 30.5 | 31.7 | 31.3 | 53.8 | 53.8 | 54.0 |
| EM if any of the 3 seeds is right | 31.0 | 31.7 | 31.0 | 54.4 | 53.9 | 54.0 |
| majority vote of the 3 seeds | 26.9 | 28.2 | 28.9 | 50.3 | 50.6 | 51.3 |

A selection change that leaves the average unchanged flips 3–6% of answers. The "either is right" ceiling is ~3–5 pp
above every method, but majority voting does not capture it. The flips are not predictable from the selection
(Section 5), so they behave like noise.

---

## 4. What the selections contain (component outputs)

Mean over scenes; ScanQA shown, SQA3D is similar (full table: `results/deep_dive/agg_tables.md`).

| | CoVeR 9% | ours 9% | CoVeR 14% | ours 14% | CoVeR 23% | ours 23% |
|---|---|---|---|---|---|---|
| overlap with CoVeR (Jaccard) | 1 | 0.10 | 1 | 0.15 | 1 | 0.25 |
| overlap between our seeds | – | 0.33 | – | 0.39 | – | 0.46 |
| image-padding tokens kept | 8.4 | 0 | 10.6 | 0 | 13.4 | 0 |
| 3D coverage p90 (m) | **0.163** | 0.211 | **0.128** | 0.166 | **0.095** | 0.122 |
| largest 3D gap (m) | 0.623 | **0.453** | 0.565 | **0.367** | 0.500 | **0.271** |
| appearance error (exact decoder metric) | 0.220 | **0.202** | 0.186 | **0.171** | 0.145 | **0.132** |
| appearance outliers kept (top-5% kNN distance) | 4.7% | 5.0% | 4.6% | 5.4% | 4.8% | 5.9% |
| floor / high tokens (full set: 19.1% / 2.0%) | 20.7% / 3.5% | 19.8% / 3.7% | 20.9% / 3.2% | 20.2% / 3.6% | 20.8% / 3.0% | 20.5% / 3.2% |
| median camera distance of kept tokens (m) | 2.42 | 2.29 | 2.38 | 2.28 | 2.32 | 2.24 |
| view balance (normalized entropy) | 0.977 | 0.983 | 0.980 | 0.985 | 0.984 | 0.989 |
| e-means cluster size: median / max / singletons | – | 7 / 47 / 6% | – | 4 / 34 / 13% | – | 3 / 23 / 27% |
| dynamic-voxel edge (m) | – | 0.445 | – | 0.353 | – | 0.268 |

Reading:

- **Almost disjoint token sets give mostly identical answers.** Only 10–25% of tokens are shared with CoVeR, and only
  33–46% between our own seeds, yet 70–93% of answers are identical. Neighbouring views and patches are largely
  interchangeable. The answer is decided by a few tokens on the asked-about region.
- **The trade-off we optimise is visible:** lower appearance error and a smaller largest gap, but a worse typical 3D
  gap (p90). CoVeR's farthest-point sampling spreads tokens uniformly in 3D; e-means is mass-proportional and merges
  regions that look alike in the decoder metric. Our clusters are coarse at small budgets (median 7 tokens at 9%).
- **No pathology in the composition.** View balance, floor/ceiling share and outlier share are close to CoVeR's. We
  keep slightly nearer tokens (2.29 vs 2.42 m) and no image padding; CoVeR keeps 8–15 padding tokens.
- **Selection statistics don't explain per-scene results.** Correlating per-scene EM differences (3-seed mean) with
  selection statistics gives |Spearman| ≤ 0.35 everywhere. The most notable: at ScanQA 23%, ρ(ΔEM, Δp90) = −0.22, so
  scenes where our typical gap is worse than CoVeR's lose more. At SQA3D 8%, ρ(ΔEM, Δfloor share) = −0.35.

---

## 5. Does the selection keep what the LLM uses?

![retained question-specific attention](figs/deep_dive/attention_retained.png)

2,432 probed questions: every question where CoVeR and our seed 0 disagree at some budget, plus 600 random per dataset.

| | ScanQA 9% | 14% | 23% | SQA3D 8% | 17% | 26% |
|---|---|---|---|---|---|---|
| K/N (random subset) | 0.090 | 0.140 | 0.230 | 0.080 | 0.170 | 0.260 |
| raw attention kept: CoVeR / ours | 0.095 / 0.093 | 0.146 / 0.144 | 0.237 / 0.235 | 0.083 / 0.082 | 0.171 / 0.170 | 0.256 / 0.255 |
| question-specific attention kept: CoVeR / ours / r128 | **0.104** / 0.098 / 0.100 | **0.163** / 0.156 / 0.158 | **0.267** / 0.255 / 0.256 | **0.094** / 0.089 / 0.086 | **0.196** / 0.187 / 0.185 | **0.295** / 0.285 / 0.283 |
| recall of the 50 most-attended tokens: CoVeR / ours | 0.110 / 0.098 | 0.160 / 0.149 | 0.254 / 0.229 | 0.088 / 0.076 | 0.149 / 0.138 | 0.224 / 0.203 |
| oracle: share held by the top 9% / 14% / 23% most-attended tokens (relevance study, 523 q) | 0.83 | 0.91 | 0.97 | 0.79 | 0.88 | 0.96 |

- **Every question-free method is at the random level.** What the LLM attends to for a given question is concentrated
  in ~9% of tokens (79–83% of the mass), but a selection that ignores the question can only keep about its K/N share.
- **CoVeR is consistently, slightly better** (4–8% relative) in every question group of both datasets, matching its
  better typical 3D coverage. Uniform 3D spreading is the best hedge when the question is unknown.
- **The margins are too small to decide individual answers.** On disagreement questions, the difference in kept
  question-specific attention barely predicts the winner: Spearman ≤ 0.13. The one visible effect is at ScanQA 23%,
  where ours wins 60% of the third where it keeps relatively more attention and 43% of the third where it keeps
  relatively less. This is the budget where our coverage deficit hurts.
- Image padding receives 22% (ScanQA) / 26% (SQA3D) of all visual attention, roughly in proportion to its share of
  tokens (constant patches; not a strong sink).

**LLM-free relevance signals vs what the LLM uses** (`scripts/deep_dive_rel.py`, 523 questions in 30 scenes: 258 ScanQA, 265 SQA3D):

| | Spearman with question-specific attention | question-specific mass kept by its top 9% / 14% / 23% | recall of top-5% attended tokens at 9% |
|---|---|---|---|
| uniform | 0 | 0.09 / 0.14 / 0.23 | 0.05 |
| DIEM-Q layer-0 relevance (ScanQA / SQA3D) | +0.036 / +0.026 | 0.086 / 0.125 / 0.192 (ScanQA) | 0.084 |
| SigLIP text–patch relevance (ScanQA) | **+0.239** | **0.394 / 0.479 / 0.592** | **0.381** |
| SigLIP text–patch relevance (SQA3D) | **+0.185** | **0.257 / 0.345 / 0.473** | **0.257** |
| oracle (the attention itself) | 1 | 0.83 / 0.91 / 0.97 | 1 |

The layer-0 projection used by DIEM-Q is no better than uniform at locating what the LLM's middle layers use. That
explains why DIEM-Q helped EM only through terser answers and lost CIDEr. SigLIP captures a real share, though weaker
on SQA3D, where the question is about the agent's situation rather than a named object.

---

## 6. Qualitative examples

Each figure shows the 4 views with the most question-specific attention: tokens kept by CoVeR (top), by ours (middle;
dropped tokens darkened), and the attention heatmap (bottom). Picks were pre-declared by pattern: the probed question
with the largest difference in kept attention.

| figure | question | GT | CoVeR | ours | q-attention kept CoVeR / ours | what it shows |
|---|---|---|---|---|---|---|
| ![](figs/deep_dive/qual_scanqa_2012_where_cover.png) | Where is the pillow? | on bed | on bed ✓ | bed ✗ | 0.18 / **0.26** | We kept *more* of the relevant region; the loss is wording |
| ![](figs/deep_dive/qual_scanqa_2012_what_cover.png) | What shape are the windows behind the desk? | square / rectangular | rectangular ✓ | rectangle ✗ | **0.47** / 0.26 | Coverage loss and wording together |
| ![](figs/deep_dive/qual_scanqa_787_what_dyn.png) | What color is the refrigerator? | silver | black ✗ | silver ✓ | 0.07 / **0.22** | Keeping the object's tokens fixes an attribute question |
| ![](figs/deep_dive/qual_scanqa_1225_how_dyn.png) | How many rectangular sections does the shelf have? | 4 | 6 ✗ | 4 ✓ | **0.31** / 0.12 | Right answer despite keeping less, i.e. noise |
| ![](figs/deep_dive/qual_sqa_1487_what_cover.png) | (facing the door) What is on the 7 o'clock of the door in front of me? | chair | chair ✓ | doorframe ✗ | **0.36** / 0.28 | Egocentric question; attention sits on the door region and its surroundings |
| ![](figs/deep_dive/qual_sqa_700_which_dyn.png) | Which is closer to me, the window or the backpack? | window | "The window is closer to me." ✗ | window ✓ | **0.23** / 0.13 | We win on wording despite keeping less |

---

## 7. Diagnosis

**Why it succeeds.**
1. *Attribute and count questions:* e-means in the decoder metric keeps appearance-distinct tokens (lower appearance
   error), so colours, materials and multiple instances survive compression. That is where the gains are consistent
   across seeds ("what color", "how many", "shape" at 14%).
2. *Small budgets:* at 8–9% the dynamic voxel's equal-mass prior gives a broad, gap-free spread (largest gap 0.45 vs
   0.62 m), and the answers are terse (EM-friendly).
3. *EM specifically:* our selections never trigger sentence-style answers (EM 0) and produce shorter phrases. That is
   about half of the EM gain at 9% and at SQA3D 8%.

**Why it fails.**
1. *Spatial and egocentric questions:* they need the layout and context around the referenced object. CoVeR's uniform
   3D sampling keeps that better (p90 gap 0.095 vs 0.122 m at 23%; more question-specific attention kept in every
   group). Mass-proportional e-means merges similar-looking surfaces and leaves typical gaps larger.
2. *CIDEr:* shorter answers with fewer landmarks lose CIDEr on long-reference "where" questions (−0.78 of the −0.98
   gap at 23%).
3. *Fundamentally:* question-free compression keeps ~K/N of what the LLM needs, whoever does it. Differences between
   question-free methods therefore move individual answers almost at random, and seed noise is the same size as the
   method effect. Better appearance or gap objectives don't move accuracy (|ρ| ≤ 0.35).

---

## 8. How to improve (ranked by evidence)

1. **Question relevance from a signal that actually tracks the LLM: SigLIP, not layer-0.**
   - Evidence: the attention mass is 79–83% concentrated in the top 9% of tokens, and question-free selection keeps
     only about 10% of it. SigLIP's top 9% keeps 26–39%; DIEM-Q's layer-0 relevance keeps 9%.
   - The earlier SigLIP runs used it only as a soft weight on e-means mass (`rel=sgL`: ±0.25 EM). A soft weight moves
     few tokens.
   - Proposal: a **focus set**. Reserve β·K tokens for the top SigLIP-relevant tokens, computed from the LLaVA tower
     features (`dense_from_llava`, no extra vision pass), as fixed centroids. Place the remaining (1−β)·K with the
     current coverage e-means.
   - β is chosen on a held-out split (not ScanQA val / SQA3D test). LLM-free, so within the rules.
   - Expected: helps "what" and attribute questions most. The risk is SQA3D, where SigLIP is weaker (ρ 0.19).
2. **Recover spatial coverage with CoVeR-style anchors at the target budgets.** Evidence: CoVeR keeps more
   question-specific attention in every group; our p90 gap is 25–30% worse; spatial groups never gain; at 23% scenes
   with a worse gap lose more. The `afps` mode (CoVeR's voxel + FPS selection for α·K tokens as frozen centroids,
   DIEM e-means for the rest) exists and looked promising on a SQA3D subset (n=1,045), but was never run at the target
   budgets or on full sets. Combine with item 1 (FPS anchors + SigLIP focus set + e-means).
3. **Remove the seed lottery.** Evidence: seeds share only a third to a half of their tokens, and seed-to-seed flips
   are 3–10× the method's net gain. Initialise e-means deterministically from the FPS points of item 2: no randomness,
   coverage-friendly start. Expected mean effect is about 0, but results become reproducible and claims robust.
4. **Report EM together with CIDEr/ROUGE, and expect EM-only wins to be partly wording.** About half the EM gain at 9%
   and at SQA3D 8% is wording-only. A reviewer comparing to CoVeR's CIDEr will see the 23% gap. This is not a method
   change; it is about which claims are safe.
5. **Stop investing in the question-free representation objective itself.** The exact metric beat r128 by less than
   the seed noise. Lower appearance error and smaller gaps don't predict accuracy. The next unit of effort is better
   spent on items 1–2.

Caveats: the attention diagnostic is mean attention at four middle layers; attention is an imperfect proxy for use.
The relevance study covers 523 questions in 30 scenes. Wording-only detection is a heuristic (content-word
containment, number words = digits). No mesh/instance labels exist locally for the evaluation scenes, so object-level
coverage could not be measured directly.

---

# Deep dive 2: why DIEM-exact + dynamic voxel + SigLIP focus fails on SQA3D (2026-11-29)

Method: `…:avox=0.4:foc=0.25:fsrc=llava:ftxt=full` (25% of the budget = top SigLIP text–patch tokens, frozen as e-means
centroids). Scripts: `scripts/deep_dive_focus_pred.py` (predictions, 3 seeds, all 6 budgets),
`scripts/deep_dive_focus_sel.py` (component outputs on 418 ScanQA + 341 SQA3D probed questions); the peakedness
study's raw output is `results/deep_dive/focus_peak.json`.

## 1. Accuracy effect of the focus set (vs the same method without it; 3 seeds)

| | ScanQA 9 / 14 / 23% | SQA3D 8 / 17 / 26% |
|---|---|---|
| EM | +0.20 / −0.04 / +0.04 | **−1.16** / −0.02 / **−0.64** |
| CIDEr | +1.51 / +0.67 / +1.06 | – |
| groups gaining in every seed | "what color" (all budgets), "where" (23%) | ego "what" at 17% only |
| groups losing in every seed | "what (spatial relation)" at 14% | yes/no (all budgets), "which" (8%), egocentric and not (8%, 26%) |
| answer words, focus vs no focus | 1.55 vs 1.50 · 1.52 vs 1.44 · 1.46 vs 1.43 | **1.52 vs 1.11** · 1.40 vs 1.16 · 1.19 vs 1.09 |
| net vs no focus (seed 0): all / excluding wording-only flips | – / −20 → −21 / −2 → −2 | **−31 → −15** / +3 → +3 / −28 → −22 |

At SQA3D 8% about 3% of answers become chatty multi-sentence replies ("Based on the image, it appears that you are
standing in a ro…" instead of "no"), concentrated in "if…", "can…", "which…" questions. That is half of the 8% loss.
Without the focus set, dynamic voxel never produces sentence-style answers (0.0%), while CoVeR does (1.8%).

## 2. What the focus set contains

| | ScanQA 9 / 14 / 23% | SQA3D 8 / 17 / 26% |
|---|---|---|
| question-specific attention kept, CoVeR / no focus / **focus** | 0.10 / 0.10 / **0.22** · 0.16 / 0.15 / **0.30** · 0.27 / 0.25 / **0.41** | 0.10 / 0.09 / **0.15** · 0.20 / 0.19 / **0.27** · 0.30 / 0.29 / **0.37** |
| … by the focus tokens alone (2–6% of tokens) | 0.17 / 0.22 / 0.29 (7.6× / 6.4× / 5.2× uniform) | 0.10 / 0.16 / 0.22 (4.9× / 3.8× / 3.3×) |
| 3D p90 gap (m), focus vs no focus | 0.238 vs 0.231 · 0.184 vs 0.182 · 0.134 vs 0.133 | 0.203 vs 0.202 · 0.131 vs 0.133 · 0.100 vs 0.101 |
| focus tokens with a cross-view duplicate (≤ 0.1 m) | 27% / 30% / 33% | 20% / 27% / 33% |
| overlap of the full-text focus set with situation-only / question-only SigLIP focus | – | 66% / 33% · 71% / 42% · 74% / 48% |

- **The focus set does its job everywhere.** It keeps 1.3–2.2× more of the LLM's question-specific attention at almost
  no coverage cost. So the SQA3D loss is not "the relevant tokens are missing".
- **On SQA3D, SigLIP's picks follow the situation text** (two-thirds of the focus set = the situation's landmarks). The
  LLM attends to different places for situation words than for question words (Spearman +0.22 between the two).
- **A third of the focus tokens are cross-view duplicates** of the same 3D spot.
- **SigLIP's confidence (peakedness of its relevance map) predicts attention capture** (Spearman +0.63 ScanQA, +0.48
  SQA3D; SQA3D questions are less peaked, median top-2.25% z 2.55 vs 2.75). **It does not predict the accuracy effect**
  (Spearman +0.02 / +0.07), so a per-question confidence gate would not fix SQA3D.

## 3. Diagnosis

1. On object questions (ScanQA "what color", "where") more question-relevant tokens mean better answers and longer,
   CIDEr-friendly phrasing.
2. On situated / layout questions (SQA3D yes/no, "which", "if/can"), keeping more of the LLM's attention does not help.
   The extra tokens mostly depict the situation's landmarks, and at small budgets they tip the LLM out of short-answer
   mode (chatty replies, EM 0). The answer depends on egocentric layout reasoning, not on seeing the named landmark
   better.
3. Attention retained is not accuracy: the same lesson as in Deep dive 1, now with a 1.3–2.2× retention increase.
