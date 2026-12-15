# Question-conditioned token selection (qsel)

Training-free pruning for LLaVA-OneVision (Qwen2-7B) on multi-view ScanQA. The kept set is the visual patches the question attends to, instead of a question-agnostic 3D cover of the scene.

Evaluated on ScanQA v1.0 val, 4,675 questions, 12 uniformly sampled frames per scene. Each frame contributes 27×27 = 729 patches. Twelve frames are 8,748 visual tokens before pruning. Accuracy is exact match of the generated answer against any ground-truth string (EM@1).

## Method

CoVeR never reads the question. It back-projects every patch with depth and camera pose, keeps one representative per occupied voxel, and fills the rest of the budget with farthest-point sampling, so the kept tokens cover the scene in space. One forward pass answers the question.

qsel never reads depth or pose in the setting that won. It spends one probe pass to score patches by question attention, keeps the top of that ranking, and answers in a second pass on only those patches.

```text
views[12], question, budget K, probe layer L = 20

feats = mm_projector(vision_tower(views))          # (12, 729, d)

# same layout the model normally sees:
#   [view 0 patches + newline] ... [view 11 patches + newline] + question
seq = build_sequence(feats, question)              # about 8,900 tokens

h = run layers 0 .. L on seq                       # stop inside layer L

# attention at layer L, from every question token to every earlier token,
# averaged over heads and over the question tokens
score[patch] = mean softmax(q_question · k_patch / sqrt(d))
score[black padding patches] = -inf               # constant pixels never compete

keep = top K patches by score                      # any view

seq' = build_sequence(feats[keep] + one newline per view, question)
answer = generate(seq')                            # all 28 layers, greedy
```

The probe does not generate the answer. The second pass is a fresh forward: the kept tokens are re-encoded in the shorter context, and the probe's hidden states are discarded. The vision-tower features are shared between the two passes of one question.

**Probe layer.** Qwen2-7B has 28 layers. `L` is the layer whose attention is read. Layer 20 is the one that won. Layer 14 matches CoVeR and does not beat it. Averaging layers 14, 20, and 24 does not beat layer 20 alone.

**global and viewnorm.** Raw attention is biased by position: later frames systematically receive more attention. `viewnorm` divides each frame's scores by that frame's total attention before the global top-K, so a patch is kept because it stands out inside its own frame. `global` ranks all 8,748 patches by raw attention. On the full val set `global` is the better of the two.

**Optional coverage seed.** `--qsel_cov_ratio 0.5` first reserves half the budget for a CoVeR voxel-and-FPS subset, then fills the rest by attention. This is the only qsel variant that uses depth and pose. It tied pure attention ranking at 1,225 tokens.

Recommended command:

```bash
python scripts/eval_scanqa.py \
  --method qsel --visual_token_num 1225 \
  --qsel_layers 20 --qsel_alloc global
```

## Results

CoVeR numbers below are a rerun with the corrected resize-and-pad intrinsic (`--fix_intrinsic on`), on the same 4,675 questions. The original CoVeR run at 3,499 tokens (`results/ours_40%.jsonl`, paper intrinsic) is EM@1 0.2886.

| tokens | budget | CoVeR | qsel, layer 20 | paired vs CoVeR |
|---|---|---|---|---|
| 787 | 9% | 0.2642 | **0.2787** (viewnorm) | +68 net, p = 0.003 |
| 1,225 | 14% | 0.2749 | **0.2898** (global) | +70 net (261 wins / 191 losses), p = 0.001 |
| 3,499 | 40% | **0.2909** | 0.2898 (global) | −5 net (110 / 115), p = 0.79 |

qsel at 1,225 tokens matches CoVeR at 3,499 tokens (0.2898 vs 0.2909) with 35% of the tokens. Both 1,225 and 3,499 qsel get exactly 1,355 / 4,675 questions right.

Raising qsel's budget from 1,225 to 3,499 changes the answer on 903 questions and splits them evenly: 122 newly correct, 122 newly wrong (p = 1). The same step for CoVeR is +75 net (212 gains, 137 losses, p < 0.001): 1,285 correct at 1,225 tokens, 1,360 at 3,499.

From 787 to 1,225, qsel does improve: +52 net (153 gains, 101 losses, p = 0.001).

Ablations at 1,225 tokens, all layer 20 unless noted:

| variant | EM@1 | net vs CoVeR at 1,225 | p |
|---|---|---|---|
| global | **0.2898** | +70 | 0.001 |
| viewnorm + 50% CoVeR seed | 0.2888 | +65 | 0.002 |
| layers 14+20+24, viewnorm | 0.2849 | +47 | 0.024 |
| viewnorm | 0.2826 | +36 | 0.094 |
| layer 24, viewnorm | 0.2824 | +35 | 0.089 |
| layer 14, viewnorm | 0.2747 | −1 | 1.0 |

Generation time, averaged over the val set, first sample excluded:

| tokens | CoVeR | qsel, layer 20 |
|---|---|---|
| 787 | 0.31 s | 1.14 s |
| 1,225 | 0.37 s | 1.20 s |
| 3,499 | 0.70 s | 1.48 s |

The probe is 20 layers over all 8,748 tokens. It dominates the time. The answer pass itself is the same cost as CoVeR at that budget.

## Limitations

**No gain past 1,225 tokens.** qsel fills the budget in attention order. The first 1,225 patches are the ones the question looks at. Patches ranked 1,226–3,499 are mostly more of the same object. They repeat information the model already has, and that repetition helps and hurts equally often. CoVeR's extra tokens over that range are the farthest points in the room, which is why CoVeR still climbs from 0.2749 to 0.2909 while qsel stays at 0.2898.

**It does not beat CoVeR at 40%.** Global and viewnorm are statistically the same there (0.2898 vs 0.2883, net +7, p = 0.58), and both tie CoVeR at 0.2909. The headroom is small: on a 500-question subset the full 8,748-token model scored 0.266, below CoVeR at 3,499 (0.292). Keeping more tokens is not free accuracy.

**The 9% result is not the winning configuration.** The 787-token run uses viewnorm. Global, which won at 1,225, was not run at 787.

**The probe assumes this prompt layout.** Scores are read from the text tokens that follow the last image token. A template that interleaves text and images, or that puts the question first, would score the wrong rows.

**Attention is position-biased.** Later frames receive more attention because of causal masking and RoPE. viewnorm removes that and lost to global on the full set, so the winning ranker still prefers late frames. Whether that preference is the scene or the position is not separated.

**It is slower than CoVeR at every budget measured.** About 3× at 1,225 tokens and 2× at 3,499. Nothing is cached across the questions of one scene, so every question pays the full probe. The two passes also cannot share key-value state: the kept tokens occupy new positions in a shorter sequence.

**One benchmark.** All of the numbers above are ScanQA val with 12 uniform frames. SQA3D and OpenEQA were not run. The 12-frame sampling barely overlaps in 3D (a surface point is typically seen by about one of the other eleven views), which is why a cross-view correspondence merge cannot reach these budgets either; qsel does not depend on that overlap, and it has not been tested on a denser view set where the overlap exists.
