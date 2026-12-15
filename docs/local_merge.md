# Per-view local merge (P5)

Training-free compression for LLaVA-OneVision (Qwen2-7B) on multi-view ScanQA. Inside each view, spatially adjacent patches that have similar SigLIP features are merged until the view’s quota is filled. The language model receives the mean projector feature of each group, written at one patch of that group.

Evaluated on ScanQA v1.0 val, 4,675 questions, 12 uniformly sampled frames per scene. Each frame is 27×27 = 729 patches. Twelve frames are 8,748 visual tokens before compression. Accuracy is exact match of the generated answer against any ground-truth string (EM@1). Budgets used here: 3,499 tokens (40%) and 1,225 tokens (14%).

## Method

CoVeR back-projects every patch with depth and camera pose, keeps one representative per occupied voxel, and fills the rest of the budget with farthest-point sampling. The kept tokens are original patch features spread out in 3D. Every view does not receive the same number of tokens.

P5 does not use 3D spread and does not read the question. Depth is used only to drop patches with no valid depth (padding and holes). The remaining patches of each view are merged on the image grid.

```text
views[12], budget K

for each view:
    q ← equal share of K          # 291 or 292 at K = 3499; about 102 at K = 1225
    groups ← one group per depth-valid patch
    while more than q groups remain:
        among 4-neighbors (right, down) whose groups differ,
        merge the most similar pair, each group at most once per round
        similarity = cosine(mean SigLIP feature of group A, mean of group B)
    for each remaining group C:
        j* ← patch in C closest in cosine to the mean SigLIP feature
        write mean projector feature of C into patch j*
        drop the other members
emit kept patches in raster order, view by view
```

Only right and down edges are stored. After earlier merges, two groups are adjacent when any original edge still connects them. A round is a greedy matching: the highest cosine first, and a group is used only once, so means are recomputed before the next round.

The anchor and the emitted vector are different features. Similarity and the anchor use SigLIP, before the projector. The vector the language model sees is the mean of the projector features of the group, at the anchor’s raster position. Other members are removed. Text tokens and the per-view newline are unchanged.

Equal quotas at \(K = 3499\) and 12 views are 291 or 292 tokens per view. At \(K = 1225\) the same rule gives about 102 per view.

## What was measured

Selector time is only the merge. Vision-tower and projector time sit in the generate time, as they do for CoVeR. Generate time excludes the first question.

| Setting | What was compared | Accuracy | Generate |
|---|---|---|---|
| P5, \(K=3499\), 10 questions × 20 scenes | 67/200 vs CoVeR 61/200 | 0.335 vs 0.305 | ~1.09 s before the speedup, ~0.62 s after |
| P5, \(K=3499\), next 20 scenes, same 10-per-scene cut | 36/200 vs CoVeR 37/200 | 0.180 vs 0.185 | ~1.08 s |
| P5, \(K=3499\), val questions 400–600 | 67/200 vs CoVeR 65/200 | 0.335 vs 0.325 | ~1.08 s |
| P5, \(K=3499\), val prefix of 1,845 | 573/1845 vs CoVeR 586/1845 | 0.311 vs 0.318 | ~0.62 s |
| P5, \(K=3499\), val prefix of 2,553 | 716/2553 vs CoVeR 725/2553 | 0.281 vs 0.284 | ~0.62 s |
| P5, \(K=1225\), val prefix of 851, run still going | running 0.335 vs CoVeR 281/851 | 0.335 vs 0.330 | ~0.36 s |
| CoVeR, \(K=3499\), full val | 1360/4675 | 0.291 | 702 ms |
| CoVeR, \(K=1225\), full val | 0.275 | 0.275 | 368 ms |

The 10-per-scene slice is the one on which P5 first looked better (67 vs 61). That cut does not predict the consecutive validation file. On the consecutive 40% prefixes, P5 is behind CoVeR by 13 questions at 1,845 and by 9 questions at 2,553. The 40% P5 run was not saved to completion.

At 14% the consecutive prefix at question 851 was ahead of CoVeR by about four questions (running 0.335 vs 0.330). By question 2,363 that lead was gone: running EM 0.2785 against roughly 0.280 for CoVeR 14% on the same prefix. The run was stopped there, so there is no finished 14% number, and the early lead did not survive the hard middle scenes (questions ~1,600–2,600).

After the merge was rewritten as batched tensor ops, anchors and averaged features matched the previous implementation (maximum absolute difference 0 on a full-size check). The first eight answers of `scene0011_00` matched the earlier P5 file. Selector time fell from about 490 ms to about 15 ms. Generate time at 40% fell to about 0.62 s, against about 0.70 s for CoVeR.

## Checks that did not raise accuracy

**Depth-boundary merge score (`p5b`).** Same merge, with the pair score
\(S(A,B)=\cos(\bar f_A,\bar f_B)-\lambda B(A,B)\), where \(B(A,B)\) averages a
per-edge soft boundary \(b_{ij}=\mathrm{clip}((g_{ij}-\tau_v)/\tau_v,0,1)\),
\(g_{ij}=|\log d_i-\log d_j|\) on patch median depths, and
\(\tau_v=\mathrm{median}(g)+3\,\mathrm{MAD}(g)\) per view. On real frames about
80% of edges get \(b=0\) and 10–15% saturate at 1, so the term is selective: a
table edge against a far background blocks that merge. At \(\lambda=1\),
\(K=3499\), the full-val run reached question 1,635 before being stopped:
running EM 0.3254 against CoVeR's 541/1635 = 0.3309 on the same questions.
Better than plain P5 (behind by 13 at question 1,845), still behind CoVeR by
about 9.

**CoVeR-style per-view quotas (`p5v`).** The `p5b` merge, with each view's
quota proportional to how many voxel skeletons it wins in CoVeR's stage-1
voxelization (computed from depth and pose, no FPS loop; this proxy correlates
0.89–0.96 with CoVeR's true per-view allocation, which is far from equal —
58 to 170 tokens per view at \(K=1225\)). On val[:400]: 136/400 vs CoVeR's
140/400 (8 wins, 12 losses, \(p=0.503\)). Selector 24 ms, generate 636 ms.
Copying CoVeR's allocation does not copy CoVeR's accuracy; the loss comes from
which patches survive inside each view, not only how many.

**Same groups, original feature instead of the mean.** P5-anchor keeps the identical partition and anchor and writes the anchor’s own projector feature. On the second 20-scene slice, mean and anchor were both 36/200. CoVeR was 37/200. Answers differed on 39/200 questions, so the feature swap reached the model, and exact match did not move. The 40% gap is not fixed by undoing the average.

**Same merge, budget moved by projector error (`p5q`).** Each view still uses this merge. Spare tokens go to the view where undoing the next merge removes the most projector squared error. Every view starts at \(K/(12 \times 4)\) tokens (72 at \(K=3499\)). On val questions 0–400, `p5q` was 138/400 and CoVeR was 140/400 (8 wins, 10 losses, exact McNemar \(p = 0.815\)). Selector time was 48 ms and generate time was 668 ms. A flat view versus a textured view did move the quota (50 vs 350 in a two-view check). That reallocation did not raise exact match.

## Cross-view dedup (`p5x`): the variant that holds CoVeR's accuracy

Every variant above compresses each view independently, so twelve views of one
room re-encode the same surfaces twelve times. CoVeR's advantage at 40% is
that its voxel pass removes exactly that cross-view redundancy. `p5x` brings
that into the merge:

1. Inside each view, the `p5b` boundary-aware merge runs to a looser budget of
   \(\alpha K/B\) components (\(\alpha=2\): about 583 per view at \(K=3499\)).
2. Each component is placed in 3D at the mean back-projected position of its
   member patches.
3. One voxelization over all components (voxel size binary-searched so about
   \(K\) voxels are occupied) keeps the largest component per voxel; the kept
   set is trimmed or topped up to exactly \(K\). The kept token is still the
   component's mean projector feature at its in-view medoid patch.

A view that only repeats what another view already covers loses its tokens to
that view (in a synthetic check, a duplicated view's quota went to zero).

Measured at \(K=3499\), \(\lambda=1\), \(\alpha=2\), against the CoVeR full run:

| Slice | p5x | CoVeR | Wins/Losses | McNemar p |
|---|---|---|---|---|
| val[0:400] | 139/400 | 140/400 | 5 / 6 | 1.0 |
| val[400:800] (validation slice) | 140/400 | 141/400 | 5 / 6 | 1.0 |
| combined | 279/800 | 281/800 | | |

Selector 8 ms (vs CoVeR ~103 ms), generate ~620 ms (vs ~700 ms). The dedup is
cheaper than plain P5's selector because each view stops merging earlier. This
is a statistical tie on accuracy at about 12% lower end-to-end latency, on 800
consecutive questions. It does not beat CoVeR on exact match; full-val runs at
both budgets are needed before claiming parity beyond these 800.

## Question-conditioned selection over components (`p5s`, untested)

Three question-agnostic selectors (CoVeR, qsel at 3499, `p5x`) land within
noise of each other at 40%: coverage alone has hit its ceiling. The only
selector in this repo that beats CoVeR anywhere is qsel's layer-20 question
probe, which wins at K=1225 and 787 — at the cost of running 20 LLM layers
over all 8,748 patches. A SigLIP text-encoder shortcut was tested and is dead:
question-to-patch cosine maps are noise (correlation 0.71 between unrelated
queries), because SigLIP aligns text only with its pooled image embedding.

`p5s` keeps the probe but shrinks its input. Pass 1 builds the `p5x` component
set at `probe_mult`·K (default 2K) and runs the probe over those components —
about 2,500 tokens at K=1225 instead of 8,900, roughly 3.5× cheaper. Pass 2
keeps the top K components by question attention (global ranking, qsel's
winning rule) and answers. Vision features are shared between passes. Nothing
is dropped before the question sees it: every patch is summarized inside some
component in the probe.

Smoke-tested at K=1225, probe layer 20: probe sequence 2,490 tokens, kept
1,225, wall time 0.55–0.68 s per question — probe included, still under
CoVeR-40%'s 0.70 s. Accuracy is unmeasured; no claim until it is scored on
consecutive validation slices.

## Why 14% and 40% disagree

At 14% the merge is forced to absorb most of each view. Similar neighbors are pooled instead of dropped, which is the case where keeping a summary can beat a geometric subset.

At 40% the merge stops earlier. It only joins the most similar neighbors, and the kept set is still an equal-quota partition of the image grid. CoVeR, on the same budget, spends tokens where the scene is spread out in 3D, so a cluttered view can receive more than a blank one, and the kept features are the original patches. Those two sets are different. On the consecutive 40% prefixes, CoVeR’s set answers more questions exactly.

Moving the quota with projector reconstruction error was the direct attempt to copy that imbalance without a 3D farthest-point step. It did not beat CoVeR on questions 0–400.

## Limitations

- P5 has no finished full-val number. At 40% the consecutive prefixes are behind CoVeR. At 14% the early lead (+4 questions at 851) was gone by question 2,363.
- Six variants of the merge have now been scored against CoVeR on consecutive validation questions, and none beat it on exact match: plain P5 (−13 at question 1,845), anchor-instead-of-mean (tie with mean, both one behind CoVeR on the holdout 200), error quotas `p5q` (−2 on val[:400]), depth-boundary score `p5b` (−9 at question 1,635), boundary plus CoVeR-style geometric quotas `p5v` (−4 on val[:400]), and cross-view dedup `p5x` (−1 on val[:400] and −1 on val[400:800]). `p5x` is the only one that reaches a statistical tie, and it does so at lower latency; the rest are consistently though not significantly behind.
- The 10-question-per-scene screen overstated the method. A gain there is not evidence of a gain on the validation file in order.
- Equal quotas cannot give a detailed view more tokens than an empty one. Error-based quotas can, and on questions 0–400 they still did not beat CoVeR. Reconstruction error is not exact-match utility.
- Groups cannot cross views. The same object seen twice is compressed separately, so duplicate views keep duplicate tokens.
- The merge only joins 4-neighbors. A small object that is similar to its surround is merged into that surround once the budget gets tight. A small object that is dissimilar stays, but only inside its own view’s quota.
- Similarity is cosine of SigLIP means. The stored vector is a projector mean. The anchor test says swapping that vector for the original patch does not move exact match, so changing the stored vector further is the wrong lever.
- Averaged projector features are not features the projector was trained to emit as single patches. The anchor experiment did not show that this shift is what costs exact match, and it also did not show that the average adds any.
- There is no question conditioning. A patch is kept because its neighborhood is hard to merge, not because the question asks about it.
- Selector time is no longer the limit. At 40% it is about 15 ms, and the remaining generate time is the language-model forward on \(K\) tokens. Beating CoVeR at 40% requires a different kept set, not a faster implementation of this merge.
