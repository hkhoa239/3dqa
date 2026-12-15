# Ranking visual tokens like the LLM's attention, without running the LLM: survey and plan

Date: 2026-11-29. Goal: get the selection quality of EMQ-prefill (it runs ~20 LLM layers over all 8,748 visual tokens
to read question→visual attention, the strongest but slowest and rule-breaking variant) **without running the target
LLM on visual tokens before selection**. Training-based methods allowed; training-free preferred.

## 0. What we already know from our own measurements (`docs/deep_dive.md`)

| signal (LLaVA-OV-7B, layers 8/12/16/20 question-specific attention as target) | runs target LLM? | Spearman | share of question-specific attention kept by the signal's top 9% |
|---|---|---|---|
| uniform / any question-free selection (CoVeR, ours) | no | 0 | 0.09–0.10 |
| layer-0 projections, parameters only (DIEM-Q) | no | 0.03 | 0.09 |
| SigLIP text–patch (LLaVA tower + SigLIP head) | no (auxiliary SigLIP) | 0.19–0.24 | 0.26–0.39 |
| the attention itself (EMQ-prefill) | yes, 20 layers | 1 | **0.80** |

The target is very concentrated (top 9% of tokens hold 80% of it), so a good predictor has a lot to gain. Hand-made
LLM-free signals reach only a third to a half of the way.

## 1. Survey

### A. Training-free, no target-LLM layers

| method | signal | question-aware | notes / relevance |
|---|---|---|---|
| **CDPruner** ([2506.10967](https://arxiv.org/pdf/2506.10967)) | instruction-conditioned similarity inside a determinantal point process (DPP) | yes | relevance × diversity in one objective; it is our "focus set + coverage" in a single DPP. Uses CLIP-space similarity, so it has the same signal ceiling as our SigLIP focus |
| **ReDiPrune** ([2603.24680](https://arxiv.org/pdf/2603.24680)) | query relevance + diversity, before the projector | yes | same family as CDPruner |
| **LiteLVLM / "CLIP tricks you"** ([2605.13178](https://arxiv.org/pdf/2605.13178), ICML 2026) | *reversed* CLIP visual–text similarity | yes | referent tokens often have *low* raw CLIP similarity. AnchorPrune and ST-Pruner (local code survey) also negate it. Our SigLIP value-path signal correlates positively (+0.2), so the sign depends on which features are used |
| dense CLIP alignment (MaskCLIP, [NACLIP](https://arxiv.org/pdf/2404.08181.pdf), [ProxyCLIP](https://arxiv.org/pdf/2408.04883v1), [SC-CLIP](https://arxiv.org/html/2411.15869v3), [LHT-CLIP](https://arxiv.org/html/2510.23894v1)) | training-free edits to the last layers for better patch–text localization | yes | could raise our SigLIP signal. Shown for CLIP; untested on SigLIP. Our ClearCLIP-style SigLIP variant failed (ρ ≈ 0) |
| [CLS]/pooling saliency: **VTC-CLS** ([2412.05819](https://arxiv.org/html/2412.05819v1)), FasterVLM, VisionZip, **VisPruner** ([2412.01818](https://arxiv.org/pdf/2412.01818)) | vision-encoder attention | no | question-free saliency; our `sal` variant tied CoVeR |
| layer-0 LLM embedding similarity (AnchorPrune's Qwen path; our DIEM-Q) | projected visual tokens vs LLM word embeddings, zero layers | yes | **measured useless for us (ρ 0.03)**. Literature agrees that shallow-layer text–visual signals are noisy or positionally biased (VisPruner; MAP's layer-0 analysis) |
| **SGL** ([2412.03324](https://arxiv.org/abs/2412.03324), CVPR 2025) | attention of a *small VLM* (InternVL2-2B) as proxy for the large one (InternVL2-26B) | yes | training-free, but runs a small LLM before selection. For us that would be LLaVA-OV-0.5B (same tower family). **Rule boundary** (it is an LLM, just not the target), adds a model, costs roughly 1/10 of the 7B prefill |

### B. Run part of the target LLM (excluded by our rule; for context)

FastV (layer-2 attention), SparseVLM, PDrop, HAP, GeoGR's GroupRoute, LearnPruner stage 2 (layer 12),
**TwigVLM** ([2503.14075](https://arxiv.org/abs/2503.14075), ICCV 2025: a trained "twig" block grown from an early layer of
the frozen VLM, whose attention ranks tokens), SGL's pruning step, and our EMQ-prefill. Common finding: attention
becomes reliable only from about layer 8 on (LearnPruner: over 95% of baseline from layer 8;
[VisPruner](https://arxiv.org/pdf/2412.01818): positional bias fades after about layer 10). That is why cheap
early-layer probes don't work.

### C. Training-based, no target-LLM layers before selection

| method | predictor input | architecture / training | where it prunes | reported |
|---|---|---|---|---|
| **MAP: Learning to Predict Middle-Layer Attention** ([2608.06411](https://arxiv.org/abs/2608.06411)) | **projected visual tokens + the LLM's own word embeddings of the question** (the same inputs as our DIEM-Q) | two modality MLPs → W_Q, W_K with RoPE (no value path); **KL to one middle layer's text→vision attention**. The teacher layer is chosen per sample (QCTS) as the layer whose attention differs most, by Jensen–Shannon divergence, from a generic reference question's. MLLM frozen | **before LLM layer 1**, then a greedy orthogonal-residual diversity term | LLaVA-1.5-7B at 32 tokens (5.6%): 96.6% relative, above LearnPruner 94.8%, CDPruner 94.3%, VisionZip 88.3%. LLaVA-NeXT-7B at 5.56%: 97.5%. Qwen2.5-VL-7B at 10%: 95.2% (FastV 79.4%). 7.44× LLM-prefill speedup. Code: not stated |
| **LearnPruner** stage 1 ([2604.23950](https://arxiv.org/abs/2604.23950), ICLR 2026) | vision-encoder features | 0.53M-param MLP keep/prune head, straight-through estimator, next-token loss on 10% of LLaVA-665K | stage 1 before LLM (question-free); stage 2 inside the LLM at layer 12 | LLaVA-1.5-7B 32 tokens: 94.8%; Qwen2.5-VL-7B 142 tokens: 94.1% |
| LVPruning ([2501.13652](https://arxiv.org/html/2501.13652v2)) | vision tokens as queries over text | small cross-attention modules inside the LLM, base frozen | inside the LLM | – |
| QTSplus ([2511.11910](https://arxiv.org/html/2511.11910v2)) | text→vision cross-attention selector plus budget controller | trained with a Gumbel straight-through gate (budget objective, not distillation) | before the LLM (long video) | up to 89% fewer vision tokens |
| LLaVA-Mini ([2501.03895](https://arxiv.org/abs/2501.03895)), TRIM, Q-Former-style compressors | – | retrain or fine-tune the MLLM | – | change the model; not comparable to frozen LLaVA-OV |

3D-specific 2026 work found ([SeGPruner](https://arxiv.org/pdf/2603.29437), [online geometry-aware pruning](https://arxiv.org/pdf/2607.04079),
[Geo3DPruner](https://arxiv.org/html/2604.18260v1), [HiSC](https://arxiv.org/pdf/2608.04610),
[Efficient3D](https://arxiv.org/pdf/2604.02689), CoVeR) is question-free or uses vision saliency. None predicts the LLM's
question attention, so a distilled predictor would be new in the 3D-QA setting.

## 2. What fits our setting, ranked

1. **MAP-style distilled attention predictor (training-based, best expected).**
   - *Why:* it learns exactly what our parameter-only DIEM-Q tried to compute: question attention from layer-0 inputs
     (projected tokens x_i, LLM word embeddings of the question). MAP shows a small learned nonlinear map recovers the
     middle-layer attention well enough to beat CDPruner, LearnPruner and VisionZip at 5–10% retention, on three
     backbones.
   - It uses only LLaVA's own components. No SigLIP text tower, so it also removes the auxiliary-model objection.
     It trains on our own question styles, including SQA3D situations, where SigLIP fails.
   - *Inference cost:* two MLPs over 8,748 × 3584 inputs plus one attention: about 1–3 ms, no LLM layers.
   - *Training data:* all 562 ScanQA-train and 518 SQA3D-train scenes have frames, depth and pose in
     `data/scannetv2/frames_square`. Sample 12 views as the evaluation frames are sampled; 25.6k + 26.6k questions.
     No answers needed (self-distillation).
   - *Teacher:* the frozen LLaVA-OV-7B question-specific attention, layers 8–20, as in our deep dive (or MAP's
     per-sample layer choice). Visual tokens precede the question, so one visual pass per scene plus one short
     question pass per question: roughly 15–30 GPU-min for ~20k questions. That reuse is offline training data,
     not inference.
   - *3D twist (ours):* add each token's 3D position from depth and its view/raster position (MAP uses RoPE over
     sequence positions) as predictor inputs.
   - *Use:* replace SigLIP as the relevance source of our focus set (or as e-means weights). Same e-means coverage for
     the rest.
   - *Evaluation path:* agreement with the teacher on held-out SQA3D val / ScanQA val questions (ρ, kept attention
     share) before any accuracy run; then 6 budgets × 3 seeds.
   - *Caveat:* trained per backbone (portability cost); CoVeR is training-free; ScanQA has no held-out split with frames
     for model selection beyond training-set validation.
2. **Better training-free text–patch relevance.** Dense-alignment edits for SigLIP (NACLIP-style neighbourhood
   attention, SC-CLIP-style anomaly-token calibration), object-word prompts, CDPruner-style conditional DPP that folds
   relevance and diversity together. Expected: modest gains over ρ ≈ 0.2. Unlikely to fix SQA3D's situated questions.
3. **Small-VLM proxy (SGL with LLaVA-OV-0.5B).** Training-free and likely strong, but it runs an LLM (a small one) on
   all visual tokens before selection. That breaks the spirit of our rule and costs roughly 30–60 ms on 8,748 tokens.
   Needs your ruling.
4. **Question-only pass through the target LLM** (deep queries from the question tokens alone, keys from layer-L
   weights on raw visual embeddings). Cheap, but likely close to layer-0's failure because the visual side stays
   uncontextualized. Needs your ruling.

**Recommendation:** item 1. It is the only option backed by published evidence of near-oracle selection without LLM
layers, and its input/cost profile matches our pipeline: the projected tokens are already computed and DIEM uses the
same layer-0 space.
