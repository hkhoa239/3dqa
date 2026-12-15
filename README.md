# 3dqa: training-free visual-token pruning for multi-view 3D question answering

This repository holds the code for question-free and question-guided pruning of the visual tokens that a frozen
vision-language model receives from 12 RGB-D views of a scene. Experiments use ScanQA and SQA3D on LLaVA-OneVision-7B,
with a port to Qwen3-VL-4B.

## Methods

- **DIEM** (decoder-induced e-means): question-free selection. Tokens are clustered with weighted e-means in a joint
  space of 3D position and a metric derived from the decoder's layer-0 parameters, and each cluster's medoid is kept.
  See `docs/diem_math.md` and `docs/emq_math.md`.
- **ZnC** (zoom-then-cut): a cached question-free DIEM prefix, then a question-only *peek* at layer 16. The peek's
  attention drives a water-filling *zoom* that adds tokens from the most-attended clusters. Finally, CORA's
  question-attention *cut* keeps half the pool at layer 16, matched in compute to CORA.
  See `papers/proposal_peek_zoom.md`, `docs/pnz_math.md`, `docs/znc_fast.md` and `docs/znc_qwen.md`.

## Layout

| Path | Contents |
|---|---|
| `scripts/` | Evaluation and analysis: `eval_znc.py` (LLaVA-OV), `qwen_znc.py` (Qwen3-VL-4B), `emq_lab.py`, `bench_znc.py`, reports |
| `LLaVA-NeXT/` | LLaVA-NeXT at upstream commit `bce12e4`, with our modules in `llava/model/` (`emeans.py`, `diem.py`, `two_level.py`, `peek_zoom.py`, `vda.py`, ...) and CoVeR's changes to `llava_arch.py` / `llava_qwen.py` |
| `CoVeR.patch` | CoVeR's original patch to LLaVA-NeXT (`README_CoVeR.md`) |
| `logs/*.sh` | Detached launchers for each experiment |
| `docs/`, `papers/*.md` | Method write-ups, proofs, analyses, proposals and the test-evaluation log (`docs/test_eval_log.md`) |
| `files/` | Scene-ID lists used by the frame-sampling scripts |

## Environments

- **LLaVA-OV runs:** Python 3.10, torch 2.1.2 (CUDA 12.1), transformers 4.40 dev, with `LLaVA-NeXT` installed in
  editable mode (`pip install -e LLaVA-NeXT`).
- **Qwen3-VL runs:** a separate environment with torch 2.5.1 and transformers 4.57.6. `scripts/qwen_znc.py` imports
  `emeans.py`, `diem.py` and `two_level.py` by path, and they depend only on torch.

Data (12-view ScanNet frames, depth and poses, plus annotations) is not included. Model weights are not included:
LLaVA-OneVision-qwen2-7b-ov and Qwen3-VL-4B-Instruct come from Hugging Face.

## Licenses

LLaVA-NeXT is Apache-2.0 (see `LLaVA-NeXT/LICENSE`). `CoVeR.patch` is CoVeR's code. ScanNet, ScanQA, SQA3D and HM3D
data are subject to their own terms and are not redistributed here.
