
# CoVeR: Coverage-Based Token Pruning for Multi-View 3D Reasoning in VLMs
### [Anonymous Submission]

<image src="figs/teaser.jpg">

## 📖 Overview
CoVeR is a deterministic, training-free token pruning method for 3D multi-view VLMs. It uses only the 3D coordinates of visual tokens to select a spatially subset that collectively covers the scene. 

## 🔧 Installation
### 1. Clone the repository
```bash
git clone --recursive .....
cd CoVeR
cd LLaVA-NeXT
git apply ../CoVeR.patch
```
### 2. Install the inference package
```bash
# following the project llava
conda create -n cover python=3.10 -y
conda activate cover
pip install --upgrade pip
pip install -e ".[train]"
```
### 3. (Optional) FlashAttention 
```bash
pip install flash-attn --no-build-isolation
```

## 🗂 Datasets
### ScanQA
We follow the official project of [ScanQA](https://github.com/ATR-DBI/ScanQA/blob/main/docs/dataset.md) for data preparation.

1. Download the [annotations](https://drive.google.com/drive/folders/1-21A3TBE0QuofEwDg5oDz2z0HEdbVgL2) under `preparation/ScanQA/`
2. Download and unzip [the extracted ScanNet frames](http://kaldir.vc.in.tum.de/3dsis/scannet_train_images.zip) under `preparation/scannetv2`
### SQA3D
We follow the official project of [SQA3D](https://github.com/SilongYong/SQA3D/blob/master/ScanQA/README.md) for data preparation.
1. Download the preprocessed [annotations](https://zenodo.org/record/7792397/files/ScanQA_format.zip?download=1) in `preparation/SQA/`

### OpenEQA
We follow the official project of [OpenEQA](https://github.com/facebookresearch/open-eqa/blob/main/data/README.md) for data preparation.
1. Prepare the dataset and place it under `preparation/openeqa/`

## 👾 Baseline
### LLAVA-OV
Download the **LLAVA-OV** pretrained model to `preparation/model/`
```bash
apt-get install git-lfs
git lfs install
git clone https://huggingface.co/lmms-lab/llava-onevision-qwen2-7b-ov.git
```

## 📋️ Summmarize
After preparing, the `preparation` folder should look like this:
```
| scannetv2
|   |---frames_square
|   |   |---scene0000_00
|   |   |   |---color
|   |   |   |---depth
|   |   |   |---...
|   |   |---scene0000_01
|   |   |---......
| ScanQA
|   |---ScanQA_v1.0_val.json
|   |---......
| SQA
|   |---SQA_test.json
|   |---......
| OpenEQA
|   |---frames
|   |   |---hm3d-v0
|   |   |   |---000-hm3d-BFRyYbPCCPE
|   |   |   |---...
|   |   |---scannet-v0
|   |   |   |---002-scannet-scene0709_00
|   |   |   |---...
|   |   |---raw
|   |---open-eqa-v0.json
| model
|   |---llava-onevision-qwen2-7b-ov
```
## 🚀 Inference
The main implementation of CoVeR is highlighted with `[CoVeR]` annotations. Those modifications (all contained in `CoVeR.patch`) are in: `llava_arch.py`(the two-stage coverage selection), `llava_qwen.py`(LLaVA-NeXT/llava/model/language_model/llava_qwen.py) (passing depth/pose/intrinsic through `generate`) and `builder.py`(LLaVA-NeXT/llava/model/builder.py) (forwarding `--visual_token_num` / `--voxel_ratio` to the model).

### Dataset Preparation
Use `scripts/image_sampling.py` to uniformly sample 12 images per scene for ScanQA, SQA3D, and OpenEQA.
### Scripts
- `--visual_token_num`: Number of visual tokens to retain. For example, `4724` corresponds to 54% retention of the original `8748` tokens.
- `--voxel_ratio`:  Fraction of the token budget allocated to stage 1 (voxel-coverage seeds); the remaining budget is used by stage 2 (FPS expansion). All reported results use the default `0.4` (40% stage 1, 60% stage 2).
#### ScanQA
```bash
python scripts/eval_scanqa.py \
  --visual_token_num <NUM_TOKENS> \
  --voxel_ratio <RATIO>
```
#### SQA3D
```bash
python scripts/eval_sqa.py \
  --visual_token_num <NUM_TOKENS> \
  --voxel_ratio <RATIO>
```
#### OpenEQA
```bash
python scripts/eval_openeqa.py \
  --visual_token_num <NUM_TOKENS> \
  --voxel_ratio <RATIO>
```

## 🖼️ Qualitative Results
<image src="figs/qualitative.png">

## 🙏 Acknowledgments
This codebase builds upon excellent open-source projects: [SeGPruner](https://github.com/intcomp/SegPruner), [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT), [ScanQA](https://github.com/ATR-DBI/ScanQA/tree/main), [SQA3D](https://github.com/SilongYong/SQA3D), [OpenEQA](https://github.com/facebookresearch/open-eqa), etc. We thank the respective authors for making their work publicly available.
