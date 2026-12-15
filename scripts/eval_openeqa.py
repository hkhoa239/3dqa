import gc
import os
import time
import warnings
import math

warnings.filterwarnings("ignore", category=UserWarning)

import json
import glob
import torch
from PIL import Image
import copy
import numpy as np
from tqdm import tqdm
import argparse

from llava.mm_utils import (
    get_model_name_from_path,
    tokenizer_image_token,
    process_images,
    KeywordsStoppingCriteria
)
from llava.conversation import conv_templates
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN
from llava.model.builder import load_pretrained_model

torch.manual_seed(42)
torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False


# ── Token budget label lookup ───────────────────────────────────────
'''12 views'''
BUDGET_LABELS = {
    8748: "100%",
    4899: "56%",
    3762: "43%",
    2274: "26%",
    1487: "17%",
    700:  "8%",
}

DATASET_HM3D = "hm3d"
DATASET_SCANNET = "scannet"

SCANNET_INTRINSIC = torch.tensor([
    [346.5546, 0, 191.5, 0],
    [0, 347.238, 143.5, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
], dtype=torch.float32)

HM3D_INTRINSIC = torch.tensor([
    [192.0,   0.0, 192.0, 0.0],
    [  0.0, 192.0, 192.0, 0.0],
    [  0.0,   0.0,   1.0, 0.0],
    [  0.0,   0.0,   0.0, 1.0],
], dtype=torch.float32)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual_token_num", type=int, default=4899)
    parser.add_argument("--voxel_ratio", type=float, default=0.4)
    parser.add_argument("--method", type=str, default="cover", choices=["cover", "merge", "vmerge"],
                        help="cover: CoVeR voxel/FPS pruning (fixed budget). merge: cross-view correspondence merging (data-driven size). "
                             "vmerge: CoVeR selection, other tokens merged into kept ones (fixed budget).")
    parser.add_argument("--attn_implementation", type=str, default=None,
                        help="flash_attention_2 | sdpa | eager. Default: flash_attention_2 for cover, sdpa for merge (float bias).")
    parser.add_argument("--merge_dist_scale", type=float, default=1.0,
                        help="merge: accept pair if |p_a-p_b| < scale*(r_a+r_b)/2 (spec: 1.0)")
    parser.add_argument("--merge_sim_margin", type=float, default=0.0,
                        help="merge: accept pair if cos >= max(tau_a,tau_b) - margin (spec: 0.0; <0 disables the gate)")
    parser.add_argument("--merge_knn", type=int, default=4, help="vmerge: candidate kept tokens per dropped token (3D nearest)")
    parser.add_argument("--merge_radius_scale", type=float, default=1.5, help="vmerge: max 3D distance to a kept token, in voxel sizes")
    parser.add_argument("--merge_sim_thresh", type=float, default=0.5, help="vmerge: min vision-tower cosine to merge (<0 disables)")
    parser.add_argument("--fix_intrinsic", type=str, default="auto", choices=["auto", "on", "off"],
                        help="use the exact resize+pad intrinsic (auto: on for merge/vmerge, off for cover to reproduce the paper runs)")

    parser.add_argument("--image_aspect_ratio", type=str, default=None)
    parser.add_argument("--frames_root", default="OpenEQA/uniform12")
    parser.add_argument("--json_path", default="OpenEQA/open-eqa-v0.json")
    parser.add_argument("--out_path", type=str, default="results")
    parser.add_argument("--out_fname", type=str, default=None, help="Output filename. Auto-generated if None.")
    parser.add_argument("--method_label", type=str, default=None, help="name of this run")
    return parser.parse_args()


def build_inputs_for_multimage(question, pil_images):
    question = f"{DEFAULT_IMAGE_TOKEN}" * len(pil_images) + f"{question} \n\n"
    conv = copy.deepcopy(conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], question)
    conv.append_message(conv.roles[1], None)
    prompt = conv.get_prompt()

    input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0)
    image_tensors = [_image.to(dtype=torch.float16, device=device) for _image in pil_images]

    return input_ids, image_tensors, conv


def resize_and_pad_image(image, target_resolution):
    original_width, original_height = image.size
    target_width, target_height = target_resolution
    scale_w = target_width / original_width
    scale_h = target_height / original_height
    if scale_w < scale_h:
        new_width = target_width
        new_height = min(math.ceil(original_height * scale_w), target_height)
    else:
        new_height = target_height
        new_width = min(math.ceil(original_width * scale_h), target_width)
    resized_image = image.resize((new_width, new_height), resample=Image.NEAREST)
    if image.mode == "RGB":
        fill_color = (0, 0, 0)
    else:
        fill_color = 0
    new_image = Image.new(image.mode, (target_width, target_height), fill_color)
    paste_x = (target_width - new_width) // 2
    paste_y = (target_height - new_height) // 2
    new_image.paste(resized_image, (paste_x, paste_y))
    return new_image

def detect_dataset(scend_id):
    ids = scend_id.lower()
    if "hm3d" in ids:
        return DATASET_HM3D
    if "scannet" in ids:
        return DATASET_SCANNET


def load_image(file):
    image = Image.open(file)
    image = resize_and_pad_image(image, [384, 384])
    image = image_processor.preprocess(image, return_tensors="pt")["pixel_values"][0]
    return image


def load_pose(filename):
    lines = open(filename).read().splitlines()
    assert len(lines) == 4
    lines = [[x[0], x[1], x[2], x[3]] for x in (x.split(" ") for x in lines)]
    lines = np.asarray(lines).astype(np.float32)
    lines = torch.from_numpy(lines).float().to(device)
    return lines

def load_depth(file, dataset):
    depth_image = Image.open(file)
    depth_image = resize_and_pad_image(depth_image, [384, 384])
    depth_image = np.array(depth_image).astype(np.float32)
    if dataset == DATASET_SCANNET:
        depth_image = depth_image / 1000.0                       # uint16 mm  -> meters
    elif dataset == DATASET_HM3D:
        depth_image = depth_image / 65535.0 * 10.0               # OpenEQA encoding -> meters
    return torch.from_numpy(depth_image).float().to(device)


def list_first_n_frames(scene_dir):
    all_imgs = sorted(
        glob.glob(os.path.join(scene_dir, "*")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0].split("-", 1)[0])
    )
    return all_imgs

def list_frame_files(scene_dir: str, dataset: str):
    """Returns (rgb_paths, depth_paths, pose_paths) sorted by frame index.

    ScanNet layout: <scene_dir>/{color,depth,pose}/N.{png,png,txt}
    HM3D layout (render.py output, flat with hyphens):
                   <scene_dir>/{N-rgb.png, N-depth.png, N-pose.txt}
    If your HM3D dirs use the nested {color,depth,pose}/ layout instead, the
    ScanNet branch is reused — see the auto-detect fallback below.
    """
    color_subdir = os.path.join(scene_dir, "color")
    if os.path.isdir(color_subdir):
        # Nested layout (ScanNet, or HM3D restructured to match)
        rgb   = list_first_n_frames(os.path.join(scene_dir, "color"))
        depth = list_first_n_frames(os.path.join(scene_dir, "depth"))
        pose  = list_first_n_frames(os.path.join(scene_dir, "pose"))
        return rgb, depth, pose

    # Flat hyphenated layout (render.py output for HM3D)
    def _by_idx(paths, suffix):
        return sorted(
            (p for p in paths if p.endswith(suffix)),
            key=lambda p: int(os.path.basename(p).split("-", 1)[0]),
        )
    all_files = glob.glob(os.path.join(scene_dir, "*"))
    rgb   = _by_idx(all_files, "-rgb.png")
    depth = _by_idx(all_files, "-depth.png")
    pose  = _by_idx(all_files, "-pose.txt")  # adapt if your poses live elsewhere
    return rgb, depth, pose

# ScanNet 640x480 depth intrinsic
SCANNET_K640 = [[577.591, 0, 318.905], [0, 578.73, 242.684], [0, 0, 1]]


def build_scannet_intrinsic(frame_size, target=384):
    """
    Intrinsic for a ScanNet frame exactly as the model sees it: the 640x480
    depth intrinsic scaled to the stored frame size, then put through the same
    resize-and-pad as `resize_and_pad_image` (scale + centre offset).
    """
    K = np.array(SCANNET_K640, dtype=np.float64)
    w0, h0 = frame_size
    K[:2] *= w0 / 640.0
    scale_w, scale_h = target / w0, target / h0
    if scale_w < scale_h:
        new_w, new_h = target, min(math.ceil(h0 * scale_w), target)
    else:
        new_h, new_w = target, min(math.ceil(w0 * scale_h), target)
    sx, sy = new_w / w0, new_h / h0
    px, py = (target - new_w) // 2, (target - new_h) // 2
    out = torch.eye(4, dtype=torch.float32, device=device)
    out[0, 0], out[0, 2] = K[0, 0] * sx, K[0, 2] * sx + px
    out[1, 1], out[1, 2] = K[1, 1] * sy, K[1, 2] * sy + py
    return out


@torch.inference_mode()
def answer_one_sample(question_text, image_paths, dataset):
    rgb_paths, depth_paths, pose_paths = list_frame_files(image_paths, dataset)

    imgs        = [load_image(p) for p in rgb_paths]
    image_sizes = [Image.open(p).size for p in rgb_paths]
    depths      = [load_depth(d, dataset) for d in depth_paths]
    poses       = [load_pose(po) for po in pose_paths]

    if dataset == DATASET_SCANNET and fix_intrinsic:
        # merging reprojects tokens between views -> needs the exact resize+pad intrinsic
        intrinsic = build_scannet_intrinsic(image_sizes[0])
    else:
        # HM3D frames are square (90 deg fov), so the 384-scaled intrinsic is already exact
        intrinsic = (HM3D_INTRINSIC if dataset == DATASET_HM3D else SCANNET_INTRINSIC).to(device)

    input_ids, images, conv = build_inputs_for_multimage(question_text, imgs)

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output_ids, visual_token_num = model.generate(
        inputs=input_ids, images=images, image_sizes=image_sizes,
        do_sample=False, temperature=0, max_new_tokens=128,
        depths=depths, poses=poses, intrinsic=intrinsic,
    )
    torch.cuda.synchronize()
    gen_time = time.perf_counter() - t0

    outputs = tokenizer.batch_decode(output_ids, skip_special_tokens=True)

    # ── Kept-token count: single source of truth for "how many visual
    #     tokens reached the LLM". merge sets _last_num_visual_tokens,
    #     cover sets _last_index_masks.
    num_merged = getattr(model, "_last_num_visual_tokens", None)
    last_mask_gpu = getattr(model, "_last_index_masks", None)
    if num_merged is not None:
        kept_visual = int(num_merged)
    elif last_mask_gpu is not None:
        kept_visual = int(last_mask_gpu.sum().item())
    else:
        kept_visual = int(model.visual_token_num)

    return {
        "answer": outputs[0],
        "visual_token_num": visual_token_num,
        "kept_visual": kept_visual,
        "gen_time": gen_time,
        "n_out_tokens": int(output_ids.shape[1]),
        "merged": int((getattr(model, "_last_merge_info", None) or {}).get("merged", 0)) if method == "vmerge" else (8748 - kept_visual if method == "merge" else 0),
        "frame_paths": rgb_paths,
    }


def main():
    assert os.path.exists(json_path), f"JSON not found: {json_path}"
    with open(json_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    total = len(annotations)
    print(f"Total samples to run: {total}")

    results, correct, incorrect = [], 0, 0
    pbar = tqdm(range(len(annotations)), desc="Evaluating", ncols=100, dynamic_ncols=True)

    # ── Aggregators ────────────────────────────────────────────────
    sums = {k: 0.0 for k in ("kept_visual", "gen_time", "n_out_tokens", "merged")}
    n_timed = 0

    for idx, ann in zip(pbar, annotations):
        qid = ann.get("question_id")
        episode = ann.get("episode_history")
        scene_id = episode.split("/", 1)[-1]
        dataset  = detect_dataset(scene_id)

        question = ann.get("question", "").strip()
        gt_answers = ann.get("answer", "")
        gt_list = [gt_answers] if isinstance(gt_answers, str) else (gt_answers or [])

        image_paths = os.path.join(frames_root, scene_id)

        out = answer_one_sample(question, image_paths, dataset)
        ans = out["answer"]
        print(ans)

        # Aggregate metrics (skip first sample as warm-up)
        if idx > 0:
            for k in sums:
                sums[k] += out[k]
            n_timed += 1

        if any(ans.lower() == gt.lower() for gt in gt_list):
            correct += 1
        else:
            incorrect += 1
        acc = correct / (correct + incorrect)

        results.append({
            "question_id": qid,
            "scene_id": scene_id,
            "question": question,
            "answer": ans,
            "EM@1": acc,
            "kept_visual": out["kept_visual"],
            "gen_time": round(out["gen_time"], 4),
            "n_out_tokens": out["n_out_tokens"],
            "merged": out["merged"],
        })
        pbar.set_postfix(acc=f"{acc:.4f}", kept=out["kept_visual"], t=f"{out['gen_time']:.2f}s")

    # ── Final summary ──────────────────────────────────────────────
    n = max(n_timed, 1)
    avg = {k: v / n for k, v in sums.items()}
    budget_str = "merge" if method == "merge" else BUDGET_LABELS.get(visual_token_num, str(visual_token_num))
    print(f"\n──────── LLaVA-OneVision Summary ────────")
    print(f"Method:                      {method}  (attn={attn_implementation})")
    print(f"Method label:                {method_label}")
    if method == "cover":
        print(f"Voxel ratio:                 {voxel_ratio}")
        print(f"Visual token budget:         {visual_token_num} "
              f"({BUDGET_LABELS.get(visual_token_num, '?')})")
    print(f"Accuracy (EM@1):             {acc:.4f}")
    print(f"Avg kept visual tokens:      {avg['kept_visual']:.0f}")
    print(f"Avg tokens merged into kept: {avg['merged']:.0f}")
    print(f"Avg generate time:           {avg['gen_time']*1000:.1f} ms  "
          f"({avg['n_out_tokens']:.1f} output tokens)")
    print(f"(averaged over {n_timed} samples; first sample excluded as warm-up)")

    os.makedirs(out_path, exist_ok=True)
    if out_fname is not None:
        fname = out_fname
    else:
        label = method_label or ("merge" if method == "merge" else "ours")
        fname = f"{label}_{budget_str}.jsonl"
    with open(os.path.join(out_path, fname), "w", encoding="utf-8") as f:
        # Summary header line — compare_runs.py reads this.
        summary = {
            "_summary": True,
            "model": "LLaVA-OneVision",
            "method": method,
            "attn_implementation": attn_implementation,
            "merge_dist_scale": args.merge_dist_scale,
            "merge_sim_margin": args.merge_sim_margin,
            "merge_knn": args.merge_knn,
            "merge_radius_scale": args.merge_radius_scale,
            "merge_sim_thresh": args.merge_sim_thresh,
            "fix_intrinsic": fix_intrinsic,
            "avg_merged_tokens": avg["merged"],
            "method_label": method_label or ("merge" if method == "merge" else "ours"),
            "voxel_ratio": voxel_ratio,
            "visual_token_num": visual_token_num,
            "budget_label": budget_str,
            "accuracy": acc,
            "avg_kept_visual": avg["kept_visual"],
            "avg_gen_time_ms": avg["gen_time"] * 1000,
            "avg_out_tokens": avg["n_out_tokens"],
            "n_timed": n_timed,
        }
        f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved to {out_path}/{fname}")


if __name__ == "__main__":
    args = parse_args()
    model_path = "model/llava-onevision-qwen2-7b-ov"
    model_name = get_model_name_from_path(model_path)

    frames_root = args.frames_root
    json_path = args.json_path
    visual_token_num = args.visual_token_num
    voxel_ratio = args.voxel_ratio
    out_path = args.out_path
    out_fname = args.out_fname
    method_label = args.method_label
    method = args.method
    # merge adds a float log(s) bias to the attention logits -> needs sdpa/eager
    attn_implementation = args.attn_implementation or ("sdpa" if method == "merge" else "flash_attention_2")  # vmerge: pass sdpa to enable the log(s) bias
    if method == "merge" and attn_implementation == "flash_attention_2":
        warnings.warn("flash_attention_2 cannot take the log(s) key bias; merging will run WITHOUT the attention bias.")

    device = "cuda"
    llava_model_args = {"multimodal": True}
    overwrite_config = {"image_aspect_ratio": args.image_aspect_ratio}
    llava_model_args["overwrite_config"] = overwrite_config

    tokenizer, model, image_processor, _ = load_pretrained_model(
        model_path,
        None,
        model_name=model_name,
        device_map="auto",
        attn_implementation=attn_implementation,
        visual_token_num=visual_token_num,
        voxel_ratio=voxel_ratio,
        token_method=method,
        **llava_model_args,
    )
    model.visual_token_num = visual_token_num
    model.voxel_ratio = voxel_ratio
    model.token_method = method
    model.merge_dist_scale = args.merge_dist_scale
    model.merge_sim_margin = None if args.merge_sim_margin < 0 else args.merge_sim_margin
    model.merge_knn = args.merge_knn
    model.merge_radius_scale = args.merge_radius_scale
    model.merge_sim_thresh = None if args.merge_sim_thresh < 0 else args.merge_sim_thresh
    fix_intrinsic = (method != "cover") if args.fix_intrinsic == "auto" else (args.fix_intrinsic == "on")
    model = model.eval()

    main()
    del model
    gc.collect()
    torch.cuda.empty_cache()
