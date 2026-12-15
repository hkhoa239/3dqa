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
    8748: "100%",   # 12 views × 729 patches — the full-token baseline
    4724: "54%",
    3499: "40%",
    2012: "23%",
    1225: "14%",
    787:  "9%",
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--visual_token_num", type=int, default=3499,
                        help="token budget. Ignored by p5d, qrho, and p5c, whose lengths are chosen per input")
    parser.add_argument("--voxel_ratio", type=float, default=0.4)
    parser.add_argument("--method", type=str, default="cover",
                        choices=["cover", "merge", "vmerge", "qsel", "scover", "sketch",
                                 "p1", "p5", "p5a", "p5q", "p5b", "p5v", "p5x", "p5s", "p5t", "p5d", "p5c", "qrho", "p7", "p9", "p6", "p14", "emq"],
                        help="emq: e-means quantization of the 3D token field (+ cached question probe), see llava/model/emq.py. "
                             "cover: CoVeR voxel/FPS pruning (fixed budget). merge: cross-view correspondence merging (data-driven size). "
                             "vmerge: CoVeR selection, other tokens merged into kept ones (fixed budget). "
                             "qsel: question-conditioned selection from a shallow full-token probe pass (fixed budget). "
                             "scover: salience-weighted CoVeR (fixed budget). "
                             "sketch: CoVeR sketch of M anchors, question attention on the sketch, greedy local fill to K.")
    parser.add_argument("--sketch_M", type=int, default=384, help="sketch: number of CoVeR anchors in the probe")
    parser.add_argument("--sketch_layer", type=int, default=20, help="sketch: LLM layer whose question->anchor attention is read")
    parser.add_argument("--sketch_eta", type=float, default=0.5, help="sketch: weight of 3D distance in the anchor assignment")
    parser.add_argument("--sketch_r", type=int, default=4, help="sketch: nearest anchors considered for each token")
    parser.add_argument("--sketch_alpha", type=float, default=0.5, help="sketch: weight of feature distance inside a group")
    parser.add_argument("--sketch_epsilon", type=float, default=0.1, help="sketch: uniform background mass mixed into the group weights")
    parser.add_argument("--sketch_sigma_min", type=float, default=0.02, help="sketch: floor on the per-group geometry scale, in metres")
    parser.add_argument("--sketch_no_reuse", action="store_true", help="sketch: rebuild the scene sketch on every question")
    parser.add_argument("--sal_type", type=str, default="vattn", choices=["vattn", "distinct", "qattn", "none"],
                        help="scover: token salience source (SigLIP attention received / neighbour distinctiveness / question attention)")
    parser.add_argument("--sal_pool", type=float, default=1.0, help="scover: fraction of tokens (most salient) eligible for selection")
    parser.add_argument("--sal_gamma", type=float, default=1.0, help="scover: FPS maximises distance * salience^gamma (0 = plain FPS)")
    parser.add_argument("--sal_skel", type=str, default="max", choices=["max", "medoid"], help="scover: voxel representative")
    parser.add_argument("--qsel_layers", type=str, default="2", help="qsel/p5s/qrho/p5c: comma-separated LLM layers. qrho and p5c use 20 when this is left at the default")
    parser.add_argument("--rho", type=float, default=0.9,
                        help="qrho / p5t mass rule: fraction of above-median question attention to retain")
    parser.add_argument("--cut_rule", type=str, default="otsu",
                        choices=["otsu", "knee", "mass", "mass70", "mass80", "mass95", "half", "gap", "z", "viewotsu", "newline", "pool"],
                        # full val p5t+otsu: 1330/4675=0.2845, weaker than p5s-1225 1358/4675=0.2905. hold-out mass did not recover it.
                        help="p5t: question cutoff over the p5x scene pool. otsu: Otsu split of log attention. "
                             "mass: rho of above-median attention. knee: Kneedle knee of the sorted curve. "
                             "newline: at least the view's image_newline attention. pool: keep the whole pool")
    parser.add_argument("--lambda_img", type=float, default=1.0,
                        help="p5c: a patch is a seed when its vision attention is at least this times the register's. Starting heuristic, not a token budget")
    parser.add_argument("--lambda_q", type=float, default=1.0,
                        help="p5c: keep a component when its question attention is at least this times its view register. Starting heuristic, not a token budget")
    parser.add_argument("--head_agg", type=str, default="mean",
                        choices=["mean", "paq25", "paq1", "paq_g1", "tophalf", "layerpaq"],
                        help="p5t: how the layer-20 question attention is reduced across heads. "
                             "mean is the uniform average. paq25/paq1/paq_g1 reweight heads by HAP's PAQ "
                             "(temperature 0.25 or 1, visual bins of 9 or 1). tophalf keeps the half of "
                             "the heads with the largest text-to-visual mass. layerpaq weights layers "
                             "10, 15 and the probe layer by PAQ. The cutoff is still cut_rule.")
    parser.add_argument("--p5t_idea", type=str, default="",
                        choices=["", "qonly", "qmax", "qonlymax", "viewmass", "qonlyview", "situnion", "qover", "hmax", "segdiv", "viewgeom", "viewknee", "shoulder", "headknee", "cumknee", "viewcum", "twoknee"],
                        help="p5t optional probe. Empty keeps the mass cutoff on every text token. "
                             "qonly scores the question sentence. qmax/hmax take a max over query tokens or heads. "
                             "viewmass applies the mass cutoff inside each view. "
                             "situnion keeps the union of situation peaks and question peaks. "
                             "qover scores question attention divided by situation attention. "
                             "segdiv adds leftover tokens by fused 3D and feature farthest-point sampling.")
    parser.add_argument("--sqa_cut", type=str, default="knee", choices=["knee", "same"],
                        help="p5t: cutoff used when the prompt has a situation. "
                             "knee keeps each view's own attention knee. "
                             "same uses cut_rule, which is the ScanQA path.")
    parser.add_argument("--qsel_query", type=str, default="question", choices=["question", "last"],
                        help="qsel: attention from all text tokens after the images, or only from the final prompt token")
    parser.add_argument("--qsel_cov_ratio", type=float, default=0.0, help="qsel: fraction of the budget taken first by a CoVeR coverage subset")
    parser.add_argument("--qsel_alloc", type=str, default="global", choices=["global", "uniform", "viewnorm"],
                        help="qsel: rank tokens globally; give every view the same share; or normalise scores per view "
                             "(removes the positional recency/sink bias between views) and rank globally")
    parser.add_argument("--qsel_keep_pad", action="store_true", help="qsel: let black padding patches compete for the budget")
    parser.add_argument("--attn_implementation", type=str, default=None,
                        help="flash_attention_2 | sdpa | eager. Default: flash_attention_2 for cover, sdpa for merge (float bias).")
    parser.add_argument("--merge_dist_scale", type=float, default=1.0,
                        help="merge: accept pair if |p_a-p_b| < scale*(r_a+r_b)/2 (spec: 1.0)")
    parser.add_argument("--merge_sim_margin", type=float, default=0.0,
                        help="merge: accept pair if cos >= max(tau_a,tau_b) - margin (spec: 0.0; <0 disables the gate)")
    parser.add_argument("--merge_knn", type=int, default=4, help="vmerge: candidate kept tokens per dropped token (3D nearest)")
    parser.add_argument("--merge_radius_scale", type=float, default=1.5, help="vmerge: max 3D distance to a kept token, in voxel sizes")
    parser.add_argument("--merge_sim_thresh", type=float, default=0.5, help="vmerge: min vision-tower cosine to merge (<0 disables)")
    parser.add_argument("--cover_mod", type=str, default=None,
                        help="cover variant: a2 a3 b1 b2 b4 c1 c2")
    parser.add_argument("--boundary_lambda", type=float, default=1.0,
                        help="p5b: weight of the depth-boundary penalty subtracted from cosine")
    parser.add_argument("--dedup_alpha", type=float, default=2.0,
                        help="p5x: per-view intermediate budget is alpha*K/B components before 3D dedup")
    parser.add_argument("--p5s_probe_mult", type=float, default=2.0,
                        help="p5s: the question probe sees probe_mult*K merged components")
    parser.add_argument("--tau_f", type=float, default=0.05,
                        # p5t survey on val stride 5 (935 q): 0.15 kept pool accuracy and gave warm 408 ms
                        help="p5d: max 90th-percentile feature distortion of a merged group")
    parser.add_argument("--tau_d", type=float, default=0.0,
                        help="p5d: max mean depth-boundary score of edges between merged groups")
    parser.add_argument("--eps_xyz", type=float, default=0.10,
                        help="p5d: 3D correspondence distance, in metres")
    parser.add_argument("--tau_overlap", type=float, default=0.70,
                        help="p5d: min fraction of a component's points covered by another view")
    parser.add_argument("--tau_sem", type=float, default=0.80,
                        help="p5d: min cosine between component feature means to call them the same surface")
    parser.add_argument("--fix_intrinsic", type=str, default="auto", choices=["auto", "on", "off"],
                        help="use the exact resize+pad intrinsic (auto: on for merge/vmerge, off for cover to reproduce the paper runs)")

    # [EMQ]
    parser.add_argument("--emq_variant", default="wem", choices=["wem", "emq0", "top"],
                        help="emq0: question-agnostic coverage e-means. wem: relevance-weighted e-means. top: top-K of the probed codebook")
    parser.add_argument("--emq_lam", type=float, default=1.0, help="appearance vs geometry weight in the joint metric")
    parser.add_argument("--emq_voxel", type=float, default=0.10, help="coverage-prior voxel size (m)")
    parser.add_argument("--emq_T", type=int, default=10, help="e-means epochs")
    parser.add_argument("--emq_pool_mult", type=float, default=2.0)
    parser.add_argument("--emq_pool_min", type=int, default=2048)
    parser.add_argument("--emq_layers", default="20")
    parser.add_argument("--emq_query", default="all", choices=["all", "last"])
    parser.add_argument("--emq_sigma", type=float, default=0.5)
    parser.add_argument("--emq_eta", type=float, default=0.5)
    parser.add_argument("--emq_floor", type=float, default=0.1)
    parser.add_argument("--emq_gamma", type=float, default=1.0)
    parser.add_argument("--emq_fill", type=int, default=1)
    parser.add_argument("--emq_cache_scene", type=int, default=1,
                        help="1: vision features, codebook and its KV prefix are reused across a scene's questions")
    parser.add_argument("--image_aspect_ratio", type=str, default=None)
    parser.add_argument("--frames_root", default="scannetv2/ScanQA_uniform12")
    parser.add_argument("--json_path", default="ScanQA/ScanQA_v1.0_val.json")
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


def load_depth(file):
    depth_image = Image.open(file)
    depth_image = resize_and_pad_image(depth_image, [384, 384])
    depth_image = np.array(depth_image).astype(np.float32) / 1000.0
    depth_image = torch.from_numpy(depth_image).float().to(device)
    return depth_image

def list_first_n_frames(scene_dir):
    all_imgs = sorted(
        glob.glob(os.path.join(scene_dir, "*")),
        key=lambda p: int(os.path.splitext(os.path.basename(p))[0])
    )
    return all_imgs


# Intrinsic used by the CoVeR paper runs (kept verbatim so --method cover reproduces them).
COVER_INTRINSIC = [
    [346.5546, 0, 191.5, 0],
    [0, 347.238, 143.5, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1],
]
# ScanNet 640x480 depth intrinsic (fallback when the scene has no intrinsic_depth.txt)
SCANNET_K640 = [[577.591, 0, 318.905], [0, 578.73, 242.684], [0, 0, 1]]


def build_intrinsic(scene_dir, frame_size, target=384):
    """
    Intrinsic for the frame exactly as the model sees it: the ScanNet depth
    intrinsic scaled to the stored frame size, then put through the same
    resize-and-pad as `resize_and_pad_image` (scale + centre offset).
    Correspondence merging needs this to reproject tokens between views.
    """
    K = None
    for cand in (os.path.join(scene_dir, "intrinsic_depth.txt"),
                 os.path.join(os.path.dirname(os.path.dirname(scene_dir)), "frames_square",
                              os.path.basename(scene_dir), "intrinsic_depth.txt")):
        if os.path.exists(cand):
            K = np.loadtxt(cand, dtype=np.float64)[:3, :3]
            break
    if K is None:
        K = np.array(SCANNET_K640, dtype=np.float64)
    w0, h0 = frame_size
    K[:2] *= w0 / 640.0  # frames are a uniform downscale of 640x480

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
def answer_one_sample(question_text, image_paths):
    new_image_paths = list_first_n_frames(os.path.join(image_paths, "color"))
    depth_paths = list_first_n_frames(os.path.join(image_paths, "depth"))
    pose_paths = list_first_n_frames(os.path.join(image_paths, "pose"))

    imgs = [load_image(p) for p in new_image_paths]
    image_sizes = [Image.open(img).size for img in new_image_paths]
    depths = [load_depth(d) for d in depth_paths]
    poses = [load_pose(po) for po in pose_paths]

    if fix_intrinsic:
        intrinsic = build_intrinsic(image_paths, image_sizes[0])
    else:
        intrinsic = torch.tensor(COVER_INTRINSIC, dtype=torch.float32, device=device)

    input_ids, images, conv = build_inputs_for_multimage(question_text, imgs)
    model.sketch_question = question_text
    scene_name = os.path.basename(image_paths)
    model.sketch_scene_key = None if getattr(model, "sketch_no_reuse", False) else scene_name
    model.scene_key = model.sketch_scene_key

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    output_ids, visual_token_num = model.generate(
        inputs=input_ids,
        images=images,
        image_sizes=image_sizes,
        do_sample=False,
        temperature=0,
        max_new_tokens=128,
        depths=depths,
        poses=poses,
        intrinsic=intrinsic
    )
    torch.cuda.synchronize()
    gen_time = time.perf_counter() - t0
    t_image = float(getattr(model, "_t_image", 0.0) or 0.0)
    t_question = max(0.0, gen_time - t_image)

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
        "t_image": t_image,
        "t_question": t_question,
        "cold": t_image > 0.0,
        "n_out_tokens": int(output_ids.shape[1]),
        "merged": int((getattr(model, "_last_merge_info", None) or {}).get("merged", 0)) if method == "vmerge" else (8748 - kept_visual if method == "merge" else 0),
        "prep_time": float((getattr(model, "_sketch_timing", None) or {}).get("prep", 0.0)),
        "select_time": float((getattr(model, "_sketch_timing", None) or {}).get("select", 0.0)),
        "select_ms": float(getattr(model, "_select_ms", 0.0) or 0.0),
        "shallow_ms": float(getattr(model, "_p14_shallow_ms", 0.0) or 0.0),
        "n_image": int(getattr(model, "_p5c_n_image", 0) or 0),
        "pool": int((getattr(model, "_content_info", None) or {}).get("pool", 0) or 0),
        "frame_paths": new_image_paths,
    }


def main():
    assert os.path.exists(json_path), f"JSON not found: {json_path}"
    with open(json_path, "r", encoding="utf-8") as f:
        annotations = json.load(f)

    results = []
    total = len(annotations)
    print(f"Total samples to run: {total}")

    pbar = tqdm(range(total), desc="Evaluating", ncols=110, dynamic_ncols=True)
    correct = 0
    incorrect = 0

    # ── Aggregators ────────────────────────────────────────────────
    sums = {k: 0.0 for k in ("kept_visual", "gen_time", "n_out_tokens", "merged", "prep_time", "select_time", "select_ms", "shallow_ms", "n_image", "pool", "t_image", "t_question")}
    n_timed = 0
    n_cold = 0
    n_warm = 0
    cold_time = 0.0
    warm_time = 0.0

    for idx, ann in zip(pbar, annotations):
        qid = ann.get("question_id")
        scene_id = ann.get("scene_id")
        bare = ann.get("question", "").strip()
        situation = ann.get("situation", "").strip()
        idea = str(getattr(model, "p5t_idea", "") or "")
        span = situation and idea in ("qonly", "qonlymax", "qonlyview", "situnion", "qover")
        model.probe_question = bare if span else None
        model.probe_situation = situation if situation and idea in ("situnion", "qover") else None
        model.has_situation = bool(situation)
        question = (situation + " " + bare) if situation else bare
        gt_answers = ann.get("answers", "")
        if isinstance(gt_answers, str):
            gt_list = [gt_answers] if gt_answers else []
        elif isinstance(gt_answers, list):
            gt_list = gt_answers
        else:
            gt_list = []

        image_paths = os.path.join(frames_root, scene_id)

        out = answer_one_sample(question, image_paths)
        ans = out["answer"]

        # Aggregate metrics (skip first sample as warm-up)
        if idx > 0:
            for k in sums:
                sums[k] += out[k]
            n_timed += 1
            if out["cold"]:
                n_cold += 1
                cold_time += out["t_image"] + out["t_question"]
            else:
                n_warm += 1
                warm_time += out["t_question"]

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
            "select_ms": round(out["select_ms"], 2),
            "shallow_ms": round(out["shallow_ms"], 2),
            "n_image": out["n_image"],
            "pool": out["pool"],
            "t_image": round(out["t_image"], 4),
            "t_question": round(out["t_question"], 4),
            "cold": out["cold"],
        })
        post = {"acc": f"{acc:.4f}", "kept": out["kept_visual"], "t": f"{out['gen_time']:.2f}s"}
        if method == "p5c":
            post["img"] = out["n_image"]
        pbar.set_postfix(**post)

    # ── Final summary ──────────────────────────────────────────────
    n = max(n_timed, 1)
    avg = {k: v / n for k, v in sums.items()}
    if method in ("p5d", "p5t", "qrho", "p5c"):
        budget_str = "dynamic"
    elif method == "merge":
        budget_str = "merge"
    else:
        budget_str = BUDGET_LABELS.get(visual_token_num, str(visual_token_num))
    print(f"\n──────── LLaVA-OneVision Summary ────────")
    print(f"Method:                      {method}  (attn={attn_implementation})")
    print(f"Method label:                {method_label}")
    if method == "cover":
        print(f"Voxel ratio:                 {voxel_ratio}")
        print(f"Cover mod:                   {getattr(args, 'cover_mod', None)}")
        print(f"Visual token budget:         {visual_token_num} "
              f"({BUDGET_LABELS.get(visual_token_num, '?')})")
        print(f"Avg selector time:           {avg['select_ms']:.1f} ms")
    if method in ("p1", "p5", "p5a", "p5q", "p5b", "p5v", "p5x", "p5s", "p5t", "p5d", "p5c", "qrho", "p7", "p9", "p6", "p14", "emq"):
        print(f"Avg selector time:           {avg['select_ms']:.1f} ms")
        if method == "p5s":
            print(f"Probe layers:                {args.qsel_layers}  (probe_mult={args.p5s_probe_mult})")
        if method == "p5t":
            print(f"Probe layers:                {args.qsel_layers}")
            print(f"Pool thresholds:             tau_f={args.tau_f} tau_d={args.tau_d} "
                  f"eps_xyz={args.eps_xyz} tau_overlap={args.tau_overlap} tau_sem={args.tau_sem}")
            print(f"Question cutoff:             {args.cut_rule}" + (f" (rho={args.rho})" if args.cut_rule == "mass" else ""))
            print(f"Head aggregation:            {args.head_agg}")
            print(f"Probe idea:                  {getattr(args, 'p5t_idea', '') or 'mass on all text'}")
            print(f"Situated cutoff:             {getattr(args, 'sqa_cut', 'knee')}")
            print(f"Avg scene pool:              {avg['pool']:.0f} components")
            print(f"Token count:                 pool chosen per scene, kept chosen per question")
        if method == "qrho":
            print(f"Probe layer:                 {args.qsel_layers}")
            print(f"Retained attention mass:     {args.rho}")
            print(f"Token count:                 chosen per question")
        if method == "p5d":
            print(f"Thresholds:                  tau_f={args.tau_f} tau_d={args.tau_d} "
                  f"eps_xyz={args.eps_xyz} tau_overlap={args.tau_overlap} tau_sem={args.tau_sem}")
            print(f"Token count:                 chosen per scene")
        if method == "p5c":
            print(f"Probe layer:                 {args.qsel_layers}")
            print(f"Evidence scales:             lambda_img={args.lambda_img} lambda_q={args.lambda_q}")
            print(f"Avg image components:        {avg['n_image']:.0f}")
            print(f"Avg answer components:       {avg['kept_visual']:.0f}")
            print(f"Fallbacks to all components: {int(getattr(model, '_p5c_fallbacks', 0))}")
            print(f"Token count:                 chosen per image and per question")
        if method in ("p5b", "p5v", "p5x", "p5s"):
            print(f"Boundary lambda:             {args.boundary_lambda}")
        if method == "p14":
            print(f"Avg shallow-layer time:      {avg['shallow_ms']:.1f} ms  "
                  f"(layers 0..{getattr(model, 'p14_layers', 4) - 1} on the full sequence)")
    print(f"Accuracy (EM@1):             {acc:.4f}")
    print(f"Avg kept visual tokens:      {avg['kept_visual']:.0f}")
    print(f"Avg tokens merged into kept: {avg['merged']:.0f}")
    print(f"Avg generate time:           {avg['gen_time']*1000:.1f} ms  "
          f"({avg['n_out_tokens']:.1f} output tokens)")
    if n_cold:
        print(f"Avg cold time:               {cold_time / n_cold * 1000:.1f} ms  "
              f"(image + question, {n_cold} questions)")
    if n_warm:
        print(f"Avg warm time:               {warm_time / n_warm * 1000:.1f} ms  "
              f"(question only, {n_warm} questions)")
    if method == "sketch":
        print(f"Avg scene-prep time:         {avg['prep_time']*1000:.1f} ms  (0 on a repeated scene)")
        print(f"Avg greedy-fill time:        {avg['select_time']*1000:.1f} ms")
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
            "qsel_layers": args.qsel_layers,
            "qsel_query": args.qsel_query,
            "qsel_cov_ratio": args.qsel_cov_ratio,
            "qsel_alloc": args.qsel_alloc,
            "qsel_keep_pad": args.qsel_keep_pad,
            "sal_type": args.sal_type,
            "sal_pool": args.sal_pool,
            "sal_gamma": args.sal_gamma,
            "sal_skel": args.sal_skel,
            "sketch_M": args.sketch_M,
            "sketch_layer": args.sketch_layer,
            "sketch_eta": args.sketch_eta,
            "sketch_r": args.sketch_r,
            "sketch_alpha": args.sketch_alpha,
            "sketch_epsilon": args.sketch_epsilon,
            "fix_intrinsic": fix_intrinsic,
            "avg_merged_tokens": avg["merged"],
            "method_label": method_label or ("merge" if method == "merge" else "ours"),
            "voxel_ratio": voxel_ratio,
            "visual_token_num": visual_token_num,
            "budget_label": budget_str,
            "accuracy": acc,
            "avg_kept_visual": avg["kept_visual"],
            "cover_mod": args.cover_mod,
            "avg_select_ms": avg["select_ms"],
            "avg_shallow_ms": avg["shallow_ms"],
            "avg_gen_time_ms": avg["gen_time"] * 1000,
            "avg_cold_ms": None if n_cold == 0 else cold_time / n_cold * 1000,
            "avg_warm_ms": None if n_warm == 0 else warm_time / n_warm * 1000,
            "n_cold": n_cold,
            "n_warm": n_warm,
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
    # p5d and qrho have no budget. A passed --visual_token_num is not forwarded.
    visual_token_num = None if args.method in ("p5d", "p5t", "qrho", "p5c") else args.visual_token_num
    if args.method in ("qrho", "p5c", "p5t") and args.qsel_layers == "2":
        args.qsel_layers = "20"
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

    if args.method == "p5c":
        raise SystemExit(
            "p5c is not an accuracy run. Register calibration failed, so the "
            "copy/zero edit and the extra register token are disabled, and the "
            "seeded merge is not used to score questions. See "
            "results/content/p5c_partition_inspect.json."
        )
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
    model.cover_mod = args.cover_mod
    model.cover_fps_lambda = 0.2
    model.p14_layers = 4
    model.boundary_lambda = args.boundary_lambda
    model.dedup_alpha = args.dedup_alpha
    model.p5s_probe_mult = args.p5s_probe_mult
    model.tau_f = args.tau_f
    model.tau_d = args.tau_d
    model.eps_xyz = args.eps_xyz
    model.tau_overlap = args.tau_overlap
    model.tau_sem = args.tau_sem
    model.rho = args.rho
    model.cut_rule = args.cut_rule
    model.p5t_idea = args.p5t_idea
    model.sqa_cut = args.sqa_cut
    model.has_situation = False
    model.probe_question = None
    model.probe_situation = None
    model.head_agg = args.head_agg
    model.head_aggs = None
    model.lambda_img = args.lambda_img
    model.lambda_q = args.lambda_q
    model.merge_dist_scale = args.merge_dist_scale
    model.merge_sim_margin = None if args.merge_sim_margin < 0 else args.merge_sim_margin
    model.merge_knn = args.merge_knn
    model.merge_radius_scale = args.merge_radius_scale
    model.merge_sim_thresh = None if args.merge_sim_thresh < 0 else args.merge_sim_thresh
    model.qsel_layers = [int(x) for x in args.qsel_layers.split(",") if x.strip()]
    model.qsel_query = args.qsel_query
    model.qsel_cov_ratio = args.qsel_cov_ratio
    model.qsel_alloc = args.qsel_alloc
    model.qsel_keep_pad = args.qsel_keep_pad
    model.sal_type = args.sal_type
    model.sal_pool = args.sal_pool
    model.sal_gamma = args.sal_gamma
    model.sal_skel = args.sal_skel
    model.sketch_M = args.sketch_M
    model.sketch_layer = args.sketch_layer
    model.sketch_eta = args.sketch_eta
    model.sketch_r = args.sketch_r
    model.sketch_alpha = args.sketch_alpha
    model.sketch_epsilon = args.sketch_epsilon
    model.sketch_sigma_min = args.sketch_sigma_min
    model.sketch_no_reuse = args.sketch_no_reuse
    model.sketch_tokenizer = tokenizer
    for _k in ("variant", "lam", "voxel", "T", "pool_mult", "pool_min", "query", "sigma", "eta", "floor", "gamma", "fill", "cache_scene"):
        setattr(model, "emq_" + _k, getattr(args, "emq_" + _k))
    model.emq_layers = tuple(int(x) for x in args.emq_layers.split(","))
    fix_intrinsic = (method != "cover") if args.fix_intrinsic == "auto" else (args.fix_intrinsic == "on")
    model = model.eval()

    main()
    del model
    gc.collect()
    torch.cuda.empty_cache()
