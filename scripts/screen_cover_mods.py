"""Screen the CoVeR variants on the first 100 ScanQA val questions.

Measures, before generation, how many voxels have more than one observation and
how many selected tokens A2/A3 actually change. A3 is replaced by B4 when most
voxels hold a single observation, or when A3 moves fewer than 5% of the tokens.
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_scanqa as ev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "data/ScanQA/ScanQA_v1.0_val.json")
FRAMES = os.path.join(ROOT, "data/scannetv2/ScanQA_uniform12")
COVER = os.path.join(ROOT, "results/qsel_full/cover_3499.jsonl")
OUT = os.path.join(ROOT, "results/cover_mods")
N = 100
CHANGE_MIN = 0.05


def load_model():
    ev.args = ev.parse_args()
    ev.args.visual_token_num = 3499
    ev.args.voxel_ratio = 0.4
    ev.args.method = "cover"
    ev.args.fix_intrinsic = "on"
    ev.args.cover_mod = None
    ev.args.image_aspect_ratio = None
    model_path = os.path.join(ROOT, "model/llava-onevision-qwen2-7b-ov")
    model_name = ev.get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = ev.load_pretrained_model(
        model_path, None, model_name=model_name, device_map="auto",
        attn_implementation="flash_attention_2", visual_token_num=3499,
        voxel_ratio=0.4, token_method="cover",
        multimodal=True, overwrite_config={"image_aspect_ratio": None},
    )
    model.visual_token_num = 3499
    model.voxel_ratio = 0.4
    model.token_method = "cover"
    model.cover_mod = None
    model.cover_fps_lambda = 0.2
    model.eval()
    ev.tokenizer = tokenizer
    ev.model = model
    ev.image_processor = image_processor
    ev.device = "cuda"
    ev.frames_root = FRAMES
    ev.json_path = VAL
    ev.visual_token_num = 3499
    ev.voxel_ratio = 0.4
    ev.method = "cover"
    ev.method_label = "cover"
    ev.attn_implementation = "flash_attention_2"
    ev.fix_intrinsic = True
    ev.out_path = OUT
    return model


def scene_batch(scene_id):
    scene = os.path.join(FRAMES, scene_id)
    colors = ev.list_first_n_frames(os.path.join(scene, "color"))
    depths = [ev.load_depth(p) for p in ev.list_first_n_frames(os.path.join(scene, "depth"))]
    poses = [ev.load_pose(p) for p in ev.list_first_n_frames(os.path.join(scene, "pose"))]
    imgs = [ev.load_image(p) for p in colors]
    images = torch.stack(imgs).to(dtype=torch.float16, device="cuda")
    intrinsic = ev.build_intrinsic(scene, ev.Image.open(colors[0]).size)
    return images, depths, poses, intrinsic


def mask_of(model, images, depths, poses, intrinsic, mod):
    model.cover_mod = mod
    _, mask = model.cover(intrinsic, images, 14, depths, poses)
    return mask.detach().clone(), float(getattr(model, "_select_ms", 0.0)), dict(getattr(model, "_mod_info", {}) or {})


def changed(a, b):
    k = int(a.sum())
    moved = int((a ^ b).sum()) // 2
    return moved, moved / max(k, 1)


def diagnose(model, scenes):
    multi = tot = 0
    rows = []
    for scene_id in scenes:
        images, depths, poses, intrinsic = scene_batch(scene_id)
        base, base_ms, _ = mask_of(model, images, depths, poses, intrinsic, None)
        # occupancy from the same geometry the selector uses
        xyz = model.patch_xyz(intrinsic, 14, depths, poses).to(base.device).reshape(-1, 3)
        valid = torch.isfinite(xyz).all(-1) & (xyz.abs().sum(-1) > 1e-6)
        vox = torch.floor(xyz[valid] / model._last_voxel_size).long()
        _, inv, cnt = torch.unique(vox, dim=0, return_inverse=True, return_counts=True)
        multi += int((cnt > 1).sum())
        tot += int(cnt.numel())
        rec = {"scene": scene_id, "voxels": int(cnt.numel()), "multi": int((cnt > 1).sum()),
               "base_ms": round(base_ms, 1)}
        for mod in ("a2", "a3", "b1", "b2", "b4"):
            m, ms, info = mask_of(model, images, depths, poses, intrinsic, mod)
            moved, frac = changed(base, m)
            rec[mod] = {"moved": moved, "frac": round(frac, 4), "ms": round(ms, 1), **info}
        rows.append(rec)
        print(f"  {scene_id}: voxels {rec['voxels']} multi {rec['multi']} "
              f"a2 {rec['a2']['frac']:.3f} a3 {rec['a3']['frac']:.3f} "
              f"b1 {rec['b1']['frac']:.3f} (neighbors {rec['b1'].get('tail_got', 0)}) "
              f"b2 {rec['b2']['frac']:.3f} b4 {rec['b4']['frac']:.3f}", flush=True)
        del images, depths, poses
        torch.cuda.empty_cache()
    return multi / max(tot, 1), rows


def exact(answer, gts):
    a = answer.lower()
    return any(a == g.lower() for g in gts)


def score_pair(rows, cover_by_id, ann_by_id):
    em = wins = losses = 0
    sel = gen = 0.0
    n_time = 0
    for i, row in enumerate(rows):
        qid = row["question_id"]
        ann = ann_by_id[qid]
        gts = ann["answers"] if isinstance(ann["answers"], list) else [ann["answers"]]
        ok = exact(row["answer"], gts)
        base = exact(cover_by_id[qid]["answer"], gts)
        em += int(ok)
        if ok and not base:
            wins += 1
        elif base and not ok:
            losses += 1
        if i > 0:
            sel += row.get("select_ms", 0.0)
            gen += row["gen_time"]
            n_time += 1
    return {
        "em": em / len(rows),
        "correct": em,
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "select_ms": sel / max(n_time, 1),
        "total_ms": gen / max(n_time, 1) * 1000,
    }


def main():
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    with open(VAL) as f:
        anns = json.load(f)[:N]
    scenes = []
    for a in anns:
        if a["scene_id"] not in scenes:
            scenes.append(a["scene_id"])
    print(f"first {N} questions, {len(scenes)} scenes", flush=True)
    model = load_model()
    print("diagnosing selection change (no generation)", flush=True)
    multi_frac, rows = diagnose(model, scenes)
    mean = lambda mod: sum(r[mod]["frac"] for r in rows) / len(rows)
    a2_frac, a3_frac = mean("a2"), mean("a3")
    print(f"multi-observation voxels: {multi_frac:.3f}", flush=True)
    print(f"mean token change  a2 {a2_frac:.3f}  a3 {a3_frac:.3f}", flush=True)
    with open(os.path.join(OUT, "diag.json"), "w") as f:
        json.dump({"multi_frac": multi_frac, "a2": a2_frac, "a3": a3_frac, "scenes": rows}, f, indent=2)

    mods = []
    if a2_frac >= CHANGE_MIN:
        mods.append("a2")
    else:
        print(f"skip a2: only {a2_frac:.1%} of selected tokens change", flush=True)
    if multi_frac < 0.5 or a3_frac < CHANGE_MIN:
        print(f"replace a3 with b4 (multi-voxel {multi_frac:.1%}, token change {a3_frac:.1%})", flush=True)
        mods.append("b4")
    else:
        mods.append("a3")
    mods += ["b1", "b2", "c1", "c2"]

    ev.json_path = os.path.join(OUT, "val100.json")
    with open(ev.json_path, "w") as f:
        json.dump(anns, f)
    for mod in mods:
        done = os.path.join(OUT, f"{mod}_3499.jsonl")
        if os.path.exists(done):
            n_rows = sum(1 for line in open(done) if not json.loads(line).get("_summary"))
            if n_rows >= N:
                print(f"keep existing {mod} ({n_rows})", flush=True)
                continue
        print(f"run {mod} on {N}", flush=True)
        model.cover_mod = mod
        ev.args.cover_mod = mod
        ev.out_fname = f"{mod}_3499.jsonl"
        ev.method_label = mod
        ev.main()

    cover_rows = []
    with open(COVER) as f:
        for line in f:
            row = json.loads(line)
            if row.get("_summary"):
                continue
            cover_rows.append(row)
            if len(cover_rows) == N:
                break
    ann_by_id = {a["question_id"]: a for a in anns}
    cover_by_id = {r["question_id"]: r for r in cover_rows}
    base_correct = sum(exact(r["answer"], ann_by_id[r["question_id"]]["answers"]
                             if isinstance(ann_by_id[r["question_id"]]["answers"], list)
                             else [ann_by_id[r["question_id"]]["answers"]]) for r in cover_rows)
    base_gen = sum(r["gen_time"] for r in cover_rows[1:]) / (N - 1) * 1000
    base_sel = sum(r["base_ms"] for r in rows) / len(rows)
    print("\nMethod\tEM\tWins vs CoVeR\tLosses vs CoVeR\tNet\tSelector ms\tTotal ms")
    print(f"CoVeR\t{base_correct / N:.4f}\t-\t-\t-\t{base_sel:.1f}\t{base_gen:.1f}")
    summary = []
    for mod in mods:
        got = []
        with open(os.path.join(OUT, f"{mod}_3499.jsonl")) as f:
            for line in f:
                row = json.loads(line)
                if not row.get("_summary"):
                    got.append(row)
        sc = score_pair(got, cover_by_id, ann_by_id)
        summary.append({"method": mod, **sc})
        print(f"{mod}\t{sc['em']:.4f}\t{sc['wins']}\t{sc['losses']}\t{sc['net']}\t{sc['select_ms']:.1f}\t{sc['total_ms']:.1f}")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({"multi_frac": multi_frac, "mods": mods, "cover_em": base_correct / N,
                   "cover_select_ms": base_sel, "cover_total_ms": base_gen, "rows": summary}, f, indent=2)


if __name__ == "__main__":
    main()
