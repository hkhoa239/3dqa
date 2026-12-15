"""Screen P1, P5, P7, P9, P6, and P14 on 200 ScanQA questions.

The slice is the first 10 questions of each of the first 20 val scenes.
CoVeR answers are read from the existing 3499-token run and are not regenerated.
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
OUT = os.path.join(ROOT, "results/content")
PER_SCENE = 10
N_SCENES = 20
METHODS = ["p1", "p5", "p7", "p9", "p6", "p14"]
K = 3499


def subset():
    with open(VAL) as f:
        anns = json.load(f)
    scenes, picked = [], []
    for a in anns:
        sid = a["scene_id"]
        if sid not in scenes:
            if len(scenes) >= N_SCENES:
                break
            scenes.append(sid)
        if scenes.index(sid) < N_SCENES and sum(1 for p in picked if p["scene_id"] == sid) < PER_SCENE:
            picked.append(a)
    return picked, scenes


def load_model():
    ev.args = ev.parse_args()
    ev.args.visual_token_num = K
    ev.args.voxel_ratio = 0.4
    ev.args.method = "p1"
    ev.args.fix_intrinsic = "on"
    ev.args.cover_mod = None
    ev.args.image_aspect_ratio = None
    model_path = os.path.join(ROOT, "model/llava-onevision-qwen2-7b-ov")
    model_name = ev.get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = ev.load_pretrained_model(
        model_path, None, model_name=model_name, device_map="auto",
        attn_implementation="flash_attention_2", visual_token_num=K,
        voxel_ratio=0.4, token_method="p1",
        multimodal=True, overwrite_config={"image_aspect_ratio": None},
    )
    model.visual_token_num = K
    model.voxel_ratio = 0.4
    model.token_method = "p1"
    model.cover_mod = None
    model.cover_fps_lambda = 0.2
    model.p14_layers = 4
    model.eval()
    ev.tokenizer = tokenizer
    ev.model = model
    ev.image_processor = image_processor
    ev.device = "cuda"
    ev.frames_root = FRAMES
    ev.visual_token_num = K
    ev.voxel_ratio = 0.4
    ev.method = "p1"
    ev.method_label = "p1"
    ev.attn_implementation = "flash_attention_2"
    ev.fix_intrinsic = True
    ev.out_path = OUT
    return model


def exact(answer, gts):
    a = answer.lower()
    return any(a == g.lower() for g in gts)


def gts_of(ann):
    answers = ann["answers"]
    return answers if isinstance(answers, list) else [answers]


def score_pair(rows, cover_by_id, ann_by_id):
    em = wins = losses = 0
    sel = gen = shallow = 0.0
    n_time = 0
    kept = []
    for i, row in enumerate(rows):
        qid = row["question_id"]
        ok = exact(row["answer"], gts_of(ann_by_id[qid]))
        base = exact(cover_by_id[qid]["answer"], gts_of(ann_by_id[qid]))
        em += int(ok)
        if ok and not base:
            wins += 1
        elif base and not ok:
            losses += 1
        kept.append(row["kept_visual"])
        if i > 0:
            sel += row.get("select_ms", 0.0)
            gen += row["gen_time"]
            shallow += row.get("shallow_ms", 0.0)
            n_time += 1
    return {
        "em": em / len(rows),
        "correct": em,
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "select_ms": sel / max(n_time, 1),
        "shallow_ms": shallow / max(n_time, 1),
        "total_ms": gen / max(n_time, 1) * 1000,
        "kept": sum(kept) / len(kept),
    }


def n_rows(path):
    if not os.path.exists(path):
        return 0
    return sum(1 for line in open(path) if not json.loads(line).get("_summary"))


def smoke(model, ann, mode):
    model.token_method = mode
    ev.method = mode
    ev.model.sketch_question = ann["question"]
    out = ev.answer_one_sample(ann["question"], os.path.join(FRAMES, ann["scene_id"]))
    kept = out["kept_visual"]
    info = getattr(model, "_content_info", {}) or {}
    print(f"smoke {mode}: kept {kept} answer {out['answer']!r} "
          f"select {out['select_ms']:.0f} ms shallow {out['shallow_ms']:.0f} ms "
          f"gen {out['gen_time']*1000:.0f} ms info {info}", flush=True)
    if abs(kept - K) > 12:
        raise RuntimeError(f"{mode} kept {kept}, expected {K}")
    return out


def main():
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    anns, scenes = subset()
    assert len(anns) == PER_SCENE * N_SCENES, len(anns)
    print(f"{len(anns)} questions, {len(scenes)} scenes: {scenes[0]} .. {scenes[-1]}", flush=True)
    with open(os.path.join(OUT, "val200.json"), "w") as f:
        json.dump(anns, f)
    ev.json_path = os.path.join(OUT, "val200.json")

    model = load_model()
    smoke(model, anns[0], "p5")
    smoke(model, anns[0], "p14")

    for mode in METHODS:
        done = os.path.join(OUT, f"{mode}_3499.jsonl")
        if n_rows(done) >= len(anns):
            print(f"keep existing {mode}", flush=True)
            continue
        print(f"run {mode} on {len(anns)}", flush=True)
        model.token_method = mode
        ev.method = mode
        ev.method_label = mode
        ev.out_fname = f"{mode}_3499.jsonl"
        ev.main()

    cover_by_id = {}
    with open(COVER) as f:
        for line in f:
            row = json.loads(line)
            if not row.get("_summary"):
                cover_by_id[row["question_id"]] = row
    ann_by_id = {a["question_id"]: a for a in anns}
    base_correct = sum(exact(cover_by_id[a["question_id"]]["answer"], gts_of(a)) for a in anns)
    print("\nMethod\tEM\tWins vs CoVeR\tLosses\tNet\tSelector ms\tShallow ms\tTotal ms\tKept")
    print(f"CoVeR\t{base_correct / len(anns):.4f}\t-\t-\t-\t-\t-\t-\t3499")
    summary = []
    for mode in METHODS:
        got = []
        with open(os.path.join(OUT, f"{mode}_3499.jsonl")) as f:
            for line in f:
                row = json.loads(line)
                if not row.get("_summary"):
                    got.append(row)
        sc = score_pair(got, cover_by_id, ann_by_id)
        summary.append({"method": mode, **sc})
        print(f"{mode}\t{sc['em']:.4f}\t{sc['wins']}\t{sc['losses']}\t{sc['net']}\t"
              f"{sc['select_ms']:.1f}\t{sc['shallow_ms']:.1f}\t{sc['total_ms']:.1f}\t{sc['kept']:.0f}")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({
            "n": len(anns), "scenes": scenes, "K": K,
            "placement": {
                "p5": "mean projector feature at the component's vision medoid, raster order",
                "p7": "leaf mean at the first valid pixel of the leaf, raster order",
                "p6": "original medoid features plus summary means at the first discarded pixel of each cell",
                "p14": "kept hidden states stay in original order; position ids stay the pre-prune indices",
            },
            "cover_correct": base_correct,
            "rows": summary,
        }, f, indent=2)


if __name__ == "__main__":
    main()
