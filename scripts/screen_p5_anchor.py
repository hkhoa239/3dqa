"""P5-mean versus P5-anchor on the next 20 ScanQA val scenes.

Same partition and anchor. P5-mean writes the projector average of the group;
P5-anchor leaves the original projector feature at that patch. CoVeR answers
are read from the existing 3499-token run.
"""
import json
import os
import sys
from collections import OrderedDict
from math import comb

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_scanqa as ev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "data/ScanQA/ScanQA_v1.0_val.json")
FRAMES = os.path.join(ROOT, "data/scannetv2/ScanQA_uniform12")
COVER = os.path.join(ROOT, "results/qsel_full/cover_3499.jsonl")
PILOT = os.path.join(ROOT, "results/content/val200.json")
OUT = os.path.join(ROOT, "results/content/holdout")
PER_SCENE = 10
N_SCENES = 20
SKIP_SCENES = 20
METHODS = ["p5", "p5a"]
K = 3499


def subset():
    with open(VAL) as f:
        anns = json.load(f)
    pilot_ids = {a["question_id"] for a in json.load(open(PILOT))}
    order = list(OrderedDict((a["scene_id"], None) for a in anns).keys())
    scenes = order[SKIP_SCENES:SKIP_SCENES + N_SCENES]
    picked = []
    seen = {s: 0 for s in scenes}
    for a in anns:
        sid = a["scene_id"]
        if sid in seen and seen[sid] < PER_SCENE:
            picked.append(a)
            seen[sid] += 1
    overlap = pilot_ids & {a["question_id"] for a in picked}
    if overlap or len(picked) != PER_SCENE * N_SCENES or any(n < PER_SCENE for n in seen.values()):
        raise RuntimeError(f"bad holdout: n={len(picked)} overlap={len(overlap)} counts={seen}")
    return picked, scenes


def load_model():
    ev.args = ev.parse_args()
    ev.args.visual_token_num = K
    ev.args.voxel_ratio = 0.4
    ev.args.method = "p5"
    ev.args.fix_intrinsic = "on"
    ev.args.cover_mod = None
    ev.args.image_aspect_ratio = None
    model_path = os.path.join(ROOT, "model/llava-onevision-qwen2-7b-ov")
    model_name = ev.get_model_name_from_path(model_path)
    tokenizer, model, image_processor, _ = ev.load_pretrained_model(
        model_path, None, model_name=model_name, device_map="auto",
        attn_implementation="flash_attention_2", visual_token_num=K,
        voxel_ratio=0.4, token_method="p5",
        multimodal=True, overwrite_config={"image_aspect_ratio": None},
    )
    model.visual_token_num = K
    model.voxel_ratio = 0.4
    model.token_method = "p5"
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
    ev.method = "p5"
    ev.method_label = "p5"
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


def mcnemar_exact(wins, losses):
    """Two-sided exact McNemar: binomial test on the discordant pairs."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def n_rows(path):
    if not os.path.exists(path):
        return 0
    return sum(1 for line in open(path) if not json.loads(line).get("_summary"))


def smoke_masks(model, ann):
    """One question, both modes. The kept positions must match."""
    masks = {}
    answers = {}
    for mode in METHODS:
        model.token_method = mode
        ev.method = mode
        out = ev.answer_one_sample(ann["question"], os.path.join(FRAMES, ann["scene_id"]))
        masks[mode] = model._last_index_masks.detach().clone()
        answers[mode] = out["answer"]
        print(f"smoke {mode}: kept {out['kept_visual']} answer {out['answer']!r} "
              f"select {out['select_ms']:.0f} ms", flush=True)
        if abs(out["kept_visual"] - K) > 12:
            raise RuntimeError(f"{mode} kept {out['kept_visual']}")
    if not torch.equal(masks["p5"], masks["p5a"]):
        moved = int((masks["p5"] ^ masks["p5a"]).sum())
        raise RuntimeError(f"P5-mean and P5-anchor masks differ in {moved} positions")
    print("smoke masks identical", flush=True)
    return answers


def score(rows, cover_by_id, ann_by_id):
    em = wins = losses = 0
    sel = gen = 0.0
    n_time = 0
    for i, row in enumerate(rows):
        qid = row["question_id"]
        ok = exact(row["answer"], gts_of(ann_by_id[qid]))
        base = exact(cover_by_id[qid]["answer"], gts_of(ann_by_id[qid]))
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
        "em": em / len(rows), "correct": em, "wins": wins, "losses": losses,
        "net": wins - losses, "mcnemar_p": mcnemar_exact(wins, losses),
        "select_ms": sel / max(n_time, 1), "total_ms": gen / max(n_time, 1) * 1000,
    }


def discordant(a_rows, b_rows, ann_by_id):
    """Wins of A over B: A correct and B wrong."""
    wins = losses = 0
    for a, b in zip(a_rows, b_rows):
        if a["question_id"] != b["question_id"]:
            raise RuntimeError("row order differs")
        gs = gts_of(ann_by_id[a["question_id"]])
        ok_a, ok_b = exact(a["answer"], gs), exact(b["answer"], gs)
        if ok_a and not ok_b:
            wins += 1
        elif ok_b and not ok_a:
            losses += 1
    return wins, losses


def load_rows(path):
    rows = []
    with open(path) as f:
        for line in f:
            row = json.loads(line)
            if not row.get("_summary"):
                rows.append(row)
    return rows


def main():
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    anns, scenes = subset()
    print(f"{len(anns)} questions, scenes {scenes[0]} .. {scenes[-1]}", flush=True)
    with open(os.path.join(OUT, "val200.json"), "w") as f:
        json.dump(anns, f)
    ev.json_path = os.path.join(OUT, "val200.json")

    model = load_model()
    smoke_masks(model, anns[0])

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
    cover_ms = sum(cover_by_id[a["question_id"]]["gen_time"] for a in anns[1:]) / (len(anns) - 1) * 1000

    got = {mode: load_rows(os.path.join(OUT, f"{mode}_3499.jsonl")) for mode in METHODS}
    mean_vs_anchor_w, mean_vs_anchor_l = discordant(got["p5"], got["p5a"], ann_by_id)
    print("\nMethod\tEM\tWins vs CoVeR\tLosses\tNet\tMcNemar p\tSelector ms\tTotal ms")
    print(f"CoVeR\t{base_correct / len(anns):.4f}\t-\t-\t-\t-\t-\t{cover_ms:.1f}")
    summary = []
    labels = {"p5": "P5-mean", "p5a": "P5-anchor"}
    for mode in METHODS:
        sc = score(got[mode], cover_by_id, ann_by_id)
        summary.append({"method": labels[mode], **sc})
        print(f"{labels[mode]}\t{sc['em']:.4f}\t{sc['wins']}\t{sc['losses']}\t{sc['net']}\t"
              f"{sc['mcnemar_p']:.3f}\t{sc['select_ms']:.1f}\t{sc['total_ms']:.1f}")
    p_ma = mcnemar_exact(mean_vs_anchor_w, mean_vs_anchor_l)
    print(f"P5-mean vs P5-anchor: wins {mean_vs_anchor_w} losses {mean_vs_anchor_l} "
          f"net {mean_vs_anchor_w - mean_vs_anchor_l} McNemar p {p_ma:.3f}")
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump({
            "n": len(anns), "scenes": scenes, "K": K,
            "cover_correct": base_correct, "cover_total_ms": cover_ms,
            "mean_vs_anchor": {
                "wins": mean_vs_anchor_w, "losses": mean_vs_anchor_l,
                "net": mean_vs_anchor_w - mean_vs_anchor_l, "mcnemar_p": p_ma,
            },
            "rows": summary,
        }, f, indent=2)


if __name__ == "__main__":
    main()
