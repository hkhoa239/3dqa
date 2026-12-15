"""P5 local merge on ScanQA val questions [400:600).

CoVeR answers come from the existing 3499-token run.
"""
import json
import os
import sys
from math import comb

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_scanqa as ev

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VAL = os.path.join(ROOT, "data/ScanQA/ScanQA_v1.0_val.json")
FRAMES = os.path.join(ROOT, "data/scannetv2/ScanQA_uniform12")
COVER = os.path.join(ROOT, "results/qsel_full/cover_3499.jsonl")
OUT = os.path.join(ROOT, "results/content/q400_600")
START, END = 400, 600
K = 3499


def mcnemar_exact(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(comb(n, i) for i in range(k + 1))
    return min(1.0, 2.0 * tail / (2 ** n))


def exact(answer, gts):
    return any(answer.lower() == g.lower() for g in gts)


def gts_of(ann):
    answers = ann["answers"]
    return answers if isinstance(answers, list) else [answers]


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
    ev.out_fname = "p5_3499.jsonl"
    return model


def main():
    os.chdir(ROOT)
    os.makedirs(OUT, exist_ok=True)
    anns = json.load(open(VAL))[START:END]
    assert len(anns) == END - START
    with open(os.path.join(OUT, "val200.json"), "w") as f:
        json.dump(anns, f)
    ev.json_path = os.path.join(OUT, "val200.json")
    done = os.path.join(OUT, "p5_3499.jsonl")
    n_have = 0
    if os.path.exists(done):
        n_have = sum(1 for line in open(done) if not json.loads(line).get("_summary"))
    if n_have < len(anns):
        print(f"run p5 on {len(anns)}: {anns[0]['question_id']} .. {anns[-1]['question_id']}", flush=True)
        load_model()
        ev.main()
    else:
        print(f"keep existing p5 ({n_have})", flush=True)

    cover = {}
    for line in open(COVER):
        row = json.loads(line)
        if not row.get("_summary"):
            cover[row["question_id"]] = row
    rows = []
    for line in open(done):
        row = json.loads(line)
        if not row.get("_summary"):
            rows.append(row)
    ann_by = {a["question_id"]: a for a in anns}
    em = wins = losses = 0
    for row in rows:
        gs = gts_of(ann_by[row["question_id"]])
        ok = exact(row["answer"], gs)
        base = exact(cover[row["question_id"]]["answer"], gs)
        em += int(ok)
        if ok and not base:
            wins += 1
        elif base and not ok:
            losses += 1
    cover_correct = sum(exact(cover[a["question_id"]]["answer"], gts_of(a)) for a in anns)
    cover_ms = sum(cover[a["question_id"]]["gen_time"] for a in anns[1:]) / (len(anns) - 1) * 1000
    sel = sum(r["select_ms"] for r in rows[1:]) / (len(rows) - 1)
    gen = sum(r["gen_time"] for r in rows[1:]) / (len(rows) - 1) * 1000
    summary = {
        "range": [START, END],
        "first": anns[0]["question_id"],
        "last": anns[-1]["question_id"],
        "cover_correct": cover_correct,
        "cover_em": cover_correct / len(anns),
        "cover_total_ms": cover_ms,
        "p5_correct": em,
        "p5_em": em / len(rows),
        "wins": wins,
        "losses": losses,
        "net": wins - losses,
        "mcnemar_p": mcnemar_exact(wins, losses),
        "select_ms": sel,
        "total_ms": gen,
    }
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
