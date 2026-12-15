"""
[EMQ] OpenEQA: export answers for the official LLM-Match scorer, and collect its scores.

  python scripts/openeqa_export.py                # write predictions + the matching question subset
  python scripts/openeqa_export.py --collect      # after scoring: summarize the -metrics.json files

Export writes, from results/emq/full_openeqa.jsonl (scripts/emq_lab.py --dataset openeqa):
  results/openeqa/preds/<method>_<pct>.json     [{"question_id", "answer"}], one file per method and budget
  results/openeqa/questions_answered.json       the questions those files cover (pass it as --dataset)

Scoring (needs an OpenAI key; the scorer sends each question, reference and prediction to the OpenAI API):
  cd third_party/open-eqa
  python evaluate-predictions.py ../../results/openeqa/preds/emq_8.json \
      --dataset ../../results/openeqa/questions_answered.json --output-directory ../../results/openeqa/metrics

Collect prints LLM-Match per method and budget (mean of 100*(clip(score,1,5)-1)/4, as the scorer prints).
Only when every one of the 1,636 questions (ScanNet + HM3D) is scored does it write
results/emq/openeqa_lmatch.json, which fills the OpenEQA column of the report's published-comparison table;
a ScanNet-only score is not comparable to the published numbers.
"""
import argparse
import glob
import json
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results/emq/full_openeqa.jsonl")
OUT = os.path.join(ROOT, "results/openeqa")
DATA = os.path.join(ROOT, "third_party/open-eqa/data/open-eqa-v0.json")
PCT = {700: 8, 1487: 17, 2274: 26, 3762: 43, 4899: 56}
NAME = {"cover": "cover", "wem:pool=full:fill=1": "emq"}
# [DIEM] the configuration chosen on the dev splits (results/det_grid_decision.json), exported as diem_<pct>.json;
# ScanNet episodes from results/emq/diem/final_openeqa{,_hi}.jsonl (CoVeR's answers for the same questions are in RES)
DIEM_RES = [os.path.join(ROOT, "results/emq/diem", f) for f in ("final_openeqa.jsonl", "final_openeqa_hi.jsonl")]
_dec = os.path.join(ROOT, "results/det_grid_decision.json")
if os.path.exists(_dec):
    NAME[json.load(open(_dec))["variant"]] = "diem"


def export():
    recs = {}
    for path in [RES] + [f for f in DIEM_RES if os.path.exists(f)]:
        for line in open(path):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("_summary"):
                continue
            recs.setdefault(r["question_id"], {"question_id": r["question_id"], "res": {}})["res"].update(r["res"])
    data = json.load(open(DATA))
    preds = {}
    for r in recs.values():
        for key, v in r["res"].items():
            var, K = key.rsplit("@", 1)
            if var in NAME and int(K) in PCT:
                preds.setdefault(f"{NAME[var]}_{PCT[int(K)]}", []).append({"question_id": r["question_id"], "answer": v["answer"]})
    os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    answered = None
    for name, p in sorted(preds.items()):
        json.dump(p, open(os.path.join(OUT, "preds", f"{name}.json"), "w"), indent=1)
        ids = {x["question_id"] for x in p}
        answered = ids if answered is None else answered & ids
        print(f"{name}: {len(p)} answers")
    sub = [x for x in data if x["question_id"] in (answered or set())]
    json.dump(sub, open(os.path.join(OUT, "questions_answered.json"), "w"), indent=1)
    n_sc = sum("scannet" in x["episode_history"] for x in sub)
    print(f"questions_answered.json: {len(sub)} of {len(data)} ({n_sc} ScanNet, {len(sub) - n_sc} HM3D)")


def collect():
    data = json.load(open(DATA))
    rows, full = {}, {}
    for path in sorted(glob.glob(os.path.join(OUT, "metrics", "*-metrics.json"))):
        name = os.path.basename(path).replace("-metrics.json", "")
        scores = json.load(open(path))
        s = 100.0 * (np.clip(np.array(list(scores.values()), dtype=float), 1, 5) - 1) / 4
        rows[name] = (len(scores), float(s.mean()))
        print(f"{name:10s} n={len(scores):5d}  LLM-Match {s.mean():.1f}")
        if name.startswith("emq_") and len(scores) == len(data):
            full[name.split("_")[1]] = round(float(s.mean()), 2)
    json.dump(rows, open(os.path.join(OUT, "lmatch_summary.json"), "w"), indent=1)
    if full:
        json.dump(full, open(os.path.join(ROOT, "results/emq/openeqa_lmatch.json"), "w"), indent=1)
        print("wrote results/emq/openeqa_lmatch.json:", full)
    else:
        print("not all 1,636 questions scored: results/emq/openeqa_lmatch.json not written (published column stays TODO)")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--collect", action="store_true")
    collect() if p.parse_args().collect else export()
