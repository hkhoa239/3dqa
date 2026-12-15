"""
Pre-declared selection rule for the deterministic grid on the dev splits (logs/run_det_grid.sh):
  candidates = deterministic configs {beta 0, 0.15, 0.25 at voxel ratio 0.4} + {beta 0, 0.15 at ratio 0.8};
  score = mean EM over the 6 dev cells (ScanQA dev at 787/1225/2012, SQA3D val subsample at 700/1487/2274);
  choose the highest score; scores within 0.05 count as ties -> smaller beta, then ratio 0.4.
Also reports CIDEr/ROUGE on ScanQA dev and the deterministic-vs-seed-0 comparison. -> results/det_grid_decision.json
"""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

B = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
CFG = {"det b0 c0.4": B + ":avox=0.4:det=1", "det b0.15 c0.4": B + ":avox=0.4:foc=0.15:fsrc=llava:ftxt=full:det=1",
       "det b0.25 c0.4": B + ":avox=0.4:foc=0.25:fsrc=llava:ftxt=full:det=1", "det b0 c0.8": B + ":avox=0.8:det=1",
       "det b0.15 c0.8": B + ":avox=0.8:foc=0.15:fsrc=llava:ftxt=full:det=1"}
REF = {"A seed0": B + ":avox=0.4", "B seed0": B + ":avox=0.4:foc=0.25:fsrc=llava:ftxt=full", "CoVeR": "cover"}
ORDER = {"det b0 c0.4": 0, "det b0 c0.8": 1, "det b0.15 c0.4": 2, "det b0.15 c0.8": 3, "det b0.25 c0.4": 4}
CELLS = [("scanqadev", K) for K in (787, 1225, 2012)] + [("sqaval", K) for K in (700, 1487, 2274)]
rows = {}
# reference entries reused from the first (pre-fix) run's archive, then the restarted run's outputs
FILES = ("results/emq/diem/detgrid_scanqadev_refs.jsonl", "results/emq/diem/detgrid_sqaval_a_refs.jsonl",
         "results/emq/diem/detgrid_scanqadev.jsonl", "results/emq/diem/detgrid_sqaval_a.jsonl", "results/emq/diem/detgrid_sqaval_b.jsonl")
for f in FILES:
    if not os.path.exists(f):
        continue
    for line in open(f):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault((("scanqadev" if "scanqadev" in f else "sqaval"), str(r["question_id"])), r)["res"].update(r["res"])
tab = {}
for ds, K in CELLS:
    qs = [q for (d, q) in rows if d == ds and all(f"{v}@{K}" in rows[(d, q)]["res"] for v in list(CFG.values()) + list(REF.values()))]
    for name, v in list(CFG.items()) + list(REF.items()):
        ok = [rows[(ds, q)]["res"][f"{v}@{K}"]["ok"] for q in qs]
        e = dict(n=len(qs), em=100 * sum(ok) / len(qs))
        if ds == "scanqadev":
            ans = [rows[(ds, q)]["res"][f"{v}@{K}"]["answer"] for q in qs]
            refs = [rows[(ds, q)]["gts"] for q in qs]
            e.update(cider=100 * cider_d(ans, refs), rouge=100 * rouge_l(ans, refs))
        tab.setdefault(name, {})[f"{ds}@{K}"] = e
score = {k: st.mean(tab[k][f"{d}@{K}"]["em"] for d, K in CELLS) for k in list(CFG) + list(REF)}
best = max(CFG, key=lambda k: score[k])
tied = [k for k in CFG if score[best] - score[k] <= 0.05]
choice = min(tied, key=lambda k: ORDER[k])
json.dump(dict(table=tab, score=score, best=best, choice=choice, variant=CFG[choice]), open("results/det_grid_decision.json", "w"), indent=1)
print("| config | " + " | ".join(f"{d} {K}" for d, K in CELLS) + " | mean EM |\n|" + "---|" * (len(CELLS) + 2))
for k in sorted(score, key=lambda k: -score[k]):
    cells = []
    for d, K in CELLS:
        e = tab[k][f"{d}@{K}"]
        cells.append(f"{e['em']:.2f}" + (f" ({e['cider']:.1f}/{e['rouge']:.1f})" if "cider" in e else ""))
    print(f"| {k} | " + " | ".join(cells) + f" | {score[k]:.2f} |")
print("\nCHOICE:", choice, "->", CFG[choice])
