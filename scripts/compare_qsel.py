"""
Compare eval_scanqa.py runs in one folder: accuracy per run and paired
win/loss against the CoVeR run with the same token budget.

    python scripts/compare_qsel.py results/qsel_full [--json data/ScanQA/ScanQA_v1.0_val.json]
"""
import argparse, glob, json, os

ap = argparse.ArgumentParser()
ap.add_argument("folder")
ap.add_argument("--json", default=None, help="annotation file (default: taken from the run summaries' json_path, else ScanQA val)")
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.folder, "*.jsonl")))
runs = {}
json_path = args.json
for f in files:
    rows = [json.loads(l) for l in open(f)]
    summ = rows[0] if rows and rows[0].get("_summary") else {}
    runs[os.path.basename(f)[:-6]] = (summ, [r for r in rows if "question_id" in r])
json_path = json_path or "data/ScanQA/ScanQA_v1.0_val.json"
gt = {a["question_id"]: a["answers"] for a in json.load(open(json_path))}

def correct(r):
    return any(r["answer"].strip().lower() == g.strip().lower() for g in gt[r["question_id"]])

acc = {}
for name, (summ, rows) in runs.items():
    acc[name] = {r["question_id"]: correct(r) for r in rows}
    n = len(rows)
    print(f"{name:<28} n={n:<5} EM@1={sum(acc[name].values())/max(n,1):.4f}  kept={summ.get('avg_kept_visual', float('nan')):.0f}  "
          f"t={summ.get('avg_gen_time_ms', float('nan')):.0f}ms")

print("\npaired vs CoVeR at the same budget (wins = CoVeR wrong & method right):")
for base in [n for n in runs if n.startswith("cover_")]:
    budget = base.split("_")[1]
    for name in runs:
        if name == base or f"_{budget}_" not in name + "_":
            continue
        ids = set(acc[base]) & set(acc[name])
        if not ids:
            continue
        w = sum((not acc[base][i]) and acc[name][i] for i in ids)
        l = sum(acc[base][i] and not acc[name][i] for i in ids)
        print(f"  {base:<12} -> {name:<28} n={len(ids):<5} wins={w:4d} losses={l:4d} net={w-l:+d}")
