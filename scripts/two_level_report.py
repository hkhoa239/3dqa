"""
Two-level track, test results: question-free two-level (tl16:gf1, 3 seeds) vs our single-stage method (same seeds;
report runs xd_*, plus the new budgets ScanQA 394 / SQA3D 350 from the two-level job), CORA's and CoVeR's published
LLaVA-OneVision-7B numbers (CORA arXiv 2611.39210 Table 2, as extracted). EM on the questions present for all three
seeds of both methods (full split when complete); ScanQA also CIDEr / ROUGE-L. Paired: two-level seed s vs
single-stage seed s (net, exact McNemar p).  -> results/two_level/test_report.json
"""
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
T = "tl16:gf1"
CORA = {394: 25.58, 787: 27.81, 1225: 28.06, 2012: 28.60, 350: 47.57, 700: 50.75, 1487: 51.69, 2274: 51.77}
COVER = {394: 22.91, 787: 27.10, 1225: 27.90, 2012: 28.50, 350: 45.27, 700: 48.60, 1487: 51.20, 2274: 51.70}
PCT = {394: "4.5", 787: "9", 1225: "14", 2012: "23", 350: "4", 700: "8", 1487: "17", 2274: "26"}
N = {"scanqa": 4675, "sqa": 3519}


def load(paths):
    rows = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if not r.get("_summary"):
                    e = rows.setdefault(r["question_id"], {"gts": r.get("gts"), "res": {}})
                    e["res"].update(r["res"])
                    e["gts"] = e["gts"] or r.get("gts")
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def key(base, s, K):
    return f"{base}@{K}" if s == 0 else f"{base}:seed={s}@{K}"


out = {}
print("| data | budget | n | CoVeR (pub.) | CORA (pub.) | single-stage, mean+-std | two-level, mean+-std | two-level seeds | "
      "two-level - CORA | seeds > CORA | two-level vs single, net per seed (p) | CIDEr / ROUGE-L: single -> two-level |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for ds, Ks in (("scanqa", (394, 787, 1225, 2012)), ("sqa", (350, 700, 1487, 2274))):
    tlr = load([f"results/emq/two_level/tl_{ds}.jsonl"])
    for K in Ks:
        sr = load([f"results/emq/diem/xd_{ds}_{K}.jsonl", f"results/emq/diem/xd_seeds_{ds}_{K}.jsonl",
                   f"results/emq/two_level/tl_{ds}.jsonl"])
        qs = [q for q in tlr if all(key(T, s, K) in tlr[q]["res"] for s in (0, 1, 2))
              and q in sr and all(key(A, s, K) in sr[q]["res"] for s in (0, 1, 2))]
        if not qs:
            print(f"| {ds} | {PCT[K]}% | 0 | {COVER[K]} | {CORA[K]} | pending | pending | | | | | |")
            continue
        res = {}
        for nm, rows, base in (("single", sr, A), ("two", tlr, T)):
            per = []
            for s in (0, 1, 2):
                e = dict(em=100 * sum(rows[q]["res"][key(base, s, K)]["ok"] for q in qs) / len(qs))
                if ds == "scanqa":
                    ans = [rows[q]["res"][key(base, s, K)]["answer"] for q in qs]
                    refs = [tlr[q]["gts"] for q in qs]
                    e.update(cider=100 * cider_d(ans, refs), rouge=100 * rouge_l(ans, refs))
                per.append(e)
            res[nm] = {m: (st.mean(e[m] for e in per), st.stdev(e[m] for e in per)) for m in per[0]}
            res[nm]["per_seed_em"] = [e["em"] for e in per]
        pr = []
        for s in (0, 1, 2):
            b = sum(tlr[q]["res"][key(T, s, K)]["ok"] and not sr[q]["res"][key(A, s, K)]["ok"] for q in qs)
            c = sum(sr[q]["res"][key(A, s, K)]["ok"] and not tlr[q]["res"][key(T, s, K)]["ok"] for q in qs)
            pr.append((b - c, mc(b, c)))
        m2, s2 = res["two"]["em"]
        m1, s1 = res["single"]["em"]
        above = sum(p > CORA[K] for p in res["two"]["per_seed_em"])
        out[f"{ds}@{K}"] = dict(n=len(qs), full=len(qs) == N[ds], single=res["single"], two=res["two"], paired=pr,
                                cora=CORA[K], cover=COVER[K], seeds_above_cora=above)
        cr = "-"
        if ds == "scanqa":
            cr = (f"{res['single']['cider'][0]:.1f} / {res['single']['rouge'][0]:.1f} -> "
                  f"{res['two']['cider'][0]:.1f} / {res['two']['rouge'][0]:.1f}")
        tag = "" if len(qs) == N[ds] else " (partial)"
        print(f"| {ds} | {PCT[K]}%{tag} | {len(qs)} | {COVER[K]} | {CORA[K]} | {m1:.2f}+-{s1:.2f} | {m2:.2f}+-{s2:.2f} | "
              + "/".join(f"{x:.2f}" for x in res["two"]["per_seed_em"]) + f" | {m2 - CORA[K]:+.2f} | {above}/3 | "
              + ", ".join(f"{n:+d} ({p:.2f})" for n, p in pr) + f" | {cr} |")
json.dump(out, open("results/two_level/test_report.json", "w"), indent=1)
