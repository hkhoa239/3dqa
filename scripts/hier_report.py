"""
Hierarchical e-means (seed version, hier=0.4) against the main method (DIEM, avox=0.4), both 3 seeds, full test splits,
three lowest budgets. Per budget: 3-seed mean +- std of both (EM; ScanQA CIDEr / ROUGE-L), published CoVeR, and the
paired comparison of hier seed s vs DIEM seed s (net, exact McNemar p).  -> results/hier_report.json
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

D = "results/emq/diem/"
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
H = A + ":hier=0.4"
PUB = {787: (27.1, 81.4, 41.5), 1225: (27.9, 82.4, 42.2), 2012: (28.5, 85.5, 43.2), 700: (48.6,), 1487: (51.2,), 2274: (51.7,)}


def load(*fs):
    rows = {}
    for f in fs:
        if os.path.exists(D + f + ".jsonl"):
            for line in open(D + f + ".jsonl"):
                r = json.loads(line)
                if not r.get("_summary"):
                    rows.setdefault(r["question_id"], r)["res"].update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def key(base, s, K):
    return f"{base}@{K}" if s == 0 else f"{base}:seed={s}@{K}"


out = {}
print("| budget | n | hier EM (mean+-std) | DIEM EM | CoVeR (pub.) | hier CIDEr / ROUGE | DIEM CIDEr / ROUGE | hier vs DIEM, net per seed (p) |")
print("|---|---|---|---|---|---|---|---|")
for ds, Ks in (("scanqa", (787, 1225, 2012)), ("sqa", (700, 1487, 2274))):
    hr = load(f"hier_{ds}")
    for K in Ks:
        dr = load(f"xd_{ds}_{K}", f"xd_seeds_{ds}_{K}")
        qs = [q for q in hr if all(key(H, s, K) in hr[q]["res"] for s in (0, 1, 2)) and q in dr
              and all(key(A, s, K) in dr[q]["res"] for s in (0, 1, 2))]
        if not qs:
            continue
        res = {}
        for nm, rows, base in (("hier", hr, H), ("diem", dr, A)):
            per = []
            for s in (0, 1, 2):
                ok = [rows[q]["res"][key(base, s, K)]["ok"] for q in qs]
                e = dict(em=100 * sum(ok) / len(qs))
                if ds == "scanqa":
                    ans = [rows[q]["res"][key(base, s, K)]["answer"] for q in qs]
                    refs = [rows[q]["gts"] for q in qs]
                    e.update(cider=100 * cider_d(ans, refs), rouge=100 * rouge_l(ans, refs))
                per.append(e)
            res[nm] = {m: (st.mean(e[m] for e in per), st.stdev(e[m] for e in per)) for m in per[0]}
            res[nm]["per_seed_em"] = [e["em"] for e in per]
        pr = []
        for s in (0, 1, 2):
            b = sum(hr[q]["res"][key(H, s, K)]["ok"] and not dr[q]["res"][key(A, s, K)]["ok"] for q in qs)
            c = sum(dr[q]["res"][key(A, s, K)]["ok"] and not hr[q]["res"][key(H, s, K)]["ok"] for q in qs)
            pr.append((b - c, mc(b, c)))
        res["paired"] = pr
        res["n"] = len(qs)
        out[f"{ds}@{K}"] = res
        f = lambda nm, m: f"{res[nm][m][0]:.2f}+-{res[nm][m][1]:.2f}"
        cr = (f"{f('hier', 'cider')} / {f('hier', 'rouge')}", f"{f('diem', 'cider')} / {f('diem', 'rouge')}") if ds == "scanqa" else ("-", "-")
        print(f"| {ds} {K} | {len(qs)} | {f('hier', 'em')} | {f('diem', 'em')} | {PUB[K][0]} | {cr[0]} | {cr[1]} | "
              + ", ".join(f"{n:+d} ({p:.2f})" for n, p in pr) + " |")
json.dump(out, open("results/hier_report.json", "w"), indent=1)
