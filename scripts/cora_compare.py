"""
Our seed version (3 seeds, full test splits) against CORA's published LLaVA-OneVision-7B results (arXiv 2611.39210,
Table 2; ScanQA val / SQA3D test, EM@1, 12 views, 8,748 tokens). On LLaVA-OV, CORA's budget is compute-matched to K
tokens through every LLM layer, the same LLM compute as a single-stage selector that keeps K tokens.
Also our CoVeR run where it exists (paired net per seed, exact McNemar p).  -> results/cora_compare.json
"""
import json
import math
import os
import statistics as st

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = "results/emq/diem/"
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
CORA = {"scanqa": {394: 25.58, 787: 27.81, 1225: 28.06, 2012: 28.60},
        "sqa": {350: 47.57, 700: 50.75, 1487: 51.69, 2274: 51.77}}
COVER_PUB = {"scanqa": {394: 22.91, 787: 27.10, 1225: 27.90, 2012: 28.50},       # as listed in CORA's Table 2
             "sqa": {350: 45.27, 700: 48.60, 1487: 51.20, 2274: 51.70}}
PCT = {394: "4.5", 787: "9", 1225: "14", 2012: "23", 350: "4", 700: "8", 1487: "17", 2274: "26"}
N = {"scanqa": 4675, "sqa": 3519}


def load(*fs):
    rows = {}
    for f in fs:
        if os.path.exists(D + f + ".jsonl"):
            for line in open(D + f + ".jsonl"):
                r = json.loads(line)
                if not r.get("_summary"):
                    rows.setdefault(r["question_id"], {}).update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def key(s, K):
    return f"{A}@{K}" if s == 0 else f"{A}:seed={s}@{K}"


out = {}
print("| data | budget | CoVeR (pub.) | CORA (pub.) | ours, seeds 0/1/2 | ours mean +- std | ours - CORA | seeds above CORA | "
      "our CoVeR run | ours vs CoVeR run, net per seed (p) |")
print("|---|---|---|---|---|---|---|---|---|---|")
for ds in ("scanqa", "sqa"):
    for K in CORA[ds]:
        rows = load(f"xd_{ds}_{K}", f"xd_seeds_{ds}_{K}")
        qs = [q for q in rows if all(key(s, K) in rows[q] for s in (0, 1, 2))]
        full = len(qs) == N[ds]
        if not qs:
            print(f"| {ds} | {PCT[K]}% | {COVER_PUB[ds][K]} | {CORA[ds][K]} | pending | | | | | |")
            continue
        per = [100 * sum(rows[q][key(s, K)]["ok"] for q in qs) / len(qs) for s in (0, 1, 2)]
        m, sd = st.mean(per), st.stdev(per)
        crow = load({394: "", 350: ""}.get(K, None) or f"{ds}_{K}") if K not in (394, 350) else rows
        cq = [q for q in qs if q in crow and f"cover@{K}" in crow[q]]
        cov, paired = None, None
        if cq:
            cov = 100 * sum(crow[q][f"cover@{K}"]["ok"] for q in cq) / len(cq)
            paired = []
            for s in (0, 1, 2):
                b = sum(rows[q][key(s, K)]["ok"] and not crow[q][f"cover@{K}"]["ok"] for q in cq)
                c = sum(crow[q][f"cover@{K}"]["ok"] and not rows[q][key(s, K)]["ok"] for q in cq)
                paired.append((b - c, mc(b, c)))
        above = sum(p > CORA[ds][K] for p in per)
        out[f"{ds}@{K}"] = dict(n=len(qs), full_split=full, per_seed=per, mean=m, std=sd, cora=CORA[ds][K],
                                cover_pub=COVER_PUB[ds][K], cover_run=cov, cover_run_n=len(cq), paired_vs_cover_run=paired)
        tag = "" if full else f" (partial, n={len(qs)})"
        print(f"| {ds} | {PCT[K]}%{tag} | {COVER_PUB[ds][K]} | {CORA[ds][K]} | " + "/".join(f"{p:.2f}" for p in per)
              + f" | {m:.2f}+-{sd:.2f} | {m - CORA[ds][K]:+.2f} | {above}/3 | "
              + (f"{cov:.2f}" if cov is not None else "-") + " | "
              + (", ".join(f"{n:+d} ({p:.2f})" for n, p in paired) if paired else "-") + " |")
json.dump(out, open("results/cora_compare.json", "w"), indent=1)
