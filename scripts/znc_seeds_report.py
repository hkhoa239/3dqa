"""
ZnC at the target budgets (ScanQA 4.5 %, SQA3D 4 %), 3 seeds: per-seed EM and mean +- sd vs CORA published, and paired
(same seed) against our pool + CORA's cut (cora16[:seed=s]) with the format / content split; the single-stage method
for reference. Clear-win criterion (memory target-low-budget-win): 3-seed mean >= CORA + 1.0 on both.
-> results/znc/seeds_report.json
"""
import json
import math
import os
import re
import statistics as st

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
CORA = {394: 25.58, 350: 47.57}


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


def norm(x):
    return re.sub(r"[^\w\s]", "", x.lower()).strip()


def fmt_fail(ans, gts):
    return norm(ans) in {norm(g) for g in gts} or len(ans.split()) >= 6


def key(base, s, K):
    return f"{base}@{K}" if s == 0 else f"{base}:seed={s}@{K}"


out = {}
for ds, K in (("scanqa", 394), ("sqa", 350)):
    R = load([f"results/emq/znc/znc_{ds}.jsonl", f"results/emq/znc/znc_{ds}_s12.jsonl", f"results/emq/cut3d/c3_{ds}.jsonl",
              f"results/emq/diem/xd_{ds}_{K}.jsonl", f"results/emq/diem/xd_seeds_{ds}_{K}.jsonl",
              f"results/emq/two_level/tl_{ds}.jsonl"])
    seeds = [s for s in (0, 1, 2) if any(key("znc", s, K) in R[q]["res"] for q in R)]
    qs = [q for q in R if all(key(m, s, K) in R[q]["res"] for m in ("znc", "cora16", A) for s in seeds)]
    res_partial = len(qs) < {394: 4675, 350: 3519}[K]
    n = len(qs)
    em = lambda m, s: 100 * sum(R[q]["res"][key(m, s, K)]["ok"] for q in qs) / n
    res = dict(n=n, seeds=seeds, cora=CORA[K], partial=res_partial)
    for m, nm in (("znc", "znc"), ("cora16", "cut"), (A, "single")):
        per = [em(m, s) for s in seeds]
        res[nm] = dict(per_seed=[round(x, 2) for x in per], mean=st.mean(per), sd=st.stdev(per) if len(per) > 1 else 0.0)
    pairs = []
    for s in seeds:
        b = c = fw = fl = 0
        for q in qs:
            x, y = R[q]["res"][key("znc", s, K)], R[q]["res"][key("cora16", s, K)]
            if x["ok"] and not y["ok"]:
                b += 1
                fw += fmt_fail(y["answer"], R[q]["gts"])
            elif y["ok"] and not x["ok"]:
                c += 1
                fl += fmt_fail(x["answer"], R[q]["gts"])
        pairs.append(dict(seed=s, net=b - c, p=mc(b, c), format=fw - fl, content=(b - c) - (fw - fl)))
    res["znc_vs_cut_same_seed"] = pairs
    res["margin_vs_cora"] = res["znc"]["mean"] - CORA[K]
    res["clear_win"] = res["margin_vs_cora"] >= 1.0 and all(x > CORA[K] for x in res["znc"]["per_seed"])
    out[f"{ds}@{K}"] = res
    print(f"{ds}@{K}{' (PARTIAL)' if res_partial else ''} n={n} seeds={seeds} | CORA {CORA[K]} | ZnC {res['znc']['per_seed']} mean {res['znc']['mean']:.2f}+-{res['znc']['sd']:.2f} "
          f"(margin {res['margin_vs_cora']:+.2f}, clear win {res['clear_win']}) | cut {res['cut']['per_seed']} mean {res['cut']['mean']:.2f} | "
          f"single mean {res['single']['mean']:.2f}")
    for p in pairs:
        print(f"    seed {p['seed']}: ZnC vs cut net {p['net']:+d} (p {p['p']:.2f}) [format {p['format']:+d} / content {p['content']:+d}]")
os.makedirs("results/znc", exist_ok=True)
json.dump(out, open("results/znc/seeds_report.json", "w"), indent=1)
