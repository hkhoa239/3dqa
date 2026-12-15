"""
cut3d test results (results/emq/cut3d/c3_{scanqa,sqa}.jsonl): ours (cut3d, 3 seeds), our pool + CORA's cut (cora16,
3 seeds), ablation cut3d_topk (seed 0), the report's single-stage method (same seeds), CORA / CoVeR published.
Paired (same seed, same level-1 pool): cut3d vs cora16, cut3d vs single; split of the net into format (punctuation /
chatty answers) and content. View balance: kept share / pool share per view (seed 0), cora16 vs cut3d.
-> results/cut3d/test_report.json
"""
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
CORA = {394: 25.58, 787: 27.81, 350: 47.57, 700: 50.75}
COVER = {394: 22.91, 787: 27.10, 350: 45.27, 700: 48.60}
PCT = {394: "4.5", 787: "9", 350: "4", 700: "8"}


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


def norm(x):
    return re.sub(r"[^\w\s]", "", x.lower()).strip()


def fmt_fail(ans, gts):
    return norm(ans) in {norm(g) for g in gts} or len(ans.split()) >= 6


out = {}
for ds, Ks in (("scanqa", (394, 787)), ("sqa", (350, 700))):
    c3 = load([f"results/emq/cut3d/c3_{ds}.jsonl"])
    for K in Ks:
        sr = load([f"results/emq/diem/xd_{ds}_{K}.jsonl", f"results/emq/diem/xd_seeds_{ds}_{K}.jsonl",
                   f"results/emq/two_level/tl_{ds}.jsonl", f"results/emq/cut3d/c3_{ds}.jsonl"])
        qs = [q for q in c3 if all(key(m, s, K) in c3[q]["res"] for m in ("cut3d", "cora16") for s in (0, 1, 2))]
        qs_s = [q for q in qs if q in sr and all(key(A, s, K) in sr[q]["res"] for s in (0, 1, 2))]
        res = {"n": len(qs), "n_single": len(qs_s)}
        for nm, rows, base, Q in (("cut3d", c3, "cut3d", qs), ("cora16", c3, "cora16", qs), ("single", sr, A, qs_s)):
            if not Q:
                continue
            per = []
            for s in (0, 1, 2):
                e = dict(em=100 * sum(rows[q]["res"][key(base, s, K)]["ok"] for q in Q) / len(Q))
                if ds == "scanqa":
                    ans = [rows[q]["res"][key(base, s, K)]["answer"] for q in Q]
                    e.update(cider=100 * cider_d(ans, [c3[q]["gts"] for q in Q]), rouge=100 * rouge_l(ans, [c3[q]["gts"] for q in Q]))
                per.append(e)
            res[nm] = {m: (st.mean(e[m] for e in per), st.stdev(e[m] for e in per)) for m in per[0]}
            res[nm]["per_seed"] = [round(e["em"], 2) for e in per]
        res["cut3d_topk_s0"] = 100 * sum(c3[q]["res"][f"cut3d_topk@{K}"]["ok"] for q in qs) / len(qs)
        for ref, rows, base, Q in (("cora16", c3, "cora16", qs), ("single", sr, A, qs_s)):
            pr, fmt, cont = [], 0, 0
            for s in (0, 1, 2):
                b = c = fw = fl = 0
                for q in Q:
                    x, y = c3[q]["res"][key("cut3d", s, K)], rows[q]["res"][key(base, s, K)]
                    if x["ok"] and not y["ok"]:
                        b += 1
                        fw += fmt_fail(y["answer"], c3[q]["gts"])
                    elif y["ok"] and not x["ok"]:
                        c += 1
                        fl += fmt_fail(x["answer"], c3[q]["gts"])
                pr.append((b - c, mc(b, c)))
                fmt += fw - fl
                cont += (b - c) - (fw - fl)
            res[f"vs_{ref}"] = dict(net_per_seed=pr, pooled_format=fmt, pooled_content=cont)
        # view balance, seed 0
        vb = {}
        for nm in ("cora16", "cut3d"):
            sh = [c3[q]["res"][f"{nm}@{K}"] for q in qs if "view_share" in c3[q]["res"][f"{nm}@{K}"]]
            V = len(sh[0]["view_share"])
            vb[nm] = [st.mean(e["view_share"][v] for e in sh) / max(st.mean(e["pool_share"][v] for e in sh), 1e-9) for v in range(V)]
        res["view_ratio"] = vb
        betas = [c3[q]["res"][f"cut3d@{K}"]["beta"] for q in qs if "beta" in c3[q]["res"][f"cut3d@{K}"]]
        res["beta_mean"] = [st.mean(b[v] for b in betas) for v in range(len(betas[0]))]
        res["n_pairs_median"] = st.median(c3[q]["res"][f"cut3d@{K}"]["n_pairs"] for q in qs)
        res["cut_ms_median"] = {nm: st.median(c3[q]["res"][f"{nm}@{K}"]["ms_cut"] for q in qs) for nm in ("cora16", "cut3d")}
        out[f"{ds}@{K}"] = res

print("| data | budget | CoVeR (pub.) | CORA (pub.) | single-stage | our pool + CORA cut | ours (cut3d) | cut3d top-k (s0) | "
      "ours - CORA pub. | ours vs CORA cut: net/seed (p) | ours vs single: net/seed (p) |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for k, r in out.items():
    ds, K = k.split("@")
    K = int(K)
    f = lambda nm: f"{r[nm]['em'][0]:.2f}+-{r[nm]['em'][1]:.2f}" if nm in r else "-"
    pr = lambda ref: ", ".join(f"{n:+d} ({p:.2f})" for n, p in r[f"vs_{ref}"]["net_per_seed"])
    print(f"| {ds} | {PCT[K]}% | {COVER[K]} | {CORA[K]} | {f('single')} | {f('cora16')} | {f('cut3d')} | {r['cut3d_topk_s0']:.2f} | "
          f"{r['cut3d']['em'][0] - CORA[K]:+.2f} | {pr('cora16')} | {pr('single')} |")
print("\nformat / content split of the pooled net (3 seeds):")
for k, r in out.items():
    print(f"  {k}: vs CORA cut format {r['vs_cora16']['pooled_format']:+d} content {r['vs_cora16']['pooled_content']:+d} | "
          f"vs single format {r['vs_single']['pooled_format']:+d} content {r['vs_single']['pooled_content']:+d}")
print("\nScanQA CIDEr / ROUGE-L (mean of seeds):")
for k, r in out.items():
    if k.startswith("scanqa"):
        print(f"  {k}: " + " | ".join(f"{nm} {r[nm]['cider'][0]:.1f} / {r[nm]['rouge'][0]:.1f}" for nm in ("single", "cora16", "cut3d") if nm in r))
print("\nview balance (kept share / pool share, seed 0), views 1..12:")
for k, r in out.items():
    for nm in ("cora16", "cut3d"):
        print(f"  {k} {nm:7s}: " + " ".join(f"{x:.2f}" for x in r["view_ratio"][nm]))
    print(f"  {k} mean beta (log bias per view): " + " ".join(f"{x:+.2f}" for x in r["beta_mean"]) +
          f" | duplicate pairs (median) {r['n_pairs_median']:.0f} | cut ms (median) {r['cut_ms_median']}")
json.dump(out, open("results/cut3d/test_report.json", "w") if os.makedirs("results/cut3d", exist_ok=True) is None else None, indent=1)
