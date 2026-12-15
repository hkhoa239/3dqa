"""
mmc test results (results/emq/mmc/mmc_{scanqa,sqa}.jsonl, seed 0): mmc and mmc_u vs our single-stage method and our
pool + CORA's cut (results/emq/cut3d/c3_*.jsonl) on the same questions, seed 0 paired and 3-seed means, CORA / CoVeR
published. Format / content split of the paired nets. ScanQA CIDEr / ROUGE-L.  -> results/mmc/test_report.json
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


def norm(x):
    return re.sub(r"[^\w\s]", "", x.lower()).strip()


def fmt_fail(ans, gts):
    return norm(ans) in {norm(g) for g in gts} or len(ans.split()) >= 6


def key(base, s, K):
    return f"{base}@{K}" if s == 0 else f"{base}:seed={s}@{K}"


out = {}
print("| data | budget | n | CoVeR (pub.) | CORA (pub.) | single s0 (3-seed) | pool+CORA cut s0 (3-seed) | mmc_u s0 | **mmc s0** | "
      "mmc - CORA pub. | mmc vs single s0: net (p) [format/content] | mmc vs pool+CORA s0: net (p) [format/content] |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for ds, Ks in (("scanqa", (394, 787)), ("sqa", (350, 700))):
    mm = load([f"results/emq/mmc/mmc_{ds}.jsonl"])
    c3 = load([f"results/emq/cut3d/c3_{ds}.jsonl"])
    for K in Ks:
        sr = load([f"results/emq/diem/xd_{ds}_{K}.jsonl", f"results/emq/diem/xd_seeds_{ds}_{K}.jsonl",
                   f"results/emq/two_level/tl_{ds}.jsonl", f"results/emq/cut3d/c3_{ds}.jsonl"])
        qs = [q for q in mm if f"mmc@{K}" in mm[q]["res"] and q in sr and key(A, 0, K) in sr[q]["res"]
              and q in c3 and f"cora16@{K}" in c3[q]["res"]]
        if not qs:
            continue
        em = lambda rows, k: 100 * sum(rows[q]["res"][k]["ok"] for q in qs) / len(qs)
        e_m, e_u = em(mm, f"mmc@{K}"), em(mm, f"mmc_u@{K}")
        e_s, e_c = em(sr, key(A, 0, K)), em(c3, f"cora16@{K}")
        q3 = [q for q in qs if all(key(A, s, K) in sr[q]["res"] for s in (0, 1, 2))]
        s3 = st.mean(100 * sum(sr[q]["res"][key(A, s, K)]["ok"] for q in q3) / len(q3) for s in (0, 1, 2)) if q3 else float("nan")
        c3m = st.mean(100 * sum(c3[q]["res"][key("cora16", s, K)]["ok"] for q in qs) / len(qs) for s in (0, 1, 2))
        res = dict(n=len(qs), full=len(qs) == N[ds], mmc=e_m, mmc_u=e_u, single_s0=e_s, single_3=s3, cora_cut_s0=e_c, cora_cut_3=c3m,
                   cora=CORA[K], cover=COVER[K])
        for ref, rows, k in (("single", sr, key(A, 0, K)), ("cora_cut", c3, f"cora16@{K}")):
            b = c = fw = fl = 0
            for q in qs:
                x, y = mm[q]["res"][f"mmc@{K}"], rows[q]["res"][k]
                if x["ok"] and not y["ok"]:
                    b += 1
                    fw += fmt_fail(y["answer"], mm[q]["gts"])
                elif y["ok"] and not x["ok"]:
                    c += 1
                    fl += fmt_fail(x["answer"], mm[q]["gts"])
            res[f"vs_{ref}"] = dict(net=b - c, p=mc(b, c), format=fw - fl, content=(b - c) - (fw - fl))
        if ds == "scanqa":
            refs = [mm[q]["gts"] for q in qs]
            for nm, rows, k in (("mmc", mm, f"mmc@{K}"), ("single", sr, key(A, 0, K)), ("cora_cut", c3, f"cora16@{K}")):
                ans = [rows[q]["res"][k]["answer"] for q in qs]
                res[f"cider_{nm}"], res[f"rouge_{nm}"] = 100 * cider_d(ans, refs), 100 * rouge_l(ans, refs)
        res["K2"] = st.median(mm[q]["res"][f"mmc@{K}"]["K2"] for q in qs)
        out[f"{ds}@{K}"] = res
        v1, v2 = res["vs_single"], res["vs_cora_cut"]
        tag = "" if res["full"] else " (partial)"
        print(f"| {ds} | {PCT[K]}%{tag} | {len(qs)} | {COVER[K]} | {CORA[K]} | {e_s:.2f} ({s3:.2f}) | {e_c:.2f} ({c3m:.2f}) | {e_u:.2f} | "
              f"**{e_m:.2f}** | {e_m - CORA[K]:+.2f} | {v1['net']:+d} ({v1['p']:.2f}) [{v1['format']:+d}/{v1['content']:+d}] | "
              f"{v2['net']:+d} ({v2['p']:.2f}) [{v2['format']:+d}/{v2['content']:+d}] |")
for k, r in out.items():
    if k.startswith("scanqa"):
        print(f"{k} CIDEr / ROUGE-L: mmc {r['cider_mmc']:.1f} / {r['rouge_mmc']:.1f} | single {r['cider_single']:.1f} / "
              f"{r['rouge_single']:.1f} | pool+CORA cut {r['cider_cora_cut']:.1f} / {r['rouge_cora_cut']:.1f} | K2 {r['K2']:.0f}")
    else:
        print(f"{k} K2 {r['K2']:.0f}")
os.makedirs("results/mmc", exist_ok=True)
json.dump(out, open("results/mmc/test_report.json", "w"), indent=1)
