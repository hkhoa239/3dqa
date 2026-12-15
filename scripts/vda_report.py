"""
VDA test results (results/emq/vda/vda_{scanqa,sqa}.jsonl, seed 0): vdaq (in-LLM) and vda0 (question-free) vs our
single-stage method and our pool + CORA's cut (results/emq/cut3d/c3_*.jsonl) on the same questions (seed-0 paired, and
3-seed means), CORA / CoVeR published. Format / content split of the paired nets. ScanQA CIDEr / ROUGE-L. Compute:
max and median of exact MACs / CORA-config MACs.  -> results/vda/test_report.json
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


def paired(rows_x, kx, rows_y, ky, qs, gts):
    b = c = fw = fl = 0
    for q in qs:
        x, y = rows_x[q]["res"][kx], rows_y[q]["res"][ky]
        if x["ok"] and not y["ok"]:
            b += 1
            fw += fmt_fail(y["answer"], gts[q])
        elif y["ok"] and not x["ok"]:
            c += 1
            fl += fmt_fail(x["answer"], gts[q])
    return dict(net=b - c, p=mc(b, c), format=fw - fl, content=(b - c) - (fw - fl))


out = {}
print("| data | budget | n | CoVeR (pub.) | CORA (pub.) | single s0 (3-seed) | pool+CORA cut s0 (3-seed) | vda0 s0 | **vdaq s0** | "
      "vdaq - CORA pub. | vdaq vs pool+CORA cut: net (p) [fmt/content] | vdaq vs single | vda0 vs single |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for ds, Ks in (("scanqa", (394, 787)), ("sqa", (350, 700))):
    vv = load([f"results/emq/vda/vda_{ds}.jsonl"])
    c3 = load([f"results/emq/cut3d/c3_{ds}.jsonl"])
    for K in Ks:
        sr = load([f"results/emq/diem/xd_{ds}_{K}.jsonl", f"results/emq/diem/xd_seeds_{ds}_{K}.jsonl",
                   f"results/emq/two_level/tl_{ds}.jsonl", f"results/emq/cut3d/c3_{ds}.jsonl"])
        qs = [q for q in vv if f"vdaq@{K}" in vv[q]["res"] and f"vda0@{K}" in vv[q]["res"] and q in sr
              and key(A, 0, K) in sr[q]["res"] and q in c3 and f"cora16@{K}" in c3[q]["res"]]
        if not qs:
            continue
        gts = {q: vv[q]["gts"] for q in qs}
        em = lambda rows, k: 100 * sum(rows[q]["res"][k]["ok"] for q in qs) / len(qs)
        e_q, e_0 = em(vv, f"vdaq@{K}"), em(vv, f"vda0@{K}")
        e_s, e_c = em(sr, key(A, 0, K)), em(c3, f"cora16@{K}")
        q3 = [q for q in qs if all(key(A, s, K) in sr[q]["res"] for s in (0, 1, 2))]
        s3 = st.mean(100 * sum(sr[q]["res"][key(A, s, K)]["ok"] for q in q3) / len(q3) for s in (0, 1, 2)) if q3 else float("nan")
        c3m = st.mean(100 * sum(c3[q]["res"][key("cora16", s, K)]["ok"] for q in qs) / len(qs) for s in (0, 1, 2))
        res = dict(n=len(qs), full=len(qs) == N[ds], vdaq=e_q, vda0=e_0, single_s0=e_s, single_3=s3, cora_cut_s0=e_c,
                   cora_cut_3=c3m, cora=CORA[K], cover=COVER[K],
                   vdaq_vs_cut=paired(vv, f"vdaq@{K}", c3, f"cora16@{K}", qs, gts),
                   vdaq_vs_single=paired(vv, f"vdaq@{K}", sr, key(A, 0, K), qs, gts),
                   vda0_vs_single=paired(vv, f"vda0@{K}", sr, key(A, 0, K), qs, gts),
                   vda0_vs_cut=paired(vv, f"vda0@{K}", c3, f"cora16@{K}", qs, gts))
        for v in ("vdaq", "vda0"):
            mr = [vv[q]["res"][f"{v}@{K}"]["macs_ratio"] for q in qs]
            r0 = vv[qs[0]]["res"][f"{v}@{K}"]
            res[f"{v}_cfg"] = dict(W=r0["W"], R=r0["R"], e=r0["e"], d=r0["d"], macs_ratio_max=max(mr), macs_ratio_median=st.median(mr),
                                   t_gen_median_ms=st.median(vv[q]["res"][f"{v}@{K}"]["t_gen"] for q in qs))
        if ds == "scanqa":
            refs = [gts[q] for q in qs]
            for nm, rows, k in (("vdaq", vv, f"vdaq@{K}"), ("vda0", vv, f"vda0@{K}"), ("single", sr, key(A, 0, K)),
                                ("cora_cut", c3, f"cora16@{K}")):
                ans = [rows[q]["res"][k]["answer"] for q in qs]
                res[f"cider_{nm}"], res[f"rouge_{nm}"] = 100 * cider_d(ans, refs), 100 * rouge_l(ans, refs)
        out[f"{ds}@{K}"] = res
        f = lambda d: f"{d['net']:+d} ({d['p']:.2f}) [{d['format']:+d}/{d['content']:+d}]"
        tag = "" if res["full"] else " (partial)"
        print(f"| {ds} | {PCT[K]}%{tag} | {len(qs)} | {COVER[K]} | {CORA[K]} | {e_s:.2f} ({s3:.2f}) | {e_c:.2f} ({c3m:.2f}) | "
              f"{e_0:.2f} | **{e_q:.2f}** | {e_q - CORA[K]:+.2f} | {f(res['vdaq_vs_cut'])} | {f(res['vdaq_vs_single'])} | "
              f"{f(res['vda0_vs_single'])} |")
for k, r in out.items():
    line = f"{k}: vdaq W={r['vdaq_cfg']['W']} R={r['vdaq_cfg']['R']} e={r['vdaq_cfg']['e']} d={r['vdaq_cfg']['d']} " \
           f"MACs/CORA max {r['vdaq_cfg']['macs_ratio_max']:.3f} median {r['vdaq_cfg']['macs_ratio_median']:.3f}; " \
           f"vda0 W={r['vda0_cfg']['W']} R={r['vda0_cfg']['R']} MACs/CORA max {r['vda0_cfg']['macs_ratio_max']:.3f}"
    if k.startswith("scanqa"):
        line += (f" | CIDEr/ROUGE-L vdaq {r['cider_vdaq']:.1f}/{r['rouge_vdaq']:.1f}, vda0 {r['cider_vda0']:.1f}/{r['rouge_vda0']:.1f}, "
                 f"single {r['cider_single']:.1f}/{r['rouge_single']:.1f}, pool+CORA cut {r['cider_cora_cut']:.1f}/{r['rouge_cora_cut']:.1f}")
    print(line)
os.makedirs("results/vda", exist_ok=True)
json.dump(out, open("results/vda/test_report.json", "w"), indent=1)
