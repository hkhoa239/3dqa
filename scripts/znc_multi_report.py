"""ZnC across backbones and budgets (seed 0, test splits): LLaVA-OV-7B (results/emq/znc/znc_{final,mid,hi}_{ds}.jsonl)
and Qwen3-VL-4B (results/znc_qwen/{test,test_hi,full}_{ds}.jsonl), against CORA's published Table 2 numbers and, where
available, our pool + CORA's cut on the same questions (LLaVA: cora16 at seed 0; Qwen: cut20, same process).
Strict EM (the metric of every LLaVA result) is primary; "num" is EM with numbers 0-20 written as words on both sides
(SQA3D references use words, Qwen answers digits; docs/znc_qwen.md). -> results/znc/multi_report.json"""
import json
import math
import os

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
W = {str(i): w for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                                    "fourteen fifteen sixteen seventeen eighteen nineteen twenty".split())}
CORA = {"llava": {"scanqa": {"all": 28.32, 394: 25.58, 787: 27.81, 1225: 28.06}, "sqa": {"all": 51.61, 350: 47.57, 700: 50.75, 1487: 51.69}},
        "qwen": {"scanqa": {"all": 26.93, 162: 26.18, 324: 26.59, 504: 26.57}, "sqa": {"all": 43.90, 144: 43.34, 288: 43.08, 612: 43.08}}}
PCT = {394: "4.5%", 787: "9%", 1225: "14%", 350: "4%", 700: "8%", 1487: "17%", 162: "4.5%", 324: "9%", 504: "14%", 144: "4%", 288: "8%", 612: "17%"}


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def load(paths):
    R = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if r.get("_summary") or "res" not in r:
                    continue
                e = R.setdefault(r["question_id"], {"gts": r.get("gts"), "res": {}})
                e["res"].update(r["res"])
                e["gts"] = e["gts"] or r.get("gts")
    return R


def num_ok(ans, gts):
    n = lambda s: " ".join(W.get(t, t) for t in s.lower().strip().split())
    return any(n(ans) == n(g) for g in gts)


def em(R, qs, k, num=False):
    return 100 * sum((num_ok(R[q]["res"][k]["answer"], R[q]["gts"]) if num else R[q]["res"][k]["ok"]) for q in qs) / len(qs)


def paired(R, qs, a, b):
    w = sum(R[q]["res"][a]["ok"] and not R[q]["res"][b]["ok"] for q in qs)
    l = sum(R[q]["res"][b]["ok"] and not R[q]["res"][a]["ok"] for q in qs)
    return w - l, mc(w, l)


out, rows = {}, []
for ds in ("scanqa", "sqa"):
    # LLaVA
    R = load([f"results/emq/znc/znc_final_{ds}.jsonl", f"results/emq/znc/znc_mid_{ds}.jsonl", f"results/emq/znc/znc_hi_{ds}.jsonl",
              f"results/emq/cut3d/c3_{ds}.jsonl"])
    for K in ((394, 787, 1225) if ds == "scanqa" else (350, 700, 1487)):
        k = f"znc:r0.65g2l16@{K}"
        qs = [q for q in R if k in R[q]["res"]]
        e = em(R, qs, k)
        row = dict(backbone="llava", ds=ds, K=K, pct=PCT[K], n=len(qs), znc=e, cora=CORA["llava"][ds][K], vs_cora=e - CORA["llava"][ds][K],
                   all_tokens=CORA["llava"][ds]["all"])
        c = f"cora16@{K}"
        qc = [q for q in qs if c in R[q]["res"]]
        if len(qc) == len(qs):
            row.update(cut=em(R, qs, c), **dict(zip(("net_vs_cut", "p_vs_cut"), paired(R, qs, k, c))))
        rows.append(row)
    # Qwen
    R = load([f"results/znc_qwen/test_{ds}.jsonl", f"results/znc_qwen/test_hi_{ds}.jsonl", f"results/znc_qwen/full_{ds}.jsonl"])
    qa = [q for q in R if "full" in R[q]["res"]]
    full_s, full_n = em(R, qa, "full"), em(R, qa, "full", num=True)
    for K in ((162, 324, 504) if ds == "scanqa" else (144, 288, 612)):
        k, c = f"znc@{K}", f"cut20@{K}"
        qs = [q for q in R if k in R[q]["res"]]
        e, en = em(R, qs, k), em(R, qs, k, num=True)
        net, p = paired(R, qs, k, c)
        rows.append(dict(backbone="qwen", ds=ds, K=K, pct=PCT[K], n=len(qs), znc=e, znc_num=en, cut=em(R, qs, c), cut_num=em(R, qs, c, num=True),
                         net_vs_cut=net, p_vs_cut=p, all_tokens=full_s, all_tokens_num=full_n, gap_to_all=e - full_s, gap_to_all_num=en - full_n,
                         cora=CORA["qwen"][ds][K], cora_all=CORA["qwen"][ds]["all"], cora_gap_to_all=CORA["qwen"][ds][K] - CORA["qwen"][ds]["all"],
                         vs_cora=e - CORA["qwen"][ds][K], vs_cora_num=en - CORA["qwen"][ds][K],
                         macs_ratio_max=max(R[q]["res"][k]["macs_ratio"] for q in qs)))
os.makedirs("results/znc", exist_ok=True)
json.dump(rows, open("results/znc/multi_report.json", "w"), indent=1)
for r in rows:
    s = f"{r['backbone']:5s} {r['ds']:6s} {r['pct']:>4s} K={r['K']:<4d} n={r['n']} ZnC {r['znc']:.2f} | CORA {r['cora']:.2f} ({r['vs_cora']:+.2f})"
    if "cut" in r:
        s += f" | cut {r['cut']:.2f}, net {r['net_vs_cut']:+d} (p {r['p_vs_cut']:.3f})"
    if r["backbone"] == "qwen":
        s += (f" | num: ZnC {r['znc_num']:.2f} cut {r['cut_num']:.2f} | all-tokens {r['all_tokens']:.2f} (num {r['all_tokens_num']:.2f}); "
              f"gap ZnC {r['gap_to_all']:+.2f} (num {r['gap_to_all_num']:+.2f}) vs CORA gap {r['cora_gap_to_all']:+.2f}; compute max {r['macs_ratio_max']:.4f}")
    print(s)
