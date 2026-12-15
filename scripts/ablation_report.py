"""
[EMQ] Summarize the 23% ablation on the full ScanQA val split (logs/run_ablation23.sh).

  python scripts/ablation_report.py        # prints the table, writes docs/emq-report/generated/tab_ablation23.tex

Every variant is compared, question by question, with EMQ's main 23% result on the same questions (the full-split
EMQ files used by the report): EM@1, CIDEr, ROUGE-L, the paired EM difference, questions gained / lost, and the
two-sided exact McNemar p-value. Only EMQ variants are involved; no other method's runs are read.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emq_report import cider_d, rouge_l  # noqa: E402
from paper_tables import FILES, W, load  # noqa: E402  (sets cwd to the repo root)

K = 2012
ABL = "results/emq/abl23"
ORDER = [  # (file, label, group)
    ("kmeans", r"k-means (Lloyd, $k$-means++ seeding) instead of e-means", "Optimizer"),
    ("revive_count", r"count-proportional revival (original e-means rule)", "Optimizer"),
    ("noweight", r"no weights ($w\equiv1$: no coverage prior, no relevance)", "Weights"),
    ("no_relevance", r"no relevance ($\gamma=0$)", "Weights"),
    ("no_prior", r"no coverage prior", "Weights"),
    ("no_smooth", r"no 3D smoothing of relevance ($\eta=0$)", "Weights"),
    ("no_floor", r"no floor ($\rho=0$)", "Weights"),
    ("geo_only", r"geometry only ($z$ = 3D position)", "Clustering space"),
    ("vis_only", r"appearance only ($z$ = PCA features)", "Clustering space"),
    ("no_3d", r"no 3D at all (appearance space, no prior, no smoothing)", "Clustering space"),
    ("mean_emit", r"cluster-mean features instead of medoids", "Emission"),
    ("probe_l2", r"relevance from layer 2 (no scene prefill; 2-layer pass)", "Relevance without the scene prefill"),
    ("probe_l0", r"relevance from layer 0 (no scene prefill; no transformer layer)", "Relevance without the scene prefill"),
    ("emq_rerun", r"\ours{} re-run, unchanged (run-to-run noise)", "Reference"),
    ("random", r"random non-padding tokens", "Reference"),
]


def mcnemar(w, l):
    n = w + l
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(w, l) + 1)) / 2 ** n)


def text_metrics(answers, refs):
    return 100 * cider_d(answers, refs), 100 * rouge_l(answers, refs)


def main():
    cfg = FILES["scanqa"]
    anns = json.load(open(cfg["json"]))
    base = load(cfg["subset"] + cfg["full"])
    key = f"{W}@{K}"
    base = {q: r for q, r in base.items() if key in r["res"]}
    allq = [a["question_id"] for a in anns if a["question_id"] in base]
    b_ans = [base[q]["res"][key]["answer"] for q in allq]
    b_c, b_r = text_metrics(b_ans, [base[q]["gts"] for q in allq])
    b_em = 100 * sum(base[q]["res"][key]["ok"] for q in allq) / len(allq)
    print(f"EMQ main result at 23%: n={len(allq)} EM {b_em:.2f} CIDEr {b_c:.1f} ROUGE-L {b_r:.1f}\n")
    rows = []
    print(f"{'variant':14s} {'n':>5s} {'EM':>6s} {'dEM':>6s} {'CIDEr':>6s} {'ROUGE':>6s} {'gain/lost':>10s} {'p':>8s} {'sel ms':>7s}")
    for name, label, group in ORDER:
        path = f"{ABL}/{name}.jsonl"
        if not os.path.exists(path):
            continue
        recs = [json.loads(l) for l in open(path)]
        recs = [r for r in recs if r["question_id"] in base and r["res"]]
        if not recs:
            continue
        vkey = next(iter(recs[0]["res"]))
        qs = [r["question_id"] for r in recs]
        v_ok = [r["res"][vkey]["ok"] for r in recs]
        b_ok = [base[q]["res"][key]["ok"] for q in qs]
        em = 100 * sum(v_ok) / len(qs)
        em_b = 100 * sum(b_ok) / len(qs)
        c, rl = text_metrics([r["res"][vkey]["answer"] for r in recs], [base[q]["gts"] for q in qs])
        w = sum(x and not y for x, y in zip(v_ok, b_ok))
        l = sum(y and not x for x, y in zip(v_ok, b_ok))
        sel = sum(r["res"][vkey]["t_sel"] for r in recs[1:]) / max(len(recs) - 1, 1)
        rows.append(dict(name=name, label=label, group=group, n=len(qs), em=em, d=em - em_b, cider=c, rouge=rl,
                         win=w, loss=l, p=mcnemar(w, l), sel=sel))
        print(f"{name:14s} {len(qs):5d} {em:6.2f} {em - em_b:+6.2f} {c:6.1f} {rl:6.1f} {w:5d}/{l:<4d} {mcnemar(w, l):8.2g} {sel:7.1f}")
    json.dump(dict(base=dict(n=len(allq), em=b_em, cider=b_c, rouge=b_r), rows=rows),
              open("results/ablation23.json", "w"), indent=1)
    # LaTeX: only variants that cover the whole split
    L = [r"\begin{tabular}{@{}l ccc c c@{}}", r"\toprule",
         r"\textbf{Variant (one change to \ours{})} & \textbf{EM@1} & \textbf{CIDEr} & \textbf{ROUGE-L} & "
         r"\textbf{$\Delta$EM} & \textbf{$p$} \\", r"\midrule",
         r"\rowcolor{oursrow}\ours{} & " + f"{b_em:.2f} & {b_c:.1f} & {b_r:.1f} & -- & -- \\\\"]
    group = None
    for r in rows:
        if r["n"] != len(allq):
            continue
        if r["group"] != group:
            group = r["group"]
            L += [r"\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{{group}}}}} \\\\"]
        p = "$<10^{-3}$" if r["p"] < 1e-3 else f"{r['p']:.2f}"
        L.append(f"\\quad {r['label']} & {r['em']:.2f} & {r['cider']:.1f} & {r['rouge']:.1f} & ${r['d']:+.2f}$ & {p} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    out = "docs/emq-report/generated/tab_ablation23.tex"
    open(out, "w").write("\n".join(L) + "\n")
    print(f"\nwrote {out} ({sum(r['n'] == len(allq) for r in rows)} complete variants)")


if __name__ == "__main__":
    main()
