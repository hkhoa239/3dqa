"""
[EMQ] every accuracy number in docs/emq-report/paper.tex, recomputed from result files.

  python scripts/paper_tables.py            # prints tables, writes results/paper_tables.json

EMQ on the full splits (ScanQA val 4,675; SQA3D test 3,519) at 9/14/23/40/54%: subset runs (s4/s6/s8, s7/s8)
+ full_emq_*.jsonl + full_emq23_*.jsonl. EMQ on the subsets (every 4th ScanQA / every 3rd SQA3D question) at all
7 budgets. OpenEQA LLM-Match from results/openeqa/lmatch_summary.json. Every other method's numbers are the
published results of the CoVeR paper (Table 2), in PUB_ROWS below; no other method's runs are read.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from emq_report import cider_d, rouge_l  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
PCT = {175: 2, 437: 5, 787: 9, 1225: 14, 2012: 23, 3499: 40, 4724: 54}
W = "wem:pool=full:fill=1"
ALL_B = [175, 437, 787, 1225, 2012, 3499, 4724]
FULL_B = [787, 1225, 2012, 3499, 4724]          # full-split budgets (9/14/23/40/54 %)
FILES = {   # EMQ result files only; every other method's numbers are the published ones (PUB_ROWS)
    "scanqa": dict(json="data/ScanQA/ScanQA_v1.0_val.json",
                   subset=["results/emq/s6_lowbud_scanqa.jsonl", "results/emq/s4_full_k1225_scanqa.jsonl",
                           "results/emq/s8_scanqa_hibud_scanqa.jsonl"],
                   full=["results/emq/full_emq_scanqa.jsonl", "results/emq/full_emq23_scanqa.jsonl"]),
    "sqa": dict(json="data/SQA/SQA_test.json",
                subset=["results/emq/s7_sqa_lowbud_sqa.jsonl", "results/emq/s8_sqa_hibud_sqa.jsonl"],
                full=["results/emq/full_emq_sqa.jsonl", "results/emq/full_emq23_sqa.jsonl"]),
}


def load(paths):
    by = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        for line in open(p):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            q = by.setdefault(r["question_id"], {"res": {}, "gts": r.get("gts")})
            q["res"].update(r["res"])
            q["gts"] = q["gts"] or r.get("gts")
    return by


def metrics(recs, qs, key, text=True):
    ok = [int(recs[q]["res"][key]["ok"]) for q in qs]
    out = {"n": len(qs), "em": 100 * sum(ok) / max(len(ok), 1)}
    if text and qs:
        cands = [recs[q]["res"][key]["answer"] for q in qs]
        refs = [recs[q]["gts"] for q in qs]
        out["cider"] = 100 * cider_d(cands, refs)
        out["rouge"] = 100 * rouge_l(cands, refs)
    return out


def main():
    res = {}
    for ds, cfg in FILES.items():
        anns = json.load(open(cfg["json"]))
        text = ds == "scanqa"
        recs = load(cfg["subset"] + cfg["full"])
        full = {}
        for K in FULL_B:      # EMQ over every question of the split that has a result at K
            qs = [a["question_id"] for a in anns if f"{W}@{K}" in recs.get(a["question_id"], {"res": {}})["res"]]
            full[K] = metrics(recs, qs, f"{W}@{K}", text)
        srecs = load(cfg["subset"])
        sub = {K: metrics(srecs, [q for q in srecs if f"{W}@{K}" in srecs[q]["res"]], f"{W}@{K}", text) for K in ALL_B}
        res[ds] = dict(full=full, subset=sub, n_split=len(anns))
        print(f"\n######## {ds}: full split ({len(anns)} questions)")
        for K, r in full.items():
            extra = f" CIDEr {r['cider']:.1f} ROUGE {r['rouge']:.1f}" if text and "cider" in r else ""
            print(f"  {PCT[K]:2d}% (K={K}): n={r['n']} EM {r['em']:.2f}{extra}")
        print(f"######## {ds}: subset")
        for K, r in sub.items():
            print(f"  {PCT[K]:2d}% (K={K}): n={r['n']} EM {r['em']:.2f}")
    json.dump(res, open("results/paper_tables.json", "w"), indent=1)
    emit_latex(res, "docs/emq-report/generated")


# ----------------------------------------------------------------------------
# LaTeX output (\input by docs/emq-report/paper.tex)
# ----------------------------------------------------------------------------
PCT = {175: 2, 437: 5, 787: 9, 1225: 14, 2012: 23, 3499: 40, 4724: 54}

# Published results, Bui et al. 2026 (CoVeR, arXiv 2609.08345), "Performance Comparison" table:
# LLaVA-OV-7B, 12 views. Columns: ScanQA EM@1, CIDEr, ROUGE-L, OpenEQA L-Match, SQA3D EM@1.
# ScanQA/SQA3D budgets 54/40/23/14/9 %; OpenEQA budgets 56/43/26/17/8 % in the same rows.
PUB_FULL = (28.2, 83.6, 42.6, 59.1, 51.7)
PUB_ROWS = [  # (ScanQA/SQA3D %, OpenEQA %, method, values, (Avg., Rel.) as published; None = not reported)
    (54, 56, "DTC", (27.8, None, None, None, None), None),
    (54, 56, "VisPruner", (27.7, 80.5, 41.3, 59.1, 50.9), (53.3, 98.5)),
    (54, 56, "SeGPruner", (28.5, 83.8, 42.6, 58.9, 51.7), (54.1, 100.0)),
    (54, 56, "CoVeR", (28.7, 85.0, 43.2, 58.9, 51.7), (54.3, 100.4)),
    (40, 43, "DTC", (27.7, None, None, None, None), None),
    (40, 43, "VisPruner", (28.0, 80.3, 41.4, 58.4, 51.0), (53.1, 98.3)),
    (40, 43, "SeGPruner", (28.2, 81.9, 42.0, 58.0, 51.5), (53.4, 98.9)),
    (40, 43, "CoVeR", (28.9, 85.5, 43.4, 58.6, 51.7), (54.3, 100.5)),
    (23, 26, "DTC", (27.7, None, None, None, None), None),
    (23, 26, "VisPruner", (26.9, 77.1, 40.1, 57.1, 49.5), (51.5, 95.4)),
    (23, 26, "SeGPruner", (27.7, 78.9, 40.7, 57.5, 50.6), (52.4, 97.1)),
    (23, 26, "CoVeR", (28.5, 85.5, 43.2, 57.7, 51.7), (53.9, 99.7)),
    (14, 17, "DTC", (26.7, None, None, None, None), None),
    (14, 17, "VisPruner", (24.8, 71.7, 37.5, 55.9, 49.0), (49.9, 92.2)),
    (14, 17, "SeGPruner", (26.4, 75.2, 38.9, 56.0, 49.7), (50.8, 94.2)),
    (14, 17, "CoVeR", (27.9, 82.4, 42.2, 56.8, 51.2), (52.9, 98.0)),
    (9, 8, "DTC", (26.1, None, None, None, 48.0), None),
    (9, 8, "VisPruner", (23.4, 66.9, 35.6, 51.5, 45.7), (46.4, 85.9)),
    (9, 8, "SeGPruner", (24.5, 71.2, 37.0, 52.5, 48.4), (48.4, 89.6)),
    (9, 8, "CoVeR", (27.1, 81.4, 41.5, 53.0, 48.6), (50.5, 93.5)),
]
CITE = {"DTC": r"DTC \citep{huang2025dtc}", "VisPruner": r"VisPruner \citep{zhang2025vispruner}",
        "SeGPruner": r"SeGPruner \citep{li2026segpruner}", "CoVeR": r"CoVeR \citep{bui2026cover}"}
TOK = {54: 4724, 40: 3499, 23: 2012, 14: 1225, 9: 787}
OPENEQA_FILE = "results/emq/openeqa_lmatch.json"   # {"8": score, "17": ..., "43": ..., "56": ...}: all 1,636 questions
OPENEQA_SUMMARY = "results/openeqa/lmatch_summary.json"   # openeqa_export.py --collect: {name: [n, score]}
N_OPENEQA_SCANNET = 1079
PART = r"$^{\diamond}$"   # marks cells that use the ScanNet-only OpenEQA score


def avg_rel(v):
    """CoVeR-paper conventions (they reproduce its Avg./Rel. columns): ScanQA counts once, as the mean of its
    three metrics; Rel. averages each benchmark's ratio to the all-token model."""
    if any(x is None for x in v):
        return None, None
    s = (v[0] + v[1] + v[2]) / 3
    avg = (s + v[3] + v[4]) / 3
    rs = (v[0] / PUB_FULL[0] + v[1] / PUB_FULL[1] + v[2] / PUB_FULL[2]) / 3
    rel = 100 * (rs + v[3] / PUB_FULL[3] + v[4] / PUB_FULL[4]) / 3
    return avg, rel


def emit_published(res, outdir):
    sq, sa = res["scanqa"], res["sqa"]
    oeqa = json.load(open(OPENEQA_FILE)) if os.path.exists(OPENEQA_FILE) else {}
    # ScanNet-only OpenEQA scores (all 1,079 ScanNet questions scored), used with a marker until HM3D is run
    oeqa_part = {}
    if os.path.exists(OPENEQA_SUMMARY):
        for name, (n, s) in json.load(open(OPENEQA_SUMMARY)).items():
            if name.startswith("emq_") and n == N_OPENEQA_SCANNET:
                oeqa_part[name.split("_")[1]] = s
    for name, pub, emq_full in (("check", PUB_ROWS[3][3], None),):  # CoVeR 54%
        a, r = avg_rel(pub)  # self-check against the published row: 54.3 / 100.4
        assert abs(a - 54.3) < 0.06 and abs(r - 100.4) < 0.06, (a, r)
    L = [r"\begin{tabular}{@{}l ccc c c cc@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{ScanQA}} & \textbf{OpenEQA} & \textbf{SQA3D} & & \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}",
         r"\textbf{Method} & EM@1 & CIDEr & ROUGE-L & L-Match & EM@1 & \textbf{Avg.} & \textbf{Rel.} \\",
         r"\midrule",
         r"\multicolumn{8}{@{}l}{\emph{All 8{,}748 tokens}} \\",
         "LLaVA-OV-7B & " + " & ".join(f"{x:.1f}" for x in PUB_FULL) + " & 54.1 & 100.0 \\\\"]
    for pct in (54, 40, 23, 14, 9):
        rows = [(m, v, ar) for p, _, m, v, ar in PUB_ROWS if p == pct]
        o_pct = next(o for p, o, _, _, _ in PUB_ROWS if p == pct)
        K = TOK[pct]
        # EMQ (ours): full splits, our pipeline
        emq = [None] * 5
        e = sq["full"].get(K)
        if e and e["n"] == sq["n_split"]:
            emq[0], emq[1], emq[2] = e["em"], e["cider"], e["rouge"]
        e = sa["full"].get(K)
        if e and e["n"] == sa["n_split"]:
            emq[4] = e["em"]
        part = False
        if str(o_pct) in oeqa:
            emq[3] = float(oeqa[str(o_pct)])
        elif str(o_pct) in oeqa_part:
            emq[3], part = float(oeqa_part[str(o_pct)]), True
        ea, er = avg_rel(emq)
        allrows = [(CITE[m], v, ar) for m, v, ar in rows] + \
            [(r"\textbf{\ours{} (ours)}", tuple(emq), (ea, er) if ea is not None else None)]
        marked = {3, 5, 6} if part else set()   # OpenEQA, Avg., Rel. of the EMQ row
        # bold the best value per column within the block (compared at the printed precision)
        best = []
        for c in range(7):
            vals = [round((v[c] if c < 5 else ar[c - 5]), 1) for _, v, ar in allrows
                    if (v[c] if c < 5 else (ar[c - 5] if ar else None)) is not None]
            best.append(max(vals) if vals else None)
        L += [r"\midrule",
              f"\\multicolumn{{8}}{{@{{}}l}}{{\\emph{{Retain {pct}\\% tokens (OpenEQA: {o_pct}\\%)}}}} \\\\"]
        for label, v, ar in allrows:
            is_ours = "ours" in label
            cells = []
            for c in range(7):
                x = v[c] if c < 5 else (ar[c - 5] if ar else None)
                if x is None:
                    cells.append(r"\TODO" if is_ours else "--")
                else:
                    t = f"{x:.1f}"
                    t = r"\textbf{" + t + "}" if round(x, 1) == best[c] else t
                    cells.append(t + (PART if is_ours and c in marked else ""))
            L.append((r"\rowcolor{oursrow}" if is_ours else "") + label + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{outdir}/tab_published.tex", "w").write("\n".join(L) + "\n")


def sig(p):
    return r"$^{\ddagger}$" if p < 1e-3 else (r"$^{\dagger}$" if p < 0.05 else "")


def bold_max(vals, fmt="{:.2f}"):
    m = max(vals)
    return [(r"\textbf{" + fmt.format(v) + "}") if abs(v - m) < 1e-9 else fmt.format(v) for v in vals]


def budget(K):
    return f"{PCT[K]}\\% ({K:,})".replace(",", "{,}")


def emit_latex(res, outdir):
    """Report tables. Baselines come only from the published table (PUB_ROWS); no other method's numbers
    from our own runs are written."""
    os.makedirs(outdir, exist_ok=True)
    for stale in ("tab_full.tex", "tab_qtypes.tex"):       # older outputs that used our own baseline runs
        if os.path.exists(f"{outdir}/{stale}"):
            os.remove(f"{outdir}/{stale}")
    sq, sa = res["scanqa"], res["sqa"]
    emit_published(res, outdir)
    n_sq, n_sa = sq["n_split"], sa["n_split"]
    open(f"{outdir}/n_full.tex", "w").write(
        f"\\newcommand{{\\nFullScanQA}}{{{n_sq:,}}}\n\\newcommand{{\\nFullSQA}}{{{n_sa:,}}}\n".replace(",", "{,}"))

    # ---- EMQ at all seven budgets on the subsets (very small budgets have no published baseline) ----
    L = [r"\begin{tabular}{@{}l ccc c@{}}", r"\toprule",
         r" & \multicolumn{3}{c}{\textbf{ScanQA} ($n{=}1{,}169$)} & \textbf{SQA3D} ($n{=}1{,}173$) \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}",
         r"\textbf{Budget} & EM@1 & CIDEr & ROUGE-L & EM@1 \\", r"\midrule"]
    for K in ALL_B:
        a, b = sq["subset"][K], sa["subset"][K]
        L.append(f"{budget(K)} & {a['em']:.2f} & {a['cider']:.1f} & {a['rouge']:.1f} & {b['em']:.2f} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(f"{outdir}/tab_subset.tex", "w").write("\n".join(L) + "\n")

    # ---- EM against budget on the full splits: EMQ (ours) and the published baselines ----
    styles = [("CoVeR", "cCoVeR", "square*"), ("SeGPruner", "cSeG", "triangle*"),
              ("VisPruner", "cVis", "diamond*"), ("DTC", "cDTC", "pentagon*")]

    def panel(col, title, ymin, ymax, emq_pts):
        s = [r"\begin{tikzpicture}",
             r"\begin{axis}[emqcurve, title={" + title + "}, ymin=" + str(ymin) + ", ymax=" + str(ymax) + "]",
             r"\addplot[cEMQ, mark=*] coordinates {" + " ".join(f"({p},{v:.2f})" for p, v in emq_pts) + "};",
             r"\addlegendentry{EMQ (ours)}"]
        for name, color, mark in styles:
            pts = [(p, v[col]) for p, _, m, v, _ in PUB_ROWS if m == name and v[col] is not None]
            if not pts:
                continue
            pts.sort()
            s += [f"\\addplot[{color}, mark={mark}, mark size=2.1pt] coordinates {{" +
                  " ".join(f"({p},{x:.1f})" for p, x in pts) + "};", f"\\addlegendentry{{{name}}}"]
        s += [r"\addplot[cRef, dashed, thin, mark=none] coordinates {(8," + f"{PUB_FULL[col]:.1f}" + r") (60," +
              f"{PUB_FULL[col]:.1f}" + ")};", r"\addlegendentry{All 8{,}748 tokens}",
              r"\end{axis}", r"\end{tikzpicture}"]
        return "\n".join(s)

    emq_scanqa = [(PCT[K], sq["full"][K]["em"]) for K in FULL_B if sq["full"][K]["n"] == sq["n_split"]]
    emq_sqa = [(PCT[K], sa["full"][K]["em"]) for K in FULL_B if sa["full"][K]["n"] == sa["n_split"]]
    open(f"{outdir}/fig_curves_scanqa.tex", "w").write(
        panel(0, r"ScanQA val, EM@1 ($n{=}4{,}675$)", 22.5, 29.5, emq_scanqa) + "\n")
    open(f"{outdir}/fig_curves_sqa.tex", "w").write(
        panel(4, r"SQA3D test, EM@1 ($n{=}3{,}519$)", 45, 52.5, emq_sqa) + "\n")


if __name__ == "__main__":
    main()
