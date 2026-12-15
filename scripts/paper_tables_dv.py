"""
Tables for the DIEM report (docs/report/paper.tex). DIEM = wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4,
seeds 0 / 1 / 2, reported as mean +- sample standard deviation. Every number is recomputed from per-question result
files; other methods' numbers are the published results of CoVeR (arXiv 2609.08345, Table 2), in PUB below. Cells whose
results do not exist yet (or do not cover all three seeds on the full split) are written as \\pend (defined in
paper.tex), so the report compiles at any stage and fills in on re-run.

  generated/dv_main.tex      main comparison, 5 budgets per dataset (published baselines + DIEM, 3-seed mean +- std)
  generated/dv_seeds.tex     per seed, our CoVeR run, paired tests
  generated/dv_ablation.tex  component ablation (seed 0) + 3-seed means
  generated/dv_dev.tex       dev splits (ScanQA dev, SQA3D val subsample): DIEM with / without the focus set, CoVeR
  generated/dv_time.tex      latency, CoVeR vs DIEM (low-latency path), idle GPU
  generated/dv_numbers.tex   macros with DIEM's mean EM per budget (abstract / text)
  generated/dv_hm3d.tex      macros: OpenEQA HM3D episode construction statistics
-> also results/paper_tables_dv.json
"""
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

D = "results/emq/diem/"
G = "docs/report/generated/"
os.makedirs(G, exist_ok=True)
PEND = r"\pend"
B = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
A_ = B + ":avox=0.4"                       # DIEM (the reported method)
FOC = B + ":avox=0.4:foc=0.25:fsrc=llava:ftxt=full"
R128 = "wem:pool=full:fill=1:rel=none:diem=128:rv=ns"
SQ = [787, 1225, 2012, 3499, 4724]       # ScanQA 9 / 14 / 23 / 40 / 54 %
SA = [700, 1487, 2274, 3762, 4899]       # SQA3D and OpenEQA 8 / 17 / 26 / 43 / 56 %
PCT = {787: 9, 1225: 14, 2012: 23, 3499: 40, 4724: 54, 700: 8, 1487: 17, 2274: 26, 3762: 43, 4899: 56}
PUB = {
    "DTC": {787: (26.1, None, None), 1225: (26.7, None, None), 2012: (27.7, None, None), 3499: (27.7, None, None), 4724: (27.8, None, None),
            700: (48.0, None), 1487: (None, None), 2274: (None, None), 3762: (None, None), 4899: (None, None)},
    "VisPruner": {787: (23.4, 66.9, 35.6), 1225: (24.8, 71.7, 37.5), 2012: (26.9, 77.1, 40.1), 3499: (28.0, 80.3, 41.4), 4724: (27.7, 80.5, 41.3),
                  700: (45.7, 51.5), 1487: (49.0, 55.9), 2274: (49.5, 57.1), 3762: (51.0, 58.4), 4899: (50.9, 59.1)},
    "SeGPruner": {787: (24.5, 71.2, 37.0), 1225: (26.4, 75.2, 38.9), 2012: (27.7, 78.9, 40.7), 3499: (28.2, 81.9, 42.0), 4724: (28.5, 83.8, 42.6),
                  700: (48.4, 52.5), 1487: (49.7, 56.0), 2274: (50.6, 57.5), 3762: (51.5, 58.0), 4899: (51.7, 58.9)},
    "CoVeR": {787: (27.1, 81.4, 41.5), 1225: (27.9, 82.4, 42.2), 2012: (28.5, 85.5, 43.2), 3499: (28.9, 85.5, 43.4), 4724: (28.7, 85.0, 43.2),
              700: (48.6, 53.0), 1487: (51.2, 56.8), 2274: (51.7, 57.7), 3762: (51.7, 58.6), 4899: (51.7, 58.9)},
}
CITE = {"DTC": "huang2025dtc", "VisPruner": "zhang2025vispruner", "SeGPruner": "li2026segpruner", "CoVeR": "bui2026cover"}
FULL_PUB = (28.2, 83.6, 42.6, 51.7, 59.1)
COVER_RUN = {787: "scanqa_787", 1225: "scanqa_1225", 2012: "scanqa_2012", 3499: "scanqa_3499",
             700: "ns_sqa_700", 1487: "ns_sqa_1487", 2274: "ns_sqa_2274"}
NQ = {True: 4675, False: 3519}


def load(*names):
    rows = {}
    for name in names:
        p = name if name.endswith(".jsonl") else D + name + ".jsonl"
        if not os.path.exists(p):
            continue
        for line in open(p):
            r = json.loads(line)
            if not r.get("_summary"):
                rows.setdefault(r["question_id"], r)["res"].update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def scores(rows, key, scanqa, n_min):
    qs = [q for q, r in rows.items() if key in r["res"]]
    if len(qs) < n_min:
        return None
    ok = [rows[q]["res"][key]["ok"] for q in qs]
    e = dict(n=len(qs), em=100 * sum(ok) / len(qs), ok={q: rows[q]["res"][key]["ok"] for q in qs})
    if scanqa:
        ans = [rows[q]["res"][key]["answer"] for q in qs]
        refs = [rows[q]["gts"] for q in qs]
        e.update(cider=100 * cider_d(ans, refs), rouge=100 * rouge_l(ans, refs))
    return e


def paired(e1, e0):
    qs = set(e1["ok"]) & set(e0["ok"])
    b = sum(e1["ok"][q] and not e0["ok"][q] for q in qs)
    c = sum(e0["ok"][q] and not e1["ok"][q] for q in qs)
    return b - c, mc(b, c), len(qs)


def f2(x):
    return PEND if x is None else f"{x:.2f}"


def seed_key(base, s, K):
    return f"{base}@{K}" if s == 0 else f"{base}:seed={s}@{K}"


def ds_of(K):
    return "scanqa" if K in SQ else "sqa"


J = {}
# ---------------------------------------------------------------- DIEM, 3 seeds, every budget
seeds, agg = {}, {}
for K in SQ + SA:
    sq = K in SQ
    rows = load(f"xd_{ds_of(K)}_{K}", f"xd_seeds_{ds_of(K)}_{K}")
    es = [scores(rows, seed_key(A_, s, K), sq, NQ[sq]) for s in (0, 1, 2)]
    seeds[K] = es
    if all(es):
        agg[K] = {m: (st.mean(e[m] for e in es), st.stdev(e[m] for e in es)) for m in (["em", "cider", "rouge"] if sq else ["em"])}
cov = {K: (scores(load(COVER_RUN[K]), f"cover@{K}", K in SQ, 1) if K in COVER_RUN else None) for K in SQ + SA}
lm = json.load(open("results/openeqa/lmatch_summary.json")) if os.path.exists("results/openeqa/lmatch_summary.json") else {}
ours_lm = {K: (lm[f"diem_{PCT[K]}"][1] if f"diem_{PCT[K]}" in lm and lm[f"diem_{PCT[K]}"][0] == 1636 else None) for K in SA}
with open(G + "dv_numbers.tex", "w") as f:       # \emQ{9} style macros are not possible in LaTeX names -> letters
    for K, nm in zip(SQ, "abcde"):
        f.write(f"\\newcommand{{\\emQ{nm}}}{{{f2(agg[K]['em'][0]) if K in agg else PEND}}}\n")
    for K, nm in zip(SA, "abcde"):
        f.write(f"\\newcommand{{\\emS{nm}}}{{{f2(agg[K]['em'][0]) if K in agg else PEND}}}\n")

# ---------------------------------------------------------------- main table
L = [r"\begin{tabular}{@{}l ccc c c@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{\textbf{ScanQA} (val, 4{,}675)} & \textbf{SQA3D} (test, 3{,}519) & \textbf{OpenEQA} (1{,}636) \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-5}\cmidrule(lr){6-6}",
     r"\textbf{Method} & EM@1 & CIDEr & ROUGE-L & EM@1 & LLM-Match \\", r"\midrule",
     r"\multicolumn{6}{@{}l}{\emph{All 8{,}748 tokens (published)}} \\",
     "LLaVA-OV-7B & " + " & ".join(f"{x}" for x in FULL_PUB) + r" \\"]
for kq, ka in zip(SQ, SA):
    L += [r"\midrule", f"\\multicolumn{{6}}{{@{{}}l}}{{\\emph{{Retain {PCT[kq]}\\% (ScanQA, {kq:,} tokens) / "
          f"{PCT[ka]}\\% (SQA3D and OpenEQA, {ka:,} tokens)}}}} \\\\".replace(",", "{,}")]
    vals = {m: [PUB[m][kq][0], PUB[m][kq][1], PUB[m][kq][2], PUB[m][ka][0], PUB[m][ka][1]] for m in PUB}
    oq, oa = agg.get(kq), agg.get(ka)
    ours_v = [oq["em"] if oq else None, oq["cider"] if oq else None, oq["rouge"] if oq else None, oa["em"] if oa else None,
              (ours_lm[ka], None) if ours_lm[ka] is not None else None]
    best = [max([round(v[i], 1) for v in vals.values() if v[i] is not None] + ([round(ours_v[i][0], 1)] if ours_v[i] else []), default=None)
            for i in range(5)]

    def cell(v, i):
        if v is None:
            return "--"
        s = f"{v:.1f}"
        return f"\\textbf{{{s}}}" if round(v, 1) == best[i] else s

    def ocell(mv, i):
        """ours: 3-seed mean with two decimals and the seed std as a subscript; bold = best at the published
        one-decimal precision, ties included"""
        if mv is None:
            return PEND
        m, sd = mv
        s = f"{m:.2f}" + (f"$_{{\\pm{sd:.2f}}}$" if sd is not None else "")
        return f"\\textbf{{{s}}}" if round(m, 1) == best[i] else s
    for m in PUB:
        L.append(f"{m} \\citep{{{CITE[m]}}} & " + " & ".join(cell(v, i) for i, v in enumerate(vals[m])) + r" \\")
    L.append(r"\rowcolor{oursrow}\textbf{\ours{} (ours)} & " + " & ".join(ocell(v, i) for i, v in enumerate(ours_v)) + r" \\")
L += [r"\bottomrule", r"\end{tabular}"]
open(G + "dv_main.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- per seed, our CoVeR run, paired tests
L = [r"\begin{tabular}{@{}ll cc ccc c c@{}}", r"\toprule",
     r" & & \multicolumn{2}{c}{\textbf{CoVeR}} & \multicolumn{3}{c}{\textbf{\ours{}, EM per seed}} & \textbf{\ours{}} & "
     r"\textbf{vs CoVeR run} \\", r"\cmidrule(lr){3-4}\cmidrule(lr){5-7}\cmidrule(lr){8-8}\cmidrule(lr){9-9}",
     r"\textbf{Data} & \textbf{Budget} & published & our run & seed 0 & seed 1 & seed 2 & mean $\pm$ std & net per seed ($p$ range) \\",
     r"\midrule"]
for K in SQ + SA:
    sq = K in SQ
    es, c = seeds[K], cov[K]
    crun = "--" if not c else f"{c['em']:.2f}" + ("" if c["n"] == NQ[sq] else r"$^{\dagger}$")
    per = [f2(e["em"]) if e else PEND for e in es]
    mean = f"{agg[K]['em'][0]:.2f}$\\pm${agg[K]['em'][1]:.2f}" if K in agg else PEND
    net = "--"
    if c and all(es):
        pr = [paired(e, c) for e in es]
        net = "/".join(f"{x[0]:+d}" for x in pr) + f" ({min(x[1] for x in pr):.2f}--{max(x[1] for x in pr):.2f})" + \
              ("" if pr[0][2] == NQ[sq] else r"$^{\dagger}$")
    L.append(f"{'ScanQA' if sq else 'SQA3D'} & {PCT[K]}\\% & {PUB['CoVeR'][K][0]:.1f} & {crun} & " + " & ".join(per) + f" & {mean} & {net} \\\\")
    if K == SQ[-1]:
        L.append(r"\midrule")
    J.setdefault("seeds", {})[str(K)] = dict(per_seed=[e["em"] if e else None for e in es], cover_run=c["em"] if c else None,
                                             cover_run_n=c["n"] if c else None)
L += [r"\bottomrule", r"\multicolumn{9}{@{}l}{\footnotesize $^{\dagger}$ScanQA 40\%: our CoVeR run covers 2{,}748 of the 4{,}675 questions; the paired tests use those.} \\",
      r"\end{tabular}"]
open(G + "dv_seeds.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- ablation, target budgets
TQ, TA = SQ[:3], SA[:3]
abl = [("DIEM, rank 128, fixed 0.1\\,m prior", "ns", R128, ("ns", "ns_seeds"), "rank 128, fixed 0.1\\,m prior"),
       ("DIEM, exact metric (rank 1024), fixed prior", "ex", B, None, None),
       ("\\quad + voxel-skeleton anchors ($0.4K$)", "xa", B + ":anc=0.4", None, None),
       ("\\quad + budget-matched prior ($c=0.4$) = \\ours{}", "xd", A_, ("xd", "xd_seeds"), "exact metric, budget-matched prior ($c=0.4$) = \\ours{}"),
       ("\\qquad + SigLIP focus ($\\beta=0.25$)", "fo", FOC, ("fo",), "\\ours{} + SigLIP focus ($\\beta=0.25$)")]
L = [r"\begin{tabular}{@{}l ccc ccc@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{\textbf{ScanQA} EM} & \multicolumn{3}{c}{\textbf{SQA3D} EM} \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"\textbf{Variant} & 9\% & 14\% & 23\% & 8\% & 17\% & 26\% \\", r"\midrule",
     r"\multicolumn{7}{@{}l}{\emph{Seed 0}} \\"]
mean_rows = []
for label, pre, key, sds, mlabel in abl:
    cells, mcells = [], []
    for K in TQ + TA:
        e = scores(load(f"{pre}_{ds_of(K)}_{K}"), f"{key}@{K}", False, NQ[K in SQ])
        cells.append(f2(e["em"] if e else None))
        if sds:
            rr = load(*[f"{s_}_{ds_of(K)}_{K}" for s_ in sds])
            ee = [scores(rr, seed_key(key, s_, K), False, NQ[K in SQ]) for s_ in (0, 1, 2)]
            ee = [x["em"] for x in ee if x]
            mcells.append(f"{st.mean(ee):.2f}" if len(ee) == 3 else PEND)
    L.append(f"{label} & " + " & ".join(cells) + r" \\")
    if sds:
        mean_rows.append(f"{mlabel} & " + " & ".join(mcells) + r" \\")
L += [r"\midrule", r"\multicolumn{7}{@{}l}{\emph{Mean of seeds 0, 1, 2}} \\"] + mean_rows
L += [r"\midrule", "CoVeR (our run) & " + " & ".join(f2(cov[K]["em"] if cov[K] else None) for K in TQ + TA) + r" \\",
      r"\bottomrule", r"\end{tabular}"]
open(G + "dv_ablation.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- dev splits
dec = json.load(open("results/det_grid_decision.json")) if os.path.exists("results/det_grid_decision.json") else None
DEVROWS = [("A seed0", r"\ours{} ($\beta=0$, $c=0.4$), seed 0"), ("B seed0", r"\ours{} + SigLIP focus ($\beta=0.25$), seed 0"),
           ("CoVeR", "CoVeR (our run)")]
CELLS = [("scanqadev", K) for K in TQ] + [("sqaval", K) for K in TA]
L = [r"\begin{tabular}{@{}l ccc ccc c@{}}", r"\toprule",
     r" & \multicolumn{3}{c}{\textbf{ScanQA dev} EM (CIDEr)} & \multicolumn{3}{c}{\textbf{SQA3D val} EM} & \\",
     r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
     r"\textbf{Configuration} & 9\% & 14\% & 23\% & 8\% & 17\% & 26\% & \textbf{Mean EM} \\", r"\midrule"]
for k, lab_ in DEVROWS:
    if not dec:
        L.append(f"{lab_} & " + " & ".join([PEND] * 7) + r" \\")
        continue
    cs = [f"{dec['table'][k][f'{d}@{K}']['em']:.2f}" + (f" ({dec['table'][k][f'{d}@{K}']['cider']:.1f})" if d == "scanqadev" else "")
          for d, K in CELLS]
    mean = st.mean(dec["table"][k][f"{d}@{K}"]["em"] for d, K in CELLS)
    L.append((r"\rowcolor{oursrow}" if k == "A seed0" else "") + f"{lab_} & " + " & ".join(cs) + f" & {mean:.2f}" + r" \\")
if dec:
    J["dev"] = {k: st.mean(dec["table"][k][f"{d}@{K}"]["em"] for d, K in CELLS) for k, _ in DEVROWS}
L += [r"\bottomrule", r"\end{tabular}"]
open(G + "dv_dev.tex", "w").write("\n".join(L) + "\n")

# ---------------------------------------------------------------- latency: CoVeR vs DIEM (low-latency path)
# idle-GPU benchmark when it exists (results/timing/bench_seed_*), otherwise the earlier benchmark of the same two
# selectors in one process with other jobs sharing the GPU (results/timing/bench_exact_*); the block title says which
METH = "DIEM-exact+dynvox-fast"


def bench(ds):
    fn = f"results/timing/bench_seed_{ds}_summary.json"
    if os.path.exists(fn):
        ts = json.load(open(fn))
        get = lambda m, K, k: ts["methods"][f"{m}@{K}"][k]["median"]
        return get, ts["n_questions"], ts["n_scenes"], "otherwise idle GPU"
    if ds == "sqa" and os.path.exists("results/timing/bench_exact_sqa_summary.json"):
        ts = json.load(open("results/timing/bench_exact_sqa_summary.json"))
        get = lambda m, K, k: ts["methods"][f"{m}@{K}"][k]["median"]
        return get, ts["n_questions"], ts["n_scenes"], "GPU shared with other jobs, same conditions for both methods"
    if ds == "scanqa" and os.path.exists("results/timing/bench_exact_scanqa.jsonl"):
        rr = [json.loads(l) for l in open("results/timing/bench_exact_scanqa.jsonl")]
        rr = [r for r in rr if not r.get("warmup")]

        def get(m, K, k):
            if k == "select_ms":
                v = [r["res"][f"{m}@{K}"]["t_sel_ms"] for r in rr]
            else:
                v = [r["t_vision_ms"] + r["res"][f"{m}@{K}"]["t_sel_ms"] + r["res"][f"{m}@{K}"]["t_gen_ms"] for r in rr]
            return st.median(v)
        return get, len(rr), len({r["scene_id"] for r in rr}), "GPU shared with other jobs, same conditions for both methods"
    return None


L = [r"\begin{tabular}{@{}l ccccc@{}}", r"\toprule"]
J["time"] = {}
for ds, Ks, lab_ in (("sqa", SA, "SQA3D test"), ("scanqa", SQ, "ScanQA val")):
    b = bench(ds)
    head = f"{lab_}, {b[1]} questions in {b[2]} scenes" if b else f"{lab_} (pending)"
    L += [r"\multicolumn{6}{@{}l}{\emph{" + head + r"}} \\", r"\textbf{Median ms} & " + " & ".join(f"{PCT[K]}\\%" for K in Ks) + r" \\",
          r"\midrule"]
    if not b:
        for name in ("CoVeR, selection", r"\ours{}, selection", "speed-up of selection", "CoVeR, total", r"\ours{}, total"):
            L.append(f"{name} & " + " & ".join([PEND] * 5) + r" \\")
        L.append(r"\midrule")
        continue
    get = b[0]
    for kind, kname in (("select_ms", "selection"), ("vision_select_generate_ms", "total")):
        v = {x: [get(x, K, kind) for K in Ks] for x in ("CoVeR", METH)}
        for m, name in (("CoVeR", "CoVeR"), (METH, r"\ours{}")):
            L.append(f"{name}, {kname} & " + " & ".join(
                (r"\textbf{%.0f}" if v[m][i] <= min(v["CoVeR"][i], v[METH][i]) else "%.0f") % v[m][i] for i in range(5)) + r" \\")
        if kind == "select_ms":
            L.append(r"speed-up of selection & " + " & ".join(f"{v['CoVeR'][i] / v[METH][i]:.1f}$\\times$" for i in range(5)) + r" \\")
        J["time"].setdefault(ds, {})[kind] = v
    J["time"][ds]["condition"] = b[3]
    L.append(r"\midrule")
L[-1] = r"\bottomrule"
L.append(r"\end{tabular}")
open(G + "dv_time.tex", "w").write("\n".join(L) + "\n")
conds = sorted({v["condition"] for v in J["time"].values()})
with open(G + "dv_timecond.tex", "w") as f:       # the GPU conditions, stated in the table caption
    f.write("\\newcommand{\\timecond}{%s}\n" % ("; ".join(conds) if conds else "pending"))

# ---------------------------------------------------------------- HM3D episode construction (macros)
metas = [json.load(open(f)) for f in sorted(glob.glob("data/openeqa/uniform12/*hm3d*/.done"))]
H = {}
if metas:
    sel = [x for m in metas for x in m["ncc_sel"]]
    H = dict(hmEpisodes=len(metas), hmFrames=sum(m["n_frames"] for m in metas), hmViews=len(sel),
             hmNccSelMin=f"{min(sel):.3f}", hmNccAllMin=f"{min(m['ncc_all_min'] for m in metas):.3f}",
             hmNccMedian=f"{st.median(sel):.4f}", hmFailed=sum(len(m["failed"]) for m in metas),
             hmHeightMin=f"{min(m['cam_height_median'] for m in metas):.4f}", hmHeightMax=f"{max(m['cam_height_median'] for m in metas):.4f}",
             hmHeightIqr=f"{1000 * max(m['cam_height_iqr'] for m in metas):.1f}",
             hmPitchRoll=f"{max(m['max_abs_pitch_roll'] for m in metas):.2f}")
    how = {}
    for m in metas:
        for k, v in m["how"].items():
            how[k] = how.get(k, 0) + v
    H.update(hmTrack=how.get("track", 0), hmAction=how.get("action", 0), hmGlobal=how.get("global", 0),
             hmBack=how.get("back", 0) + how.get("back-action", 0), hmFail=how.get("failed", 0))
if os.path.exists("results/hm3d_pose_selftest.json"):
    stt = json.load(open("results/hm3d_pose_selftest.json"))
    H.update(hmSelfFrames=sum(s["frames"] for s in stt), hmSelfPos=f"{1000 * max(s['max_pos_err_m'] for s in stt):.0f}",
             hmSelfRot=f"{max(s['max_rot_err_deg'] for s in stt):.2f}", hmSelfNcc=f"{min(s['min_ncc'] for s in stt):.3f}",
             hmSelfFive=f"{max(s['ncc_5cm_off'] for s in stt):.2f}")
with open(G + "dv_hm3d.tex", "w") as f:
    for k in ("hmEpisodes", "hmFrames", "hmViews", "hmNccSelMin", "hmNccAllMin", "hmNccMedian", "hmFailed", "hmHeightMin",
              "hmHeightMax", "hmHeightIqr", "hmPitchRoll", "hmTrack", "hmAction", "hmGlobal", "hmBack", "hmFail",
              "hmSelfFrames", "hmSelfPos", "hmSelfRot", "hmSelfNcc", "hmSelfFive"):
        f.write(f"\\newcommand{{\\{k}}}{{{H.get(k, PEND)}}}\n")
J["hm3d"] = H
J["diem"] = {str(K): ({m: list(v) for m, v in agg[K].items()} if K in agg else None) for K in SQ + SA}
J["cover_run"] = {str(K): {k: v for k, v in cov[K].items() if k != "ok"} for K in SQ + SA if cov[K]}
json.dump(J, open("results/paper_tables_dv.json", "w"), indent=1)
for K in SQ + SA:
    a = agg.get(K)
    print(K, "DIEM 3-seed:", None if a is None else {m: f"{v[0]:.2f}+-{v[1]:.2f}" for m, v in a.items()},
          "| per seed EM:", [None if e is None else round(e["em"], 2) for e in seeds[K]])
print("time tables:", list(J["time"]))

# ---------------------------------------------------------------- qualitative figure caption (macros)
def _tex(x):
    return str(x).replace("\\", "").replace("&", "\\&").replace("%", "\\%").replace("_", "\\_").replace("#", "\\#")


Q = json.load(open("results/qual_vis.json")) if os.path.exists("results/qual_vis.json") else {}
with open(G + "dv_qual.tex", "w") as f:
    for t, T in (("a", "A"), ("b", "B")):
        q = Q.get(t, {})
        vals = dict(scene=q.get("scene"), q=q.get("question"), gt=" / ".join(sorted(set(q.get("gts", [])))) if q else None,
                    diem=q.get("diem"), cover=q.get("cover"),
                    diemok=("correct" if q.get("diem_ok") else "wrong") if q else None,
                    coverok=("correct" if q.get("cover_ok") else "wrong") if q else None, pad=q.get("cover_padding_kept"))
        for k, v in vals.items():
            f.write(f"\\newcommand{{\\qual{T}{k}}}{{{PEND if v is None else _tex(v)}}}\n")
print("qual macros:", sorted(Q))
