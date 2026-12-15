"""
[Deep dive, part 3: aggregation + figures] Reads results/deep_dive/{pred,sel_scene,sel_q}.json and the saved masks;
prints the tables used in docs/deep_dive.md and writes figures to docs/figs/deep_dive/.
"""
import glob
import json
import math
import os
import statistics as st
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FIG = "docs/figs/deep_dive/"
os.makedirs(FIG, exist_ok=True)
# validated reference palette, slots 1-3 (all-pairs safe), light surface
C = {"CoVeR": "#2a78d6", "dynvox": "#eb6834", "r128": "#1baf7a"}
SURF, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "font.size": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})
PCT = {"787": "9%", "1225": "14%", "2012": "23%", "700": "8%", "1487": "17%", "2274": "26%"}
pred = json.load(open("results/deep_dive/pred.json"))
sel = json.load(open("results/deep_dive/sel_scene.json"))
selq = json.load(open("results/deep_dive/sel_q.json"))
rows = sel["rows"]
print("hash check vs accuracy runs:", sel["hash_check"])


def mean(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def spearman(x, y):
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------ A. component statistics
print("\n## A. Component statistics (mean over scenes)\n")
keys = ["kept_pad", "view_entropy", "jaccard_cover", "cov_p90", "cov_max", "app_err", "outlier_frac", "floor_frac",
        "high_frac", "cam_dist_median", "cluster_median", "cluster_max", "singleton_frac", "voxel_edge"]
comp = {}
for r in rows:
    comp.setdefault((r["ds"], r["K"], r["method"]), []).append(r)
print("| set | K | method | " + " | ".join(keys) + " | full floor / high |")
print("|" + "---|" * (len(keys) + 4))
for (ds, K, m), rs in sorted(comp.items()):
    cells = []
    for k in keys:
        v = [r[k] for r in rs if k in r]
        cells.append(f"{mean(v):.3f}" if v else "–")
    print(f"| {ds} | {K} | {m} | " + " | ".join(cells) + f" | {mean(r['full_floor_frac'] for r in rs):.3f} / {mean(r['full_high_frac'] for r in rs):.3f} |")

# seed overlap of dynvox selections (from saved masks)
print("\n## A2. Selection overlap (Jaccard) between seeds and with CoVeR\n")
ov = defaultdict(list)
for f in glob.glob("results/deep_dive/masks/*.npz"):
    ds = os.path.basename(f).split("_")[0]
    z = np.load(f)
    Ks = sorted({k.split("|")[0] for k in z.files}, key=int)
    for K in Ks:
        m = {n: z[f"{K}|{n}"].reshape(-1) for n in ("CoVeR", "dynvox s0", "dynvox s1", "dynvox s2", "r128 s0")}
        J = lambda x, y: (x & y).sum() / (x | y).sum()
        ov[(ds, K, "dynvox s0 vs s1")].append(J(m["dynvox s0"], m["dynvox s1"]))
        ov[(ds, K, "dynvox s1 vs s2")].append(J(m["dynvox s1"], m["dynvox s2"]))
        ov[(ds, K, "dynvox s0 vs CoVeR")].append(J(m["dynvox s0"], m["CoVeR"]))
        ov[(ds, K, "dynvox s0 vs r128 s0")].append(J(m["dynvox s0"], m["r128 s0"]))
for k, v in sorted(ov.items()):
    print(f"| {k[0]} | {k[1]} | {k[2]} | {mean(v):.3f} |")

# ------------------------------------------------------------------ B. attention diagnostic
print("\n## B. Attention diagnostic (full-context LLM attention, analysis only)\n")
att = defaultdict(list)
for q in selq:
    for K, d in q["K"].items():
        for m, v in d.items():
            att[(q["ds"], K, m)].append(v)
print("| set | K | method | n | retained attention mass | retained question-specific mass | top-50 recall |")
print("|---|---|---|---|---|---|---|")
for (ds, K, m), v in sorted(att.items()):
    print(f"| {ds} | {K} | {m} | {len(v)} | {mean(x['mass'] for x in v):.3f} | {mean(x['qmass'] for x in v):.3f} | {mean(x['top50'] for x in v):.3f} |")
print("padding share of attention:", {ds: round(mean(q["att_pad_share"] for q in selq if q["ds"] == ds), 3) for ds in ("scanqa", "sqa")})

# does retaining question-specific attention predict the winner on disagreement questions?
print("\n## B2. Disagreement questions: winner vs difference in retained question-specific attention\n")
win_tab = {}
for q in selq:
    for K, d in q["K"].items():
        e = pred[f"{q['ds']}@{K}"]["per_q"].get(q["qid"])
        if e is None or e["cover"] == e["dyn0"]:
            continue
        dq = d["dynvox s0"]["qmass"] - d["CoVeR"]["qmass"]
        dm = d["dynvox s0"]["mass"] - d["CoVeR"]["mass"]
        win_tab.setdefault((q["ds"], K), []).append((dq, dm, e["dyn0"]))
for (ds, K), v in sorted(win_tab.items()):
    more = [w for dq, _, w in v if dq > 0]
    less = [w for dq, _, w in v if dq <= 0]
    v_sorted = sorted(v)
    n3 = len(v) // 3
    lo, hi = v_sorted[:n3], v_sorted[-n3:]
    print(f"| {ds} | {K} | n={len(v)} | ours keeps more q-specific attention: {len(more)} q, ours wins {100 * mean(more):.0f}% | "
          f"keeps less: {len(less)} q, wins {100 * mean(less):.0f}% | bottom third dq: wins {100 * mean(w for *_, w in lo):.0f}% | "
          f"top third: {100 * mean(w for *_, w in hi):.0f}% | spearman(dq, win) {spearman([x[0] for x in v], [x[2] for x in v]):.3f} |")

# by question group (ScanQA): retained q-specific attention, CoVeR vs dynvox
print("\n## B3. Retained question-specific attention by ScanQA group (all probed questions)\n")
grp = defaultdict(lambda: defaultdict(list))
for q in selq:
    for K, d in q["K"].items():
        e = pred[f"{q['ds']}@{K}"]["per_q"].get(q["qid"])
        if e is None:
            continue
        grp[(q["ds"], K)][e["g"]].append((d["CoVeR"]["qmass"], d["dynvox s0"]["qmass"], d["r128 s0"]["qmass"]))
for (ds, K), gg in sorted(grp.items()):
    print(f"{ds} {K}: " + "; ".join(f"{g} (n={len(v)}): CoVeR {mean(x[0] for x in v):.3f} dyn {mean(x[1] for x in v):.3f} r128 {mean(x[2] for x in v):.3f}"
                                     for g, v in sorted(gg.items(), key=lambda kv: -len(kv[1])) if len(v) >= 15))

# ------------------------------------------------------------------ C. scene level
print("\n## C. Scene level: per-scene EM difference (dynvox 3-seed mean - CoVeR) vs scene / selection statistics\n")
for key, r in pred.items():
    ds, K = key.split("@")
    xs = defaultdict(list)
    for sid, e in r["scenes"].items():
        cs = {m: next((x for x in rows if x["ds"] == ds and x["K"] == int(K) and x["scene"] == sid and x["method"] == m), None)
              for m in ("CoVeR", "dynvox s0")}
        if None in cs.values():
            continue
        d = (e["dynvox"] - e["cover"]) / e["n"]
        xs["dEM"].append(d)
        xs["n_q"].append(e["n"])
        xs["voxel_edge"].append(cs["dynvox s0"]["voxel_edge"])
        xs["jaccard"].append(cs["dynvox s0"]["jaccard_cover"])
        xs["d_cov_p90"].append(cs["dynvox s0"]["cov_p90"] - cs["CoVeR"]["cov_p90"])
        xs["d_app_err"].append(cs["dynvox s0"]["app_err"] - cs["CoVeR"]["app_err"])
        xs["d_floor"].append(cs["dynvox s0"]["floor_frac"] - cs["CoVeR"]["floor_frac"])
        xs["d_entropy"].append(cs["dynvox s0"]["view_entropy"] - cs["CoVeR"]["view_entropy"])
    w = np.array(xs["n_q"], float)
    print(f"{key}: scenes={len(xs['dEM'])}, weighted mean dEM {100 * float(np.average(xs['dEM'], weights=w)):+.2f} pp; "
          + ", ".join(f"rho(dEM,{k})={spearman(xs['dEM'], xs[k]):+.2f}" for k in ("voxel_edge", "jaccard", "d_cov_p90", "d_app_err", "d_floor", "d_entropy")))

# ------------------------------------------------------------------ figures
def fig_groups():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
    for ax, K in zip(axes, ("787", "1225", "2012")):
        r = pred[f"scanqa@{K}"]
        gs = [g for g, e in sorted(r["groups"].items(), key=lambda kv: -kv[1]["n"]) if e["n"] >= 50]
        y = np.arange(len(gs))
        for off, fam in ((-0.18, "dynvox"), (0.18, "r128")):
            nets = [r["groups"][g][fam]["nets"] for g in gs]
            n = [r["groups"][g]["n"] for g in gs]
            d = [100 * mean(x) / nn for x, nn in zip(nets, n)]
            lo = [100 * min(x) / nn for x, nn in zip(nets, n)]
            hi = [100 * max(x) / nn for x, nn in zip(nets, n)]
            ax.barh(y + off, d, height=0.32, color=C[fam], label={"dynvox": "DIEM-exact + dynamic voxel", "r128": "DIEM r128"}[fam])
            ax.errorbar(d, y + off, xerr=[np.subtract(d, lo), np.subtract(hi, d)], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, [f"{g} ({r['groups'][g]['n']})" for g in gs])
        ax.invert_yaxis()
        ax.set_title(f"ScanQA {PCT[K]}", loc="left", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("EM difference vs CoVeR (percentage points); bar = 3-seed mean, whisker = seed range", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(FIG + "groups_scanqa.png", dpi=160)


def fig_groups_sqa():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.2), sharey=True)
    for ax, K in zip(axes, ("700", "1487", "2274")):
        r = pred[f"sqa@{K}"]
        gs = [g for g, e in sorted(r["groups"].items(), key=lambda kv: -kv[1]["n"]) if e["n"] >= 50]
        y = np.arange(len(gs))
        for off, fam in ((-0.18, "dynvox"), (0.18, "r128")):
            nets = [r["groups"][g][fam]["nets"] for g in gs]
            n = [r["groups"][g]["n"] for g in gs]
            d = [100 * mean(x) / nn for x, nn in zip(nets, n)]
            lo = [100 * min(x) / nn for x, nn in zip(nets, n)]
            hi = [100 * max(x) / nn for x, nn in zip(nets, n)]
            ax.barh(y + off, d, height=0.32, color=C[fam], label={"dynvox": "DIEM-exact + dynamic voxel", "r128": "DIEM r128"}[fam])
            ax.errorbar(d, y + off, xerr=[np.subtract(d, lo), np.subtract(hi, d)], fmt="none", ecolor=INK2, elinewidth=0.8, capsize=2)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_yticks(y, [f"{g} ({r['groups'][g]['n']})" for g in gs])
        ax.invert_yaxis()
        ax.set_title(f"SQA3D {PCT[K]}", loc="left", fontsize=10)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("EM difference vs CoVeR (percentage points); bar = 3-seed mean, whisker = seed range", fontsize=9, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(FIG + "groups_sqa.png", dpi=160)


def fig_cider():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    for ax, K in zip(axes, ("787", "1225", "2012")):
        r = pred[f"scanqa@{K}"]
        gs = [g for g, e in sorted(r["groups"].items(), key=lambda kv: -kv[1]["n"]) if e["n"] >= 50]
        d = [r["groups"][g]["dynvox"]["cider_contrib"] - r["groups"][g]["CoVeR"]["cider_contrib"] for g in gs]
        y = np.arange(len(gs))
        ax.barh(y, d, height=0.55, color=C["dynvox"])
        ax.axvline(0, color=INK2, lw=0.8)
        tot = r["all"]["dynvox"]["cider_contrib"] - r["all"]["CoVeR"]["cider_contrib"]
        ax.set_yticks(y, gs)
        ax.invert_yaxis()
        ax.set_title(f"ScanQA {PCT[K]}: total CIDEr gap {tot:+.2f}", loc="left", fontsize=10)
    fig.supxlabel("group's share of the corpus CIDEr gap (DIEM-exact + dynamic voxel, 3-seed mean, minus CoVeR); shares sum to the total", fontsize=9, color=INK2)
    fig.tight_layout()
    fig.savefig(FIG + "cider_decomposition.png", dpi=160)


def fig_length():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), sharey=True)
    for ax, K in zip(axes, ("787", "1225", "2012")):
        cb = pred[f"scanqa@{K}"]["cider_by_pred_len"]
        L_ = ["1", "2", "3", "4"]
        x = np.arange(4)
        for off, m, nm in ((-0.2, "CoVeR", "CoVeR"), (0.2, "dynvox s0", "dynvox")):
            ax.bar(x + off, [100 * cb[m].get(l, [0, 0])[0] / 4675 for l in L_], width=0.36, color=C[nm], label=nm if nm == "CoVeR" else "DIEM-exact + dynamic voxel (seed 0)")
        ax.set_xticks(x, ["1 word", "2", "3", "4+"])
        ax.set_title(f"ScanQA {PCT[K]}", loc="left", fontsize=10)
        ax.set_ylabel("% of answers")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG + "answer_length.png", dpi=160)


def fig_attention():
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.2))
    for ax, ds, Ks in ((axes[0], "scanqa", ("787", "1225", "2012")), (axes[1], "sqa", ("700", "1487", "2274"))):
        x = np.arange(len(Ks))
        for off, m, nm in ((-0.27, "CoVeR", "CoVeR"), (0, "dynvox s0", "dynvox"), (0.27, "r128 s0", "r128")):
            v = [mean(t["qmass"] for t in att[(ds, K, m)]) for K in Ks]
            ax.bar(x + off, v, width=0.25, color=C[nm], label={"CoVeR": "CoVeR", "dynvox": "DIEM-exact + dynamic voxel", "r128": "DIEM r128"}[nm])
        ax.set_xticks(x, [PCT[K] for K in Ks])
        ax.set_title({"scanqa": "ScanQA", "sqa": "SQA3D"}[ds] + ": retained question-specific attention", loc="left", fontsize=10)
        ax.set_ylim(0, None)
        ax.set_ylabel("fraction of question-specific attention kept")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG + "attention_retained.png", dpi=160)


for f in (fig_groups, fig_groups_sqa, fig_cider, fig_length, fig_attention):
    f()
print("\nfigures ->", sorted(os.listdir(FIG)))
