"""
Qualitative figure for the report: which tokens CoVeR and DIEM (seed 0) keep, ScanQA val at 9% (787 tokens).
Examples are picked by a fixed rule from the final runs (no cherry-picking by appearance): the first question in file
order that DIEM answers correctly and CoVeR (our run) does not, and the first with the opposite outcome in a different
scene (both selectors are question-free, so two questions of one scene would show the same selections).
Per example: 4 of the 12 views (views 0, 3, 6, 9) per method with the dropped tokens darkened, and a top view (x-y) of the
kept tokens' 3D points over all valid tokens. DIEM's selection (seed 0, the accuracy runs' code path) is recomputed and
checked against the selection hash recorded by the seed-0 accuracy run.
-> docs/report/figure/qual_scanqa_{a,b}.png, results/qual_vis.json
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402

K = 787
VAR = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"     # DIEM, seed 0
C_DIEM, C_COVER = "#2A78D6", "#EB6834"            # categorical slots 1 and 2 (validated pair)
C_BG, INK, INK2 = "#D6D5D0", "#1F1F1E", "#5F5E5A"
VIEWS = (0, 3, 6, 9)
torch.set_grad_enabled(False)


def rows(path):
    out = []
    for line in open(path):
        r = json.loads(line)
        if not r.get("_summary"):
            out.append(r)
    return out


ours = {r["question_id"]: r for r in rows("results/emq/diem/xd_scanqa_787.jsonl")}
cov = {r["question_id"]: r for r in rows("results/emq/diem/scanqa_787.jsonl")}
order = [q for q in ours if q in cov]
pick = {}
for q in order:
    o, c = ours[q]["res"][f"{VAR}@{K}"]["ok"], cov[q]["res"][f"cover@{K}"]["ok"]
    if o and not c and "a" not in pick:
        pick["a"] = q
    if c and not o and "b" not in pick and "a" in pick and ours[q]["scene_id"] != ours[pick["a"]]["scene_id"]:
        pick["b"] = q
    if len(pick) == 2:
        break

a = L.parse()
lab = L.Lab(a)
lab.diem_metric(1024)
ev = lab.ev
frames_root = "data/scannetv2/ScanQA_uniform12"
meta = {}
for tag, q in sorted(pick.items()):
    r = ours[q]
    sc = lab.load_scene(os.path.join(frames_root, r["scene_id"]))
    V = sc["V"]
    m_cov = L.cover_mask(lab, sc, K).reshape(-1)
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    rr = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=lab.dev), sp["p"], a.sigma, a.eta)
    rr = rr / rr.mean()
    m_dim = L.quantize(lab, sc, K, sp["wcov"] * (a.floor + rr).pow(a.gamma), emit="medoid", space=spd, seed=0, revive_impl="nosync")[0].reshape(-1)
    h = hashlib.sha1(torch.where(m_dim)[0].cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]
    hash_ok = h == r["res"][f"{VAR}@{K}"].get("sel_hash")
    pos = torch.full((V * L.NTOK,), -1, dtype=torch.long, device=lab.dev)
    pos[sp["vidx"]] = torch.arange(sp["vidx"].numel(), device=lab.dev)
    P = sp["p"].cpu().numpy()

    imgs = [np.asarray(ev.resize_and_pad_image(Image.open(f).convert("RGB"), [384, 384])) for f in sc["frames"]]
    fig = plt.figure(figsize=(7.2, 3.15), dpi=220)
    gs = fig.add_gridspec(2, 6, width_ratios=[0.18, 1, 1, 1, 1, 1.25], wspace=0.04, hspace=0.06)
    for row, (name, m, col) in enumerate((("CoVeR", m_cov, C_COVER), ("DIEM", m_dim, C_DIEM))):
        ax = fig.add_subplot(gs[row, 0])
        ax.axis("off")
        ax.text(0.5, 0.5, name, rotation=90, ha="center", va="center", fontsize=8, color=INK, fontweight="bold")
        mk = m.view(V, L.NTOK).cpu().numpy()
        for j, v in enumerate(VIEWS):
            ax = fig.add_subplot(gs[row, 1 + j])
            im = imgs[v].astype(np.float32).copy()
            keep = mk[v].reshape(27, 27)
            dim = np.ones((384, 384), np.float32) * 0.4
            dim[:378, :378] = np.where(np.kron(keep, np.ones((14, 14))) > 0, 1.0, 0.4)
            ax.imshow((im * dim[..., None]).clip(0, 255).astype(np.uint8))
            ax.set_xticks([])
            ax.set_yticks([])
            for s_ in ax.spines.values():
                s_.set_color("#BDBCB7")
                s_.set_linewidth(0.5)
            if row == 0:
                ax.set_title(f"view {v + 1}", fontsize=6.5, color=INK2, pad=2)
            ax.text(4, 380, f"{int(keep.sum())} kept", fontsize=5.5, color="white", va="bottom")
        ax = fig.add_subplot(gs[row, 5])
        ax.scatter(P[:, 0], P[:, 1], s=0.15, c=C_BG, linewidths=0, rasterized=True)
        kept = torch.where(m)[0]
        kv = pos[kept]
        kv = kv[kv >= 0].cpu().numpy()
        ax.scatter(P[kv, 0], P[kv, 1], s=1.6, c=col, linewidths=0, rasterized=True)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s_ in ax.spines.values():
            s_.set_color("#BDBCB7")
            s_.set_linewidth(0.5)
        n_pad = int(kept.numel() - kv.size)
        ax.text(0.02, 0.02, f"{kv.size} kept" + (f" (+{n_pad} padding)" if n_pad else ""), transform=ax.transAxes,
                fontsize=5.5, color=INK2)
        if row == 0:
            ax.set_title("top view of kept tokens", fontsize=6.5, color=INK2, pad=2)
    out = f"docs/report/figure/qual_scanqa_{tag}.png"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    meta[tag] = dict(question_id=q, scene=r["scene_id"], question=r["question"], gts=r["gts"],
                     diem=r["res"][f"{VAR}@{K}"]["answer"], cover=cov[q]["res"][f"cover@{K}"]["answer"],
                     diem_ok=r["res"][f"{VAR}@{K}"]["ok"], cover_ok=cov[q]["res"][f"cover@{K}"]["ok"],
                     diem_hash_matches_accuracy_run=hash_ok, cover_padding_kept=int((m_cov & sc["is_pad"].reshape(-1)).sum()),
                     figure=out)
    print(tag, json.dumps(meta[tag]), flush=True)
json.dump(meta, open("results/qual_vis.json", "w"), indent=1)
