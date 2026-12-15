"""
[Deep dive, part 4: qualitative] For selected questions, the 4 views carrying the most question-specific attention
(full-context LLM attention minus the scene's mean over its questions; analysis only), shown three ways: tokens kept
by CoVeR, tokens kept by DIEM-exact + dynamic voxel (seed 0), and the attention heatmap. Kept tokens at full
brightness, dropped tokens darkened. -> docs/figs/deep_dive/qual_*.png and results/deep_dive/qual.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import emq_lab as L  # noqa: E402
import deep_dive_sel_helpers as H  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
NT, G, P = L.NTOK, L.GRID, L.PATCH
FIG = "docs/figs/deep_dive/"
SURF, INK, INK2 = "#fcfcfb", "#0b0b0b", "#52514e"
pred = json.load(open("results/deep_dive/pred.json"))
selq = json.load(open("results/deep_dive/sel_q.json"))
FR = {"scanqa": "data/scannetv2/ScanQA_uniform12", "sqa": "data/scannetv2/SQA_uniform12"}
ANN = {"scanqa": {str(x["question_id"]): x for x in json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))},
       "sqa": {str(x["question_id"]): x for x in json.load(open("data/SQA/SQA_test.json"))}}
ANS = {}
for ds, Ks, cov in (("scanqa", (787, 1225, 2012), "scanqa_{K}"), ("sqa", (700, 1487, 2274), "ns_sqa_{K}")):
    for K in Ks:
        for fn, key in ((cov.format(K=K), f"cover@{K}"), (f"xd_{ds}_{K}", f"{H.XD}@{K}")):
            for line in open(f"results/emq/diem/{fn}.jsonl"):
                r = json.loads(line)
                if not r.get("_summary") and key in r["res"]:
                    ANS[(str(r["question_id"]), key)] = r["res"][key]["answer"]


def pick():
    """pre-declared picks: for each pattern, the probed question with the largest |difference| in retained
    question-specific attention among those matching it"""
    pats = [("scanqa", "2012", "where", "cover"), ("scanqa", "2012", "what (spatial relation)", "cover"),
            ("scanqa", "787", "what color", "dyn"), ("scanqa", "1225", "how many", "dyn"),
            ("sqa", "1487", "what", "cover"), ("sqa", "700", "which", "dyn")]
    out = []
    for ds, K, g, winner in pats:
        best = None
        for q in selq:
            if q["ds"] != ds:
                continue
            e = pred[f"{ds}@{K}"]["per_q"].get(q["qid"])
            if e is None or e["g"] != g or e["cover"] == e["dyn0"]:
                continue
            if (winner == "cover") != bool(e["cover"]):
                continue
            d = q["K"][K]
            score = abs(d["dynvox s0"]["qmass"] - d["CoVeR"]["qmass"])
            if best is None or score > best[0]:
                best = (score, q)
        if best:
            out.append((ds, K, g, winner, best[1]))
    return out


def frames(ds, sid):
    cps = lab.ev.list_first_n_frames(os.path.join(FR[ds], sid, "color"))
    return [np.asarray(lab.ev.resize_and_pad_image(Image.open(p).convert("RGB"), [384, 384])) for p in cps]


def overlay(img, keep):
    """keep (729,) bool -> image with dropped patches darkened"""
    im = img.astype(float).copy()
    mk = np.kron(keep.reshape(G, G), np.ones((P, P)))
    im[:G * P, :G * P] *= (0.22 + 0.78 * mk)[..., None]
    im[G * P:, :] *= 0.22
    im[:, G * P:] *= 0.22
    return im.clip(0, 255).astype(np.uint8)


picked = pick()
meta = []
for ds, K, g, winner, q in picked:
    sid = q["scene"]
    sc = lab.load_scene(os.path.join(FR[ds], sid))
    z = np.load(f"results/deep_dive/masks/{ds}_{sid}.npz")
    mc, md = z[f"{K}|CoVeR"].reshape(sc["V"], NT), z[f"{K}|dynvox s0"].reshape(sc["V"], NT)
    # question-specific attention: this question minus the mean over the scene's questions (as in deep_dive_sel)
    qs = [x for x in ANN[ds].values() if x["scene_id"] == sid]
    vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
    keep = gidx >= 0
    atts, mine = [], None
    for x in qs[:60] + ([ANN[ds][q["qid"]]] if ANN[ds][q["qid"]] not in qs[:60] else []):
        sit = (x.get("situation") or "").strip()
        question = (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()
        t0, t1 = lab.prompt_parts(question, sc["V"])
        att = H.oracle_attention(lab, torch.cat([t0, vis, t1], 0), t0.shape[0] + vis.shape[0], t1.shape[0])
        av = torch.zeros(sc["V"] * NT, device=dev)
        av[gidx[keep]] = att[t0.shape[0]:][keep]
        atts.append(av)
        if str(x["question_id"]) == q["qid"]:
            mine = av
    qspec = (mine - torch.stack(atts).mean(0)).clamp_min(0).view(sc["V"], NT).cpu().numpy()
    views = np.argsort(-qspec.sum(1))[:4]
    imgs = frames(ds, sid)
    fig, axes = plt.subplots(3, 4, figsize=(9.6, 7.6))
    vmax = np.quantile(qspec[views], 0.995) + 1e-12
    for j, v in enumerate(views):
        axes[0, j].imshow(overlay(imgs[v], mc[v]))
        axes[1, j].imshow(overlay(imgs[v], md[v]))
        axes[2, j].imshow(imgs[v], alpha=0.55)
        heat = np.kron(qspec[v].reshape(G, G), np.ones((P, P)))
        axes[2, j].imshow(np.ma.masked_less(heat, vmax * 0.05), cmap="Oranges", vmin=0, vmax=vmax, alpha=0.85,
                          extent=(0, G * P, G * P, 0))
        for i in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])
            axes[i, j].grid(False)
        axes[0, j].set_title(f"view {v}: kept CoVeR {int(mc[v].sum())} / ours {int(md[v].sum())}", fontsize=7.5, color=INK2)
    d = q["K"][K]
    axes[0, 0].set_ylabel(f"CoVeR\nq-attn kept {d['CoVeR']['qmass']:.2f}", fontsize=8.5)
    axes[1, 0].set_ylabel(f"DIEM-exact + dyn. voxel\nq-attn kept {d['dynvox s0']['qmass']:.2f}", fontsize=8.5)
    axes[2, 0].set_ylabel("question-specific\nattention (all tokens)", fontsize=8.5)
    x = ANN[ds][q["qid"]]
    gt = x["answers"] if ds == "scanqa" else x["answers"]
    ac, ad = ANS.get((q["qid"], f"cover@{K}"), "?"), ANS.get((q["qid"], f"{H.XD}@{K}"), "?")
    sit = (x.get("situation") or "")
    title = (f"{ds.upper()} {K} tokens ({g}) | {sid}\n" + (f"situation: {sit}\n" if sit else "") +
             f"Q: {x['question']}\nGT: {' | '.join(gt[:3])}    CoVeR: {ac} ({'✓' if pred[f'{ds}@{K}']['per_q'][q['qid']]['cover'] else '✗'})"
             f"    ours: {ad} ({'✓' if pred[f'{ds}@{K}']['per_q'][q['qid']]['dyn0'] else '✗'})")
    fig.suptitle(title, fontsize=9, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.9 if not sit else 0.87))
    name = f"qual_{ds}_{K}_{g.split()[0].strip('(')}_{winner}.png".replace("/", "")
    fig.savefig(FIG + name, dpi=150)
    plt.close(fig)
    meta.append(dict(file=name, ds=ds, K=K, group=g, winner=winner, scene=sid, qid=q["qid"], question=x["question"],
                     situation=sit, gt=gt, cover=ac, ours=ad, qmass=dict(cover=d["CoVeR"]["qmass"], ours=d["dynvox s0"]["qmass"]),
                     views=[int(v) for v in views],
                     kept_in_views=dict(cover=[int(mc[v].sum()) for v in views], ours=[int(md[v].sum()) for v in views])))
    print(name, flush=True)
json.dump(meta, open("results/deep_dive/qual.json", "w"), indent=1)
