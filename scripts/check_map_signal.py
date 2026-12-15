"""
[MAP-3D] Held-out agreement check before any accuracy run: how well does the distilled predictor reproduce the frozen
LLM's question-specific attention, compared with SigLIP (llava features, full text: the current focus signal) and
DIEM-Q's layer-0 relevance? Real evaluation pipeline (Lab.load_scene, valid tokens only, the question text exactly as
in evaluation). Teacher = layers 8/12/16/20 attention (cached-prefix probe), question-specific part.
Splits: SQA3D val (held out from predictor training and model selection; 15 scenes) and ScanQA val (diagnostic only,
15 scenes; no decision is taken on it). Metrics: Spearman, question-specific mass kept by the signal's top 2.25% /
9% / 23% valid tokens, oracle share. -> results/map_signal_check.json
"""
import json
import os
import statistics as stt
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(128)
NT = L.NTOK
MODEL = os.environ.get("MAP_MODEL", "results/map/predictor.pt")
mp = lab.map_predictor(MODEL)
sg = lab.siglip()
FR = {"sqaval": "data/scannetv2/SQA_uniform12", "scanqa": "data/scannetv2/ScanQA_uniform12"}
ANN = {"sqaval": json.load(open("data/SQA/SQA_val.json")), "scanqa": json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))}
FRAC = (0.0225, 0.09, 0.23)


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


out = {}
for split in ("sqaval", "scanqa"):
    by = {}
    for x in ANN[split]:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(FR[split], s))][::4][:15]
    recs = []
    for sid in scenes:
        sc = lab.load_scene(os.path.join(FR[split], sid))
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=787)
        vidx = sp["vidx"]
        n = vidx.numel()
        vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
        keep = gidx >= 0
        qs = by[sid][:40]
        q_text = [((x.get("situation") or "").strip() + a.sit_join + x["question"].strip()) if (x.get("situation") or "").strip()
                  else x["question"].strip() for x in qs]
        t0, _ = lab.prompt_parts(q_text[0], sc["V"])
        s = t0.shape[0] + vis.shape[0]
        cache = lab.prefill(torch.cat([t0, vis], 0))
        dense = sg.dense_from_llava(sc["vt"]).reshape(-1, 1152)[vidx]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            keys = mp.visual(sc["proj"])
        rows = []
        for x, q in zip(qs, q_text):
            _, t1 = lab.prompt_parts(q, sc["V"])
            att = lab.probe(cache, s, t1, (8, 12, 16, 20))
            av = torch.zeros(sc["V"] * NT, device=dev)
            av[gidx[keep]] = att[t0.shape[0]:][keep]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pm = mp.predict(keys, mp.queries(t1)).float()[vidx]
            rows.append((av[vidx], pm, dense @ sg.text(q), lab.l0_relevance(sc, sp, q, 128).float()))
        del cache
        mean_att = torch.stack([r[0] for r in rows]).mean(0)
        for av, pm, sgr, l0 in rows:
            qsp = (av - mean_att).clamp_min(0)
            srt = qsp.sort(descending=True).values
            e = {}
            for nm, sig in (("map", pm), ("siglip", sgr), ("l0", l0)):
                e[f"rho_{nm}"] = spearman(sig, qsp)
                for f in FRAC:
                    e[f"q_{nm}_{f}"] = float(qsp[sig.topk(int(f * n)).indices].sum() / qsp.sum().clamp_min(1e-12))
            for f in FRAC:
                e[f"q_oracle_{f}"] = float(srt[:int(f * n)].sum() / srt.sum().clamp_min(1e-12))
            recs.append(e)
        print(split, sid, len(rows), flush=True)
    out[split] = {k: stt.mean(r[k] for r in recs) for k in recs[0]}
    out[split]["n"] = len(recs)
json.dump(dict(model=MODEL, **out), open(os.environ.get("MAP_CHECK_OUT", "results/map_signal_check.json"), "w"), indent=1)
for split, v in out.items():
    print(f"\n{split} (n={v['n']} questions)")
    print("| signal | Spearman | q-mass top 2.25% | top 9% | top 23% |\n|---|---|---|---|---|")
    for nm in ("map", "siglip", "l0"):
        print(f"| {nm} | {v[f'rho_{nm}']:+.3f} | {v[f'q_{nm}_0.0225']:.3f} | {v[f'q_{nm}_0.09']:.3f} | {v[f'q_{nm}_0.23']:.3f} |")
    print(f"| oracle | 1 | {v['q_oracle_0.0225']:.3f} | {v['q_oracle_0.09']:.3f} | {v['q_oracle_0.23']:.3f} |")
