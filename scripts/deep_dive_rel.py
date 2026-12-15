"""
[Deep dive, part 5: relevance signals] On all probed questions of 15 ScanQA and 15 SQA3D scenes (deterministic pick):
  oracle   full-context LLM attention (layers 8/12/16/20; analysis only) and its question-specific part
           (minus the scene mean over these questions, clipped at 0)
  l0       DIEM-Q's LLM-free layer-0 relevance (parameters only)
  siglip   SigLIP text-patch relevance (question text vs pixel patches)
Reports, over valid tokens: Spearman(signal, oracle q-specific attention), recall of the top-5% attended tokens by the
signal's top 9/14/23%, and the oracle's own concentration (q-specific mass held by its top-K tokens), i.e. the
headroom of an ideal question-aware selection. -> results/deep_dive/rel.json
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
import numpy as np  # noqa: E402
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
import deep_dive_sel_helpers as H  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(128)
NT = L.NTOK
selq = json.load(open("results/deep_dive/sel_q.json"))
FR = {"scanqa": "data/scannetv2/ScanQA_uniform12", "sqa": "data/scannetv2/SQA_uniform12"}
ANN = {"scanqa": {str(x["question_id"]): x for x in json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))},
       "sqa": {str(x["question_id"]): x for x in json.load(open("data/SQA/SQA_test.json"))}}
FRAC = (0.09, 0.14, 0.23)


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


out = {"scanqa": [], "sqa": []}
sg = lab.siglip()
for ds in ("scanqa", "sqa"):
    scenes = sorted({q["scene"] for q in selq if q["ds"] == ds})[::5][:15]
    for sid in scenes:
        qids = [q["qid"] for q in selq if q["ds"] == ds and q["scene"] == sid]
        sc = lab.load_scene(os.path.join(FR[ds], sid))
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=787)
        vidx = sp["vidx"]
        vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
        keep = gidx >= 0
        dense = sg.dense_from_pixels(sc["images"])
        dense = dense.reshape(-1, dense.shape[-1])[vidx]
        recs = []
        for qid in qids:
            x = ANN[ds][qid]
            sit = (x.get("situation") or "").strip()
            question = (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()
            t0, t1 = lab.prompt_parts(question, sc["V"])
            att = H.oracle_attention(lab, torch.cat([t0, vis, t1], 0), t0.shape[0] + vis.shape[0], t1.shape[0])
            av = torch.zeros(sc["V"] * NT, device=dev)
            av[gidx[keep]] = att[t0.shape[0]:][keep]
            l0 = lab.l0_relevance(sc, sp, question, 128)
            sgr = sg.relevance_multi(dense, [sg.text(question)])
            recs.append((qid, av[vidx], l0.float(), sgr.float()))
        mean_att = torch.stack([r[1] for r in recs]).mean(0)
        n = vidx.numel()
        for qid, av, l0, sgr in recs:
            qs = (av - mean_att).clamp_min(0)
            top5 = qs.topk(max(1, int(0.05 * n))).indices
            e = dict(qid=qid, scene=sid, rho_l0=spearman(l0, qs), rho_siglip=spearman(sgr, qs), rho_raw_vs_qspec=spearman(av, qs))
            srt = qs.sort(descending=True).values
            for f in FRAC:
                k = int(f * n)
                e[f"oracle_conc_{f}"] = float(srt[:k].sum() / srt.sum().clamp_min(1e-12))
                for nm, sig in (("l0", l0), ("siglip", sgr)):
                    tk = sig.topk(k).indices
                    m = torch.zeros(n, dtype=torch.bool, device=dev)
                    m[tk] = True
                    e[f"recall5_{nm}_{f}"] = float(m[top5].float().mean())
                    e[f"qmass_{nm}_{f}"] = float(qs[m].sum() / qs.sum().clamp_min(1e-12))
            out[ds].append(e)
        print(ds, sid, len(recs), flush=True)
json.dump(out, open("results/deep_dive/rel.json", "w"), indent=1)
for ds, v in out.items():
    print(f"\n{ds}: n={len(v)} questions")
    print(f"  Spearman with question-specific attention: l0 {stt.mean(e['rho_l0'] for e in v):+.3f}, SigLIP {stt.mean(e['rho_siglip'] for e in v):+.3f}")
    for f in FRAC:
        print(f"  top {int(100 * f)}%: oracle keeps {stt.mean(e[f'oracle_conc_{f}'] for e in v):.3f} of q-specific mass | "
              f"l0 top-K keeps {stt.mean(e[f'qmass_l0_{f}'] for e in v):.3f}, SigLIP {stt.mean(e[f'qmass_siglip_{f}'] for e in v):.3f} "
              f"(uniform {f:.2f}) | recall of top-5% attended: l0 {stt.mean(e[f'recall5_l0_{f}'] for e in v):.3f}, SigLIP {stt.mean(e[f'recall5_siglip_{f}'] for e in v):.3f}")
