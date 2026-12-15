"""
[Deep dive 2, part 2] What the SigLIP focus set contains, and what it costs (analysis only; the LLM attention is a
measuring instrument, never used by any method). On probed questions of 20 ScanQA-val and 20 SQA3D-test scenes,
seed 0, at the three target budgets of each dataset:

  attention kept   question-specific attention kept by the whole selection (CoVeR, dynvox, dynvox+focus), by the
                   focus tokens alone, and by the rest of the focus selection
  focus geometry   distinct 0.2 m voxels per focus token, views used, cross-view duplicates (another focus token from a
                   different view within 0.1 m), 3D spread
  coverage cost    3D p90 / largest gap of the focus selection vs dynvox
  SQA3D text       SigLIP top-n overlap of full text (situation + question) with situation-only and question-only text;
                   the LLM's attention split by suffix rows: situation rows vs question rows (Spearman between them,
                   and how much of each the focus set keeps)
-> results/deep_dive/focus_sel.json
"""
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
sg = lab.siglip()
NT = L.NTOK
selq = json.load(open("results/deep_dive/sel_q.json"))
SETS = {"scanqa": ("data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12", (787, 1225, 2012)),
        "sqa": ("data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12", (700, 1487, 2274))}
LAYERS = (8, 12, 16, 20)


def attention_rows(emb, s, m, groups):
    """mean attention (layers LAYERS, heads) of each row group (list of suffix row indices) on the s prefix positions"""
    T = emb.shape[0]
    H, KVH, HD = lab.H, lab.KVH, lab.HD
    acc = {g: torch.zeros(s, device=dev) for g in groups}

    class Done(Exception):
        pass

    def make(li):
        def hook(module, args, kwargs):
            h = kwargs["hidden_states"]
            q = module.q_proj(h[:, s:]).view(1, m, H, HD).transpose(1, 2)
            k = module.k_proj(h).view(1, T, KVH, HD).transpose(1, 2)
            cos, sin = module.rotary_emb(k, seq_len=T)
            q, _ = apply_rotary_pos_emb(q, q, cos, sin, torch.arange(s, T, device=dev)[None])
            k, _ = apply_rotary_pos_emb(k, k, cos, sin, torch.arange(T, device=dev)[None])
            att = torch.matmul(q.float(), repeat_kv(k, H // KVH).float().transpose(-1, -2)) / math.sqrt(HD)
            qpos = torch.arange(m, device=dev)[:, None] + s
            att = att.masked_fill((torch.arange(T, device=dev)[None, :] > qpos)[None, None], float("-inf")).softmax(-1)
            per_row = att[0].mean(0)[:, :s]                      # (m, s)
            for g, rows in groups.items():
                acc[g].add_(per_row[rows].mean(0))
            if li == max(LAYERS):
                raise Done()
        return hook

    hs = [lab.layers[li].self_attn.register_forward_pre_hook(make(li), with_kwargs=True) for li in LAYERS]
    try:
        lab.model.model(inputs_embeds=emb[None], position_ids=torch.arange(T, device=dev)[None], use_cache=False)
    except Done:
        pass
    finally:
        for hd in hs:
            hd.remove()
    return {g: v / len(LAYERS) for g, v in acc.items()}


def nn_dist(P, S, chunk=4096):
    return torch.cat([torch.cdist(P[i:i + chunk], S).min(1).values for i in range(0, P.shape[0], chunk)])


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def weights(sp):
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta)
    r = r / r.mean().clamp_min(1e-12)
    return sp["wcov"] * (a.floor + r).pow(a.gamma)


recs = []
for ds, (js, fr, budgets) in SETS.items():
    anns = {str(x["question_id"]): x for x in json.load(open(js))}
    probed = {}
    for q in selq:
        if q["ds"] == ds:
            probed.setdefault(q["scene"], []).append(q["qid"])
    scenes = sorted(probed)[::2][:20]
    for sid in scenes:
        sc = lab.load_scene(os.path.join(fr, sid))
        dense = sg.dense_from_llava(sc["vt"]).reshape(-1, 1152)
        vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
        keep = gidx >= 0
        P_all = sc["geo"][1][0].reshape(-1, 3).float()
        base = {}
        for K in budgets:
            nf = int(round(0.25 * K))
            spx = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
            base[K] = dict(cover=L.cover_mask(lab, sc, K).reshape(-1),
                           dynvox=L.quantize(lab, sc, K, weights(spx), emit="medoid", space=lab.diem_space(sc, spx, 1024, 1.0),
                                             seed=0, revive_impl="nosync")[0].reshape(-1))
            spf = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K - nf)
            base[K]["spf"], base[K]["spfd"], base[K]["wf"] = spf, lab.diem_space(sc, spf, 1024, 1.0), weights(spf)
        qa = []
        for qid in probed[sid]:
            x = anns[qid]
            sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
            text = (sit + a.sit_join + bare) if sit else bare
            t0, t1 = lab.prompt_parts(text, sc["V"])
            s = t0.shape[0] + vis.shape[0]
            m = t1.shape[0]
            groups = {"all": list(range(m))}
            if sit:   # split the suffix rows into situation and question parts by token count of the situation
                n_sit = len(lab.tok(sit, add_special_tokens=False).input_ids)
                groups["sit"] = list(range(min(n_sit, m - 1)))
                groups["q"] = list(range(min(n_sit, m - 1), m))
            att = attention_rows(torch.cat([t0, vis, t1], 0), s, m, groups)
            av = {}
            for g, v in att.items():
                z = torch.zeros(sc["V"] * NT, device=dev)
                z[gidx[keep]] = v[t0.shape[0]:][keep]
                av[g] = z
            qa.append((qid, x, sit, bare, text, av))
        mean_all = {g: torch.stack([q_[5][g] for q_ in qa if g in q_[5]]).mean(0) for g in ("all", "sit", "q") if any(g in q_[5] for q_ in qa)}
        for qid, x, sit, bare, text, av in qa:
            qs = {g: (v - mean_all[g]).clamp_min(0) for g, v in av.items()}
            rec = dict(ds=ds, scene=sid, qid=qid, has_sit=bool(sit), K={})
            if sit:
                rec["rho_sit_vs_q_attention"] = spearman(qs["sit"], qs["q"])
            for K in budgets:
                b = base[K]
                spf = b["spf"]
                nf = int(round(0.25 * K))
                rel = dense[spf["vidx"]] @ sg.text(text)
                fi = rel.topk(nf).indices
                mf = L.quantize(lab, sc, K, b["wf"], emit="medoid", space=b["spfd"], seed=0, revive_impl="nosync",
                                anchor=1.0, anchor_kind="idx", anchor_idx=fi)[0].reshape(-1)
                fg = spf["vidx"][fi]
                fmask = torch.zeros_like(mf)
                fmask[fg] = True
                rest = mf & ~fmask
                qm = lambda msk, g="all": float(qs[g][msk].sum() / qs[g].sum().clamp_min(1e-12))
                Pf = P_all[fg]
                vox = torch.unique(torch.floor(Pf / 0.2).long(), dim=0).shape[0]
                views = fg // NT
                d = torch.cdist(Pf, Pf)
                other_view = views[:, None] != views[None, :]
                dup = float(((d < 0.1) & other_view).any(1).float().mean())
                e = dict(q_cover=qm(b["cover"]), q_dynvox=qm(b["dynvox"]), q_focus_sel=qm(mf), q_focus_tokens=qm(fmask),
                         q_rest=qm(rest), uniform_focus=nf / (sc["V"] * NT), voxels_per_focus=vox / nf,
                         views_used=int(torch.unique(views).numel()), dup_cross_view=dup,
                         spread=float(Pf.std(0).norm()), overlap_dynvox=float((mf & b["dynvox"]).sum() / mf.sum()))
                Pv = spf["p"].float()
                for nm, msk in (("focus", mf), ("dynvox", b["dynvox"])):
                    gi = torch.where(msk)[0]
                    gi = gi[sc["geo"][1][1].reshape(-1)[gi]]
                    dd = nn_dist(Pv, P_all[gi])
                    e[f"p90_{nm}"], e[f"gap_{nm}"] = float(dd.quantile(0.9)), float(dd.max())
                if sit:
                    e["q_focus_tokens_sit_att"], e["q_focus_tokens_q_att"] = qm(fmask, "sit"), qm(fmask, "q")
                    e["q_dynvox_sit_att"], e["q_dynvox_q_att"] = qm(b["dynvox"], "sit"), qm(b["dynvox"], "q")
                    for nm, t_ in (("sit", sit), ("q", bare)):
                        fi2 = (dense[spf["vidx"]] @ sg.text(t_)).topk(nf).indices
                        e[f"focus_overlap_{nm}_only"] = len(set(fi.tolist()) & set(fi2.tolist())) / nf
                rec["K"][K] = e
            recs.append(rec)
        print(ds, sid, len(qa), flush=True)
json.dump(recs, open("results/deep_dive/focus_sel.json", "w"))
for ds, (_, _, budgets) in SETS.items():
    R = [r for r in recs if r["ds"] == ds]
    print(f"\n### {ds}: {len(R)} questions")
    if ds == "sqa":
        print(f"Spearman(question-specific attention from situation rows, from question rows): {st.mean(r['rho_sit_vs_q_attention'] for r in R if 'rho_sit_vs_q_attention' in r):+.3f}")
    keys = [k for k in R[0]["K"][budgets[0]]]
    for K in budgets:
        v = [r["K"][K] for r in R]
        print(f"K={K}: " + ", ".join(f"{k} {st.mean(e[k] for e in v if k in e):.3f}" for k in keys))
