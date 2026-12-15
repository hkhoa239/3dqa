"""
Diagnostic (dev only, no labels): is CORA's layer-16 question attention biased by view order, and is it consistent
across views of the same 3D spot? Our pool (DIEM at M = 28K/22, seed 0), layer-16 question attention (two_level).
Per question: share of the pool from each view vs share of CORA's top-B from each view; Spearman(view index, mean
attention) over the pool; attention agreement of cross-view duplicates (pool tokens from different views within
0.10 m in 3D) vs random cross-view pairs (rank correlation of attention).  -> results/two_level/view_bias.json
"""
import json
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
from llava.model import two_level as tl  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
NT, NL, H, KVH, HD = L.NTOK, len(lab.model.model.layers), lab.H, lab.KVH, lab.HD
ELL = 16
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", 700),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", 787)]


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def rankcorr(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


def question_rows(question, V, n0, nv):
    import copy
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return n0 + nv + torch.arange(int(torch.where(t1 == 151645)[0][0]), device=dev)


recs = []
for split, js, fr, K in SPLITS:
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 10)][:10]
    for sid in scenes:
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        M, B = tl.compute_M(K, NL, ELL, 0.5)
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=M)
        spd = lab.diem_space(sc, sp, 1024, 1.0)
        mask = L.quantize(lab, sc, M, weights(sp), emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
        vis, gidx = lab.visual_blocks(sc, mask)
        cand = torch.where(gidx >= 0)[0]
        g = gidx[cand]
        view = g // NT
        P = torch.zeros(V * NT, 3, device=dev)
        P[sp["vidx"]] = sp["p"].float()
        Pc = P[g]
        # cross-view duplicates: nearest token from another view within 0.10 m
        D = torch.cdist(Pc, Pc)
        D[view[:, None] == view[None, :]] = float("inf")
        dmin, nn = D.min(1)
        dup = torch.where(dmin < 0.10)[0]
        for x in by[sid][:5]:
            sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
            q = (sit + a.sit_join + bare) if sit else bare
            t0, t1 = lab.prompt_parts(q, V)
            n0, nv = t0.shape[0], vis.shape[0]
            emb = torch.cat([t0, vis, t1], 0)
            h = emb[None]
            pos = torch.arange(emb.shape[0], device=dev)[None]
            cache = DynamicCache()
            for li in range(ELL):
                h = lab.model.model.layers[li](h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
            A, _ = tl.question_attention(lab.model.model.layers[ELL], h, pos, question_rows(q, V, n0, nv), n0 + cand,
                                         H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
            s, meanA = tl.cora_score(A)
            top = torch.topk(s, B).indices
            pool_share = torch.bincount(view, minlength=V).float() / view.numel()
            top_share = torch.bincount(view[top], minlength=V).float() / B
            att_share = torch.zeros(V, device=dev).index_add_(0, view, meanA) / meanA.sum()
            # duplicates vs random cross-view pairs: rank agreement of attention
            r_dup = rankcorr(meanA[dup], meanA[nn[dup]]) if dup.numel() > 10 else None
            perm = torch.randperm(cand.numel(), generator=torch.Generator(device=dev).manual_seed(0), device=dev)
            r_rand = rankcorr(meanA, meanA[perm])
            recs.append(dict(split=split, scene=sid, qid=str(x["question_id"]), M=M, B=B,
                             pool_share=pool_share.tolist(), top_share=top_share.tolist(), att_share=att_share.tolist(),
                             spearman_view_att=rankcorr(view.float() + 1e-3 * torch.rand_like(view.float()), meanA),
                             n_dup=int(dup.numel()), dup_frac=float(dup.numel() / cand.numel()),
                             r_dup=r_dup, r_rand=r_rand))
        print(split, sid, flush=True)
json.dump(recs, open("results/two_level/view_bias.json", "w"), indent=1)
for split in ("sqaval", "scanqadev"):
    v = [r for r in recs if r["split"] == split]
    V = len(v[0]["pool_share"])
    ps = [st.mean(r["pool_share"][i] for r in v) for i in range(V)]
    ts = [st.mean(r["top_share"][i] for r in v) for i in range(V)]
    at = [st.mean(r["att_share"][i] for r in v) for i in range(V)]
    print(f"\n{split} ({len(v)} questions)")
    print("view:            " + " ".join(f"{i + 1:5d}" for i in range(V)))
    print("pool share  %:   " + " ".join(f"{100 * x:5.1f}" for x in ps))
    print("attention   %:   " + " ".join(f"{100 * x:5.1f}" for x in at))
    print("CORA top-B  %:   " + " ".join(f"{100 * x:5.1f}" for x in ts))
    print("top-B / pool:    " + " ".join(f"{t / p:5.2f}" for t, p in zip(ts, ps)))
    print(f"Spearman(view index, token attention): {st.mean(r['spearman_view_att'] for r in v):+.3f}")
    rd = [r["r_dup"] for r in v if r["r_dup"] is not None]
    print(f"cross-view duplicates (<0.10 m): {100 * st.mean(r['dup_frac'] for r in v):.0f}% of the pool; attention rank "
          f"agreement duplicates {st.mean(rd):+.3f} vs random pairs {st.mean(r['r_rand'] for r in v):+.3f}")
