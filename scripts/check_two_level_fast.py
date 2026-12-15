"""
Step 1 check: the fast question-free cut (fl_greedy_fast.fl_greedy_fast + two_level.visual_kv) against the screened
reference (two_level.question_attention -> joint_space -> nn_scale -> fl_greedy_select, config L16:gf1), on real
layer-16 states. Dev scenes only (SQA3D val, ScanQA dev), 8 scenes each, one question per scene (the cut does not
depend on the question), level 1 = DIEM seed 0 at the compute-matched M of every test budget
(ScanQA 394 / 787 / 1225 / 2012, SQA3D 350 / 700 / 1487 / 2274; ell = 16, r = 1/2).
Reports: identical sets (count), Jaccard, J_tau of both, selector time (median of 5 repeats after a warm-up) for the
reference and the fast path.  -> results/two_level/fast_check.json
"""
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import fl_greedy_fast as ff  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
ff._load()
NT, NL = L.NTOK, len(lab.model.model.layers)
H, KVH, HD = lab.H, lab.KVH, lab.HD
ELL = 16
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (350, 700, 1487, 2274)),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (394, 787, 1225, 2012))]


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def level1(sc, K, seed=0):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    w = weights(sp)
    mask = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    vidx, Z = sp["vidx"], spd["Z"]
    loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask.reshape(-1))[0]
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[loc[kept]]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    mass = torch.zeros(sc["V"] * NT, device=dev)
    mass[kept] = torch.zeros(kept.numel(), device=dev).index_add_(0, near, w.float())
    P = torch.zeros(sc["V"] * NT, 3, device=dev)
    P[vidx] = sp["p"].float()
    return mask, mass, P


def timed(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        r = fn()
        torch.cuda.synchronize()
        ts.append(1000 * (time.perf_counter() - t))
    return r, st.median(ts)


recs = []
for split, js, fr, budgets in SPLITS:
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 8)][:8]
    for sid in scenes:
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        x = by[sid][0]
        sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
        q = (sit + a.sit_join + bare) if sit else bare
        t0, t1 = lab.prompt_parts(q, V)
        for K in budgets:
            M, B = tl.compute_M(K, NL, ELL, 0.5)
            mask, mass, P = level1(sc, M)
            vis, gidx = lab.visual_blocks(sc, mask)
            n0, nv = t0.shape[0], vis.shape[0]
            cand = torch.where(gidx >= 0)[0]
            m_c, P_c = mass[gidx[cand]].clamp_min(1e-12), P[gidx[cand]]
            qrows = n0 + nv + torch.arange(4, device=dev)          # unused by the question-free reference cut
            emb = torch.cat([t0, vis, t1], 0)
            h = emb[None]
            pos = torch.arange(emb.shape[0], device=dev)[None]
            cache = DynamicCache()
            for li in range(ELL):
                h = lab.model.model.layers[li](h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
            layer = lab.model.model.layers[ELL]

            def ref_cut():
                A, kv = tl.question_attention(layer, h, pos, qrows, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
                Z = tl.joint_space(P_c, kv)
                return tl.fl_greedy_select(Z, m_c, B, 1.0 * tl.nn_scale(Z, m_c)), Z

            def fast_cut():
                Z = tl.joint_space(P_c, tl.visual_kv(layer, h, n0 + cand, KVH, HD))
                return ff.fl_greedy_fast(Z, m_c, B, 1.0)

            (sel_r, Z), t_r = timed(ref_cut)
            sel_f, t_f = timed(fast_cut)
            sr, sf = set(sel_r.tolist()), set(sel_f.tolist())
            tau = tl.nn_scale(Z, m_c)
            r = dict(split=split, scene=sid, K=K, M=M, B=B, n=int(cand.numel()), identical=sr == sf,
                     jaccard=len(sr & sf) / len(sr | sf), J_ref=tl.j_tau(Z, m_c, sel_r, tau), J_fast=tl.j_tau(Z, m_c, sel_f, tau),
                     ms_ref=t_r, ms_fast=t_f)
            recs.append(r)
            print(json.dumps(r), flush=True)
            del cache
json.dump(recs, open("results/two_level/fast_check.json", "w"), indent=1)
print("\n| budget K | M | B | identical | min Jaccard | ref ms | fast ms |\n|---|---|---|---|---|---|---|")
for K in sorted({r["K"] for r in recs}):
    v = [r for r in recs if r["K"] == K]
    print(f"| {K} | {v[0]['M']} | {v[0]['B']} | {sum(r['identical'] for r in v)}/{len(v)} | {min(r['jaccard'] for r in v):.4f} | "
          f"{st.median(r['ms_ref'] for r in v):.1f} | {st.median(r['ms_fast'] for r in v):.1f} |")
print("ALL IDENTICAL" if all(r["identical"] for r in recs) else
      f"NOT ALL IDENTICAL: {sum(not r['identical'] for r in recs)} of {len(recs)}; max J_fast/J_ref "
      f"{max(r['J_fast'] / max(r['J_ref'], 1e-30) for r in recs):.6f}")
