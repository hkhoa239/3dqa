"""
[DIEM-Q] Correctness checks before the SQA3D run (docs/diem_math.md §11). No QA labels are used.

 1  r equals an independent computation (q_proj/k_proj modules with biases, HF repeat_kv, fp64)  -> also shows
    the key-bias invariance of Prop. 7(b), since our path drops the key bias
 2  r: mean 1, positive, finite; concentration and per-view spread
 3  no decoder layer runs during relevance + selection
 4  exactly K distinct original tokens
 5  same question twice -> identical selection; different questions -> different selections
 6  overlap with question-free DIEM

usage: python scripts/check_diemq.py [--scenes 2]
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
n_sc = int(sys.argv[sys.argv.index("--scenes") + 1]) if "--scenes" in sys.argv else 2
sys.argv = ["emq_lab.py", "--dataset", "sqa", "--json_path", "data/SQA/SQA_test.json", "--settle_s", "0",
            "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import diem as dm  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lm = lab.model.get_model()
at = lm.layers[0].self_attn
calls = {"n": 0}
hooks = [layer.register_forward_pre_hook(lambda *x, **k: calls.__setitem__("n", calls["n"] + 1)) for layer in lm.layers]
hooks.append(lm.register_forward_pre_hook(lambda *x, **k: calls.__setitem__("n", calls["n"] + 1)))
met = lab.diem_metric(128)
H, G, dh = lab.H, lab.KVH, lab.HD

anns = json.load(open("data/SQA/SQA_test.json"))
by_scene = {}
for x in anns:
    by_scene.setdefault(x["scene_id"], []).append(x)
scenes = list(by_scene)[:n_sc]


def qtext(x):
    sit = (x.get("situation") or "").strip()
    return (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()


def select(sc, sp, spd, K, r):
    """the wem rel branch: 3D diffusion, mean-1 normalization, w = w_cov (floor + r)^gamma, e-means on DIEM space"""
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta) if a.eta > 0 else r
    r = r / r.mean().clamp_min(1e-12)
    w = sp["wcov"] * (a.floor + r).pow(a.gamma)
    return L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0)


out = {"scenes": []}
for sid in scenes:
    sc = lab.load_scene(os.path.join("data/scannetv2/SQA_uniform12", sid))
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=1225)
    spd = lab.diem_space(sc, sp, 128, 1.0)
    qs = by_scene[sid][:3]
    rec = {"scene": sid, "n_questions_checked": len(qs)}
    c0 = calls["n"]
    rs = [lab.l0_relevance(sc, sp, qtext(x), 128) for x in qs]
    # ---- 1. independent reference (fp64, module path, biases included, softmax over the valid visual tokens)
    x_ = sc["proj"].reshape(-1, sc["proj"].shape[-1])[sp["vidx"]]
    u = dm.rmsnorm(x_, met["norm_w"], met["eps"]).double()
    k_ref = (u @ at.k_proj.weight.double().T + at.k_proj.bias.double()).view(-1, G, dh).transpose(0, 1)
    k_rep = repeat_kv(k_ref[None], H // G)[0]                                        # (H, n, dh)
    errs = []
    for x, r in zip(qs, rs):
        ids = lab.tok(qtext(x), add_special_tokens=False, return_tensors="pt").input_ids[0].to(dev)
        e = dm.rmsnorm(lm.embed_tokens(ids), met["norm_w"], met["eps"]).double()
        q = (e @ at.q_proj.weight.double().T + at.q_proj.bias.double()).view(-1, H, dh).transpose(0, 1)
        p = (torch.einsum("htd,hnd->htn", q, k_rep) / math.sqrt(dh)).softmax(-1)
        r_ref = p.sum((0, 1)) * (u.shape[0] / (H * q.shape[1]))
        errs.append(float(((r.double() - r_ref).abs() / r_ref).max()))
    rec["1_max_rel_err_vs_reference"] = max(errs)
    # ---- 2. statistics
    r = rs[0]
    srt = r.sort(descending=True).values
    view = sp["vidx"] // L.NTOK
    vm = torch.zeros(sc["V"], device=dev).index_add_(0, view, r) / r.sum()
    rec["2_stats"] = dict(mean=float(r.mean()), min=float(r.min()), max=float(r.max()),
                          finite=bool(torch.isfinite(r).all()),
                          top10pct_mass=float(srt[: max(1, len(srt) // 10)].sum() / srt.sum()),
                          per_view_mass=[round(float(v), 3) for v in vm],
                          corr_with_view_index=float(torch.corrcoef(torch.stack([r, view.float()]))[0, 1]),
                          question=qtext(qs[0]))
    # ---- 4/5/6. selections
    sel = {}
    for K in (1225, 3499):
        spK = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=K)
        spdK = lab.diem_space(sc, spK, 128, 1.0)
        m0, feat, _, _ = select(sc, spK, spdK, K, rs[0])
        m0b = select(sc, spK, spdK, K, lab.l0_relevance(sc, spK, qtext(qs[0]), 128))[0]
        m1 = select(sc, spK, spdK, K, rs[1])[0]
        md = select(sc, spK, spdK, K, torch.ones_like(rs[0]))[0]                     # DIEM (question-free)
        vis, gidx = lab.visual_blocks(sc, m0, feat)
        keep = gidx >= 0
        ref = sc["proj"].reshape(-1, sc["proj"].shape[-1])[gidx[keep]]
        sel[K] = dict(kept=int(m0.sum()), distinct=int(torch.unique(gidx[keep]).numel()),
                      emitted_equal_original=bool(torch.equal(vis[keep], ref)),
                      same_question_identical=bool(torch.equal(m0, m0b)),
                      other_question_overlap=float((m0 & m1).sum() / K),
                      overlap_with_DIEM=float((m0 & md).sum() / K))
    rec["4_5_6_selection"] = sel
    rec["3_decoder_calls"] = calls["n"] - c0
    out["scenes"].append(rec)
    print(json.dumps(rec), flush=True)

for hk in hooks:
    hk.remove()
json.dump(out, open("results/diemq_check.json", "w"), indent=1)
print("WROTE results/diemq_check.json", flush=True)
