"""
[DIEM] Correctness checks before the SQA3D run (docs/diem_results.md §3). No QA labels are used.

 1  M_K, M_V, M symmetric PSD                      6  no decoder layer runs before selection
 2  factorized distance == Mahalanobis (M_r)        7  selection independent of the question
 3  Prop. 1 (expected logit distortion), exact      8  determinism under the same seed
    expectation over the whole vocabulary            9  existing EMQ variants unchanged with DIEM off
 4  grouped-query head map == HF repeat_kv         10  NaN/Inf, zero variance, memory
 5  exactly K distinct original tokens

usage: python scripts/check_diem.py [--scenes 3]
"""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
n_sc = int(sys.argv[sys.argv.index("--scenes") + 1]) if "--scenes" in sys.argv else 3
sys.argv = ["emq_lab.py", "--dataset", "sqa", "--json_path", "data/SQA/SQA_test.json", "--settle_s", "0",
            "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import diem as dm  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import repeat_kv  # noqa: E402

torch.set_grad_enabled(False)   # verification only: no autograd graphs (parameters require grad)

R = "wem:pool=full:fill=1:rel=none"
out = {}
a = L.parse()
lab = L.Lab(a)
dev = lab.dev

# ---- decoder-call counter (item 6): pre-hooks on every decoder layer and on the decoder itself
calls = {"n": 0}
lm = lab.model.get_model()
hooks = [layer.register_forward_pre_hook(lambda *x, **k: calls.__setitem__("n", calls["n"] + 1))
         for layer in lm.layers]
hooks.append(lm.register_forward_pre_hook(lambda *x, **k: calls.__setitem__("n", calls["n"] + 1)))

# ---- 1. metric, PSD, symmetry
torch.cuda.reset_peak_memory_stats()
met = dm.build_metric(lab.model, len(lab.tok), rank=128, device=dev, keep_full=True)
H, G, d, dh = met["H"], met["G"], met["d"], met["dh"]
eK = torch.linalg.eigvalsh(met["MK"])
eV = torch.linalg.eigvalsh(met["MV"])
eM = met["eig"].double()
asym = []
TQ = (lm.layers[0].self_attn.q_proj.weight.double() @ met["CE"])
for h in range(H):
    sl = slice(h * dh, (h + 1) * dh)
    c = TQ[sl] @ lm.layers[0].self_attn.q_proj.weight.double()[sl].T
    asym.append(float((c - c.T).norm() / c.norm()))
del TQ, c
torch.cuda.empty_cache()
out["1_psd"] = dict(
    minmax_eig_MK=[float(eK.min()), float(eK.max())], minmax_eig_MV=[float(eV.min()), float(eV.max())],
    minmax_eig_M=[float(eM.min()), float(eM.max())],
    rel_min_eig=dict(MK=float(eK.min() / eK.max()), MV=float(eV.min() / eV.max()), M=float(eM.min() / eM.max())),
    trace_M=float(torch.trace(met["M"])), trK_raw=met["trK"], trV_raw=met["trV"],
    max_rel_asym_raw_CQ=max(asym), energy_rank128=met["energy"], lambda_129=met["lam_r1"],
    lambda_1=float(eM[0]), lambda_128=float(eM[127]), t_build_s=met["t_build"], peak_gb_build=met["peak_gb"],
    vocab_rows=met["vocab_rows"], H=H, G=G, d=d, dh=dh, eps=met["eps"],
    passed=bool(eK.min() > -1e-9 * eK.max() and eV.min() > -1e-9 * eV.max() and eM.min() > -1e-9 * eM.max()))
print("1", out["1_psd"], flush=True)
calls_after_build = calls["n"]

# ---- 4. grouped-query map vs HF repeat_kv
kt = torch.arange(G, dtype=torch.float32, device=dev).view(1, G, 1, 1).expand(1, G, 1, dh).contiguous()
rk = repeat_kv(kt, H // G)[0, :, 0, 0]
hf_map = [int(x) for x in rk.tolist()]
out["4_gqa"] = dict(hf_map=hf_map, ours=[dm.kv_group(h, H, G) for h in range(H)],
                    passed=hf_map == [dm.kv_group(h, H, G) for h in range(H)])
print("4", out["4_gqa"]["passed"], flush=True)

# ---- scenes
anns = json.load(open("data/SQA/SQA_test.json"))
order, seen = [], set()
for x in anns:
    if x["scene_id"] not in seen:
        seen.add(x["scene_id"])
        order.append(x["scene_id"])
scenes = order[:n_sc]
at = lm.layers[0].self_attn
Wq32 = at.q_proj.weight.double()
bq32 = at.q_proj.bias.double()
Wk32 = at.k_proj.weight.double()
bk32 = at.k_proj.bias.double()
E = lm.embed_tokens.weight
U_full = None
ev_full, U_full = torch.linalg.eigh(met["M"])
ev_full, U_full = ev_full.flip(0), U_full.flip(1)
Mr = (U_full[:, :128] * ev_full[:128].clamp_min(0)) @ U_full[:, :128].T
del U_full
met.pop("CE")
torch.cuda.empty_cache()

res2, res3, res5, res7, res8, res9, res10 = [], [], [], [], [], [], []
gen = torch.Generator(device="cpu").manual_seed(0)
for si, sid in enumerate(scenes):
    sc = lab.load_scene(os.path.join("data/scannetv2/SQA_uniform12", sid))
    calls0 = calls["n"]
    # timed DIEM projection for this scene (item 10 + cost)
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=1225)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    spd = lab.diem_space(sc, sp, 128, 1.0)
    torch.cuda.synchronize()
    t_proj = time.perf_counter() - t0
    x = sc["proj"].reshape(-1, sc["proj"].shape[-1])[sp["vidx"]]
    u = dm.rmsnorm(x, met["norm_w"], met["eps"]).double()
    f = dm.decoder_features(x, lab.diem_metric(128))
    n = u.shape[0]
    # ---- 2. factorized vs Mahalanobis, Prop. 4 bound
    I = torch.randint(0, n, (500,), generator=gen).to(dev)
    J = torch.randint(0, n, (500,), generator=gen).to(dev)
    D = u[I] - u[J]
    fac = ((f[I] - f[J]).double() ** 2).sum(1)
    mr = ((D @ Mr) * D).sum(1)
    mf = ((D @ met["M"]) * D).sum(1)
    gap = mf - mr
    bound = ev_full[128] * (D ** 2).sum(1)
    res2.append(dict(max_rel_err_fac_vs_Mr=float(((fac - mr).abs() / mr.clamp_min(1e-30)).max()),
                     min_gap=float(gap.min()), max_gap_over_bound=float((gap / bound.clamp_min(1e-30)).max()),
                     mean_captured=float((mr / mf).mean())))
    # ---- 3. Prop. 1: exact expectation over the whole vocabulary, via the nn.Linear path + repeat_kv
    T = met["vocab_rows"]
    pairs = [(int(I[k]), int(J[k])) for k in range(4)]
    ui = torch.stack([u[i] for i, _ in pairs] + [u[j] for _, j in pairs])          # (8, d)
    k_all = (ui @ Wk32.T + bk32).view(8, G, dh).transpose(0, 1)                    # (G, 8, dh), biases included
    k_rep = repeat_kv(k_all[None], H // G)[0]                                       # (H, 8, dh)
    acc = torch.zeros(4, dtype=torch.float64, device=dev)
    for s in range(0, T, 2048):
        e = dm.rmsnorm(E[s:min(T, s + 2048)], met["norm_w"], met["eps"]).double()
        q = (e @ Wq32.T + bq32).view(-1, H, dh).transpose(0, 1)                    # (H, t, dh)
        lg = torch.einsum("htd,hkd->htk", q, k_rep) / math.sqrt(dh)                # (H, t, 8)
        dl = lg[:, :, :4] - lg[:, :, 4:]
        acc += (dl ** 2).sum((0, 1))
    emp = acc / (T * H)
    Dp = ui[:4] - ui[4:]
    pred = ((Dp @ met["MK"]) * Dp).sum(1)
    res3.append(dict(rel_err=[float(x) for x in ((emp - pred).abs() / pred).tolist()]))
    # wrong head map (h % G) for contrast
    if si == 0:
        CQ = met["CQ"]
        MKw = torch.zeros(d, d, dtype=torch.float64, device=dev)
        for g in range(G):
            sl = slice(g * dh, (g + 1) * dh)
            Ag = sum(CQ[h] for h in range(H) if h % G == g)
            MKw += Wk32[sl].T @ Ag @ Wk32[sl]
        MKw /= H * dh
        predw = ((Dp @ MKw) * Dp).sum(1)
        out["3_wrong_map_rel_err"] = [float(x) for x in ((emp - predw).abs() / predw).tolist()]
    # ---- 5/7/8: selection at both budgets, twice (as for two different questions of the scene)
    for K in (1225, 3499):
        spK = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=K)
        spdK = lab.diem_space(sc, spK, 128, 1.0)
        w = spK["wcov"] * (a.floor + 1.0) ** a.gamma                                 # rel=none weights
        masks = []
        for rep in range(2):
            m, feat, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=spdK, seed=0)
            masks.append(m.clone())
        vis, gidx = lab.visual_blocks(sc, masks[0], feat)
        keep = gidx >= 0
        ref = sc["proj"].reshape(-1, sc["proj"].shape[-1])[gidx[keep]]
        res5.append(dict(K=K, kept=int(masks[0].sum()), distinct=int(torch.unique(gidx[keep]).numel()),
                         feat_is_none=feat is None, emitted_equal_original=bool(torch.equal(vis[keep], ref))))
        res8.append(dict(K=K, identical_repeat=bool(torch.equal(masks[0], masks[1])),
                         overlap=float((masks[0] & masks[1]).sum() / K)))
        # base EMQ (DIEM off): two repeats, and against DIEM
        mb = [L.quantize(lab, sc, K, w, emit="medoid", space=spK, seed=0)[0] for _ in range(2)]
        res9.append(dict(K=K, base_identical_repeat=bool(torch.equal(mb[0], mb[1])),
                         base_vs_diem_overlap=float((mb[0] & masks[0]).sum() / K)))
    res7.append(dict(scene=sid, calls_during_selection=calls["n"] - calls0))
    res10.append(dict(scene=sid, n_valid=n, finite_f=bool(torch.isfinite(f).all()),
                      finite_Z=bool(torch.isfinite(spd["Z"]).all()), sigma_D=spd["diem_sD"],
                      geo_block_equals_emq=bool(torch.allclose(spd["Z"][:, :3], sp["Z"][:, :3], atol=1e-6)),
                      t_proj_ms=round(t_proj * 1000, 2)))
    print(sid, res2[-1], res3[-1], res5[-2:], res8[-2:], res9[-2:], res10[-1], flush=True)

out["2_factorized"] = res2
out["3_prop1"] = res3
out["5_exact_K"] = res5
out["6_no_llm"] = dict(calls_during_metric_build=calls_after_build, per_scene=res7)
out["8_determinism"] = res8
out["9_base_emq"] = res9
out["10_numerics"] = res10
# sanity: the hooks do fire when the LLM actually runs
c0 = calls["n"]
q0 = [x for x in anns if x["scene_id"] == scenes[-1]][0]
t0_, t1_ = lab.prompt_parts(q0["question"] if "question" in q0 else q0["situation"], sc["V"])
vis_all, _ = lab.visual_blocks(sc, torch.ones(sc["V"], L.NTOK, dtype=torch.bool, device=dev))
lab.answer_fresh(t0_, vis_all[:100], t1_, max_new=2)
out["6_no_llm"]["hook_fires_on_llm_run"] = calls["n"] - c0
for hk in hooks:
    hk.remove()
out["peak_gb_total"] = torch.cuda.max_memory_allocated() / 2 ** 30
os.makedirs("results", exist_ok=True)
json.dump(out, open("results/diem_check.json", "w"), indent=1)
print("WROTE results/diem_check.json", flush=True)
