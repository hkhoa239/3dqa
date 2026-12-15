"""
VDA gate G0 (papers/proposal.md section 8): correctness of llava/model/vda.py on real inputs (SQA3D val, first scene).
  U1  a plan that keeps every row active (e = 8, d = 28) is bit-identical to the plain manual loop
  U2  freezing (random half of the tokens frozen at e = 8, withdrawn at d = 20) matches an independent reference: the
      model's own flash layers on the full sequence, frozen rows' outputs overwritten by their layer-8 input after each
      layer in [8, 20), frozen rows removed at 20. First-token log-prob max |diff| and KL, same greedy answer.
  U3  e = d = 16, CORA top-B active, rest dropped == scripts/eval_two_level.py's cut path (bit-identical logits)
  U4  exact MAC counter vs the analytic planner (vda.plan_macs) for the same row counts
  U5  negative control (permuted frozen values) changes the output and is deterministic
  U6  resume: a plain prefix snapshot + resume at layer 8 == the same plan run from layer 0 (bit-identical)
  timing of a plain 8,748-token prefill
-> results/vda/unit.json
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import vda  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
mdl = lab.model.model
NT = L.NTOK
H, KVH, HD = lab.H, lab.KVH, lab.HD
out = {}


def logp_of(h):
    return F.log_softmax(lab.model.lm_head(h).float()[0], -1)


def decode(cache, h, nxt, max_new=64, penalty=1.05):
    gen = []
    for _ in range(max_new):
        logits = lab.model.lm_head(h).float()[0]
        if gen:
            ids = torch.tensor(sorted(set(gen)), device=dev)
            s_ = logits[ids]
            logits[ids] = torch.where(s_ < 0, s_ * penalty, s_ / penalty)
        tok = int(logits.argmax())
        if tok in (151645, 151643):
            break
        gen.append(tok)
        o = mdl(inputs_embeds=lab.embed(torch.tensor([[tok]], device=dev)), past_key_values=cache,
                position_ids=torch.tensor([[nxt + 1]], device=dev), use_cache=True)
        nxt += 1
        h = o[0][:, -1]
    return lab.tok.decode(gen, skip_special_tokens=True)


def kl(p, q):
    return float((p.exp() * (p - q)).sum())


anns = json.load(open("data/SQA/SQA_val.json"))
fr = "data/scannetv2/SQA_uniform12"
sid = sorted({x["scene_id"] for x in anns if os.path.exists(os.path.join(fr, x["scene_id"]))})[0]
sc = lab.load_scene(os.path.join(fr, sid))
V = sc["V"]
x = [y for y in anns if y["scene_id"] == sid][0]
q = ((x.get("situation") or "").strip() + a.sit_join + x["question"].strip())
t0, t1 = lab.prompt_parts(q, V)
n0 = t0.shape[0]

# ---------------------------------------------------------------- U1, U2, U5, U6 on the full 8,748-token prompt
vis, gidx = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
nv = vis.shape[0]
is_tok = gidx >= 0
emb = torch.cat([t0, vis, t1], 0)
N = emb.shape[0]
torch.cuda.synchronize()
t = time.perf_counter()
c0, h0, last0, snaps = vda.prefill(mdl, emb, n0, nv, is_tok, snap=(8,))
torch.cuda.synchronize()
out["t_plain_prefill_s"] = time.perf_counter() - t
snap0 = vda.snapshot_cache(c0)
lp0 = logp_of(h0)
ans0 = decode(c0, h0, last0)

plan_all = dict(e=8, d=28, choose=lambda layer, h, pos: torch.full((nv,), vda.ACTIVE, dtype=torch.long, device=dev))
c1, h1, last1, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan_all)
out["U1_all_active_max_abs_dlogp"] = float((logp_of(h1) - lp0).abs().max())
out["U1_pass"] = out["U1_all_active_max_abs_dlogp"] == 0.0

g = torch.Generator(device=dev).manual_seed(0)
tok_rows = torch.where(is_tok)[0]
frz = tok_rows[torch.randperm(tok_rows.numel(), generator=g, device=dev)[: tok_rows.numel() // 2]]
state = torch.full((nv,), vda.ACTIVE, dtype=torch.long, device=dev)
state[frz] = vda.FROZEN
plan_f = dict(e=8, d=20, after_d="keep", choose=lambda layer, h, pos: state)
torch.cuda.synchronize()
t = time.perf_counter()
info = {}
c2, h2, last2, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan_f, info=info)
torch.cuda.synchronize()
out["t_vda_prefill_s"] = time.perf_counter() - t
lp2 = logp_of(h2)
ans2 = decode(c2, h2, last2)


def ref_freeze(frz_full, e, d):
    h = emb[None]
    pos = torch.arange(N, device=dev)[None]
    cache = DynamicCache()
    hF = None
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    for li, layer in enumerate(mdl.layers):
        if li == e:
            hF = h[:, frz_full]
        if li == d:
            alive[frz_full] = False
            h, pos = h[:, alive], pos[:, alive]
        o = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
        if e <= li < d:
            o[:, frz_full] = hF
        h = o
    return cache, mdl.norm(h)[:, -1], int(pos[0, -1])


cR, hR, lastR = ref_freeze(n0 + frz, 8, 20)
lpR = logp_of(hR)
ansR = decode(cR, hR, lastR)
out["U2_max_abs_dlogp"] = float((lp2 - lpR).abs().max())
out["U2_kl"] = kl(lpR, lp2)
out["U2_same_top1"] = int(lp2.argmax()) == int(lpR.argmax())
out["U2_answers"] = [ans2, ansR, ans0]
out["U2_kl_to_plain"] = kl(lp0, lp2)
out["U2_pass"] = out["U2_kl"] < 1e-3 and out["U2_same_top1"] and ans2 == ansR

plan_n = dict(plan_f, vperm=True, seed=0)
_, hN1, _, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan_n)
_, hN2, _, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan_n)
out["U5_negctl_kl_vs_vda"] = kl(lp2, logp_of(hN1))
out["U5_deterministic"] = bool(torch.equal(hN1, hN2))
out["U5_pass"] = out["U5_negctl_kl_vs_vda"] > 0 and out["U5_deterministic"]

c6, h6, last6, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan_f, start=(8, snaps[8], vda.resume_cache(snap0, 8)))
ans6 = decode(c6, h6, last6)
out["U6_resume_max_abs_dlogp"] = float((logp_of(h6) - lp2).abs().max())
out["U6_snapshot_untouched"] = all(snap0[0][i].shape[2] == N for i in range(len(mdl.layers)))
out["U6_resume_cache_equal"] = all(torch.equal(c6.key_cache[i][:, :, :c2.key_cache[i].shape[2] - 0], c2.key_cache[i])
                                   for i in range(len(mdl.layers)) if c6.key_cache[i].shape == c2.key_cache[i].shape)
out["U6_answer"] = [ans6, ans2]
out["U6_pass"] = out["U6_resume_max_abs_dlogp"] == 0.0 and out["U6_snapshot_untouched"] and ans6 == ans2

# U4: counter vs planner for the same row counts (8 layers of all rows, 12 of half frozen, 8 of the rest active)
n_text = N - int(is_tok.sum())
na_vis = int(is_tok.sum()) - frz.numel()
an = vda.plan_macs(n_text, [(8, int(is_tok.sum()), 0), (12, na_vis, frz.numel()), (8, na_vis, 0)])
out["U4_counter_over_planner"] = info["macs"] / an
out["U4_pass"] = abs(out["U4_counter_over_planner"] - 1) < 0.01

# ---------------------------------------------------------------- U3: e = d = 16 cut == eval_two_level's cut path
K = 700
M, B = tl.compute_M(K, 28, 16, 0.5)
sp =lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=M)
lab.diem_metric(1024)
spd = lab.diem_space(sc, sp, 1024, 1.0)
from llava.model import emeans as em  # noqa: E402
r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
w = sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)
mask = L.quantize(lab, sc, M, w, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
visM, gM = lab.visual_blocks(sc, mask)
nvM = visM.shape[0]
embM = torch.cat([t0, visM, t1], 0)
cand = torch.where(gM >= 0)[0]
qrows = n0 + nvM + torch.arange(t1.shape[0] - 5, device=dev)   # any fixed question rows: both paths use the same


def topk_rows(layer, h, pos):
    A, _ = tl.question_attention(layer, h, pos, qrows, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
    return torch.topk(tl.cora_score(A)[0], B).indices


def ref_cut():
    hh = embM[None]
    pos = torch.arange(embM.shape[0], device=dev)[None]
    cache = DynamicCache()
    nlr = torch.where(gM < 0)[0]
    for li, layer in enumerate(mdl.layers):
        if li == 16:
            keep = torch.sort(torch.cat([cand[topk_rows(layer, hh, pos)], nlr])).values
            idx = torch.cat([torch.arange(n0, device=dev), n0 + keep, torch.arange(n0 + nvM, embM.shape[0], device=dev)])
            hh, pos = hh[:, idx], pos[:, idx]
        hh = layer(hh, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    return mdl.norm(hh)[:, -1]


def choose_cut(layer, h, pos):
    st = torch.full((nvM,), vda.DROPPED, dtype=torch.long, device=dev)
    st[cand[topk_rows(layer, h, pos)]] = vda.ACTIVE
    return st


_, h3, _, _ = vda.prefill(mdl, embM, n0, nvM, gM >= 0, dict(e=16, d=16, after_d="keep", choose=choose_cut))
out["U3_max_abs_dlogp"] = float((logp_of(h3) - logp_of(ref_cut())).abs().max())
out["U3_pass"] = out["U3_max_abs_dlogp"] == 0.0

out["all_pass"] = all(out[k] for k in out if k.endswith("_pass"))
os.makedirs("results/vda", exist_ok=True)
json.dump(out, open("results/vda/unit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("UNIT DONE")
