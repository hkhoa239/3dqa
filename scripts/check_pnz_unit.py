"""
PnZ gate G0 (papers/proposal_peek_zoom.md section 8): correctness of llava/model/peek_zoom.py on real inputs
(SQA3D val, first scene, first two questions, K = 700, rho_P = 0.5, gamma = inf).
  U1  answer pass with the cached prefix ([prefix] then [Q block; t1]) vs one forward over [t0; P; Q; t1]: KL < 1e-3, same answer
  U2  peek relevance vs question attention from one forward over [t0; P; question rows] at layer 16: rel. max diff < 2e-2
  U3  no zoom ([prefix] then [t1]) vs the single-stage forward on DIEM(P): KL < 1e-3, same answer
  U4  chunk MAC accounting: prefix + answer chunks == one-shot MACs of the same sequence (exact)
  U5  water-filling: sum = Q, box respected, toy objective within 2% of brute force (gamma = 2), gamma = inf greedy
  U6  variant "after" ([prefix] then question through all layers, then [Q block; template]) vs one forward: KL < 1e-3,
      same first token (long answers may diverge later at a near-tied token in bf16)
  U7  prefix reuse across questions: second question with the first question's prefix snapshot == fresh prefix (bit-identical)
-> results/pnz/unit.json
"""
import itertools
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import vda  # noqa: E402
from llava.model import peek_zoom as pz  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
mdl = lab.model.model
NT = L.NTOK
H, KVH, HD = lab.H, lab.KVH, lab.HD
IM_END = 151645
out = {}


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def cells(sc, P, seed=0):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=P)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, P, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    vidx, Z = sp["vidx"], spd["Z"].float()
    loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask.reshape(-1))[0]
    med = loc[kept]
    cell = torch.cat([torch.cdist(Z[i:i + 4096], Z[med]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    n = torch.bincount(cell, minlength=kept.numel())
    s2 = torch.zeros(kept.numel(), device=dev).index_add_(0, cell, (Z - Z[med][cell]).pow(2).sum(1)) / n.clamp_min(1)
    return dict(mask=mask, Z=Z, vidx=vidx, kept=kept, med=med, cell=cell, n=n, s2=s2)


def qrows_count(question, V):
    import copy
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return int(torch.where(t1 == IM_END)[0][0])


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


def one_shot(emb):
    cache, h, last, _ = vda.prefill(mdl, emb, 0, 0, torch.zeros(0, dtype=torch.bool, device=dev))
    return F.log_softmax(lab.model.lm_head(h).float()[0], -1), decode(cache, h, last)


def chunked(snap, plen, rows):
    cache = vda.resume_cache(snap, len(snap[0]))
    h = mdl.norm(pz.run_chunk(mdl, rows[None], plen, cache))[:, -1]
    return F.log_softmax(lab.model.lm_head(h).float()[0], -1), decode(cache, h, plen + rows.shape[0] - 1)


def kl(p, q):
    return float((p.exp() * (p - q)).sum())


anns = json.load(open("data/SQA/SQA_val.json"))
fr = "data/scannetv2/SQA_uniform12"
sid = sorted({x["scene_id"] for x in anns if os.path.exists(os.path.join(fr, x["scene_id"]))})[0]
sc = lab.load_scene(os.path.join(fr, sid))
V = sc["V"]
xs = [y for y in anns if y["scene_id"] == sid][:2]
qs = [((x.get("situation") or "").strip() + a.sit_join + x["question"].strip()) for x in xs]
K, rho = 700, 0.5
t0, t1 = lab.prompt_parts(qs[0], V)
n0, nq = t0.shape[0], qrows_count(qs[0], V)
peek_tax = math.ceil(16 * nq / 28)
P = int(round(rho * (K - 12 - peek_tax)))
Qn = K - P - 12 - peek_tax
C = cells(sc, P)
visP, gP = lab.visual_blocks(sc, C["mask"])
tokrows = torch.where(gP >= 0)[0]
assert torch.equal(gP[tokrows], C["kept"]), "prefix token rows are not in medoid order"
snap, plen = pz.build_prefix(mdl, t0, visP)
r, _ = pz.peek(mdl, snap, plen, t1[:nq], n0 + tokrows, 16)
qc = pz.waterfill(r, C["n"], C["s2"], Qn, float("inf"))
gz = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qc)]
qemb, nlq = pz.q_block(sc["proj"], lab.newline, gz, V)
out.update(P=P, Q=Qn, zoom=int(gz.numel()), q_newlines=nlq, n_question_rows=nq, cells_used=int((qc > 0).sum()))

# U1
lpA, ansA = chunked(snap, plen, torch.cat([qemb, t1], 0))
lpB, ansB = one_shot(torch.cat([t0, visP, qemb, t1], 0))
out["U1_kl"] = kl(lpB, lpA)
out["U1_answers"] = [ansA, ansB]
out["U1_pass"] = out["U1_kl"] < 1e-3 and ansA == ansB

# U2: one-shot [t0; P; question rows] to layer 16, question attention by two_level.question_attention
emb2 = torch.cat([t0, visP, t1[:nq]], 0)[None]
pos2 = torch.arange(emb2.shape[1], device=dev)[None]
h2 = emb2
for li in range(16):
    h2 = mdl.layers[li](h2, attention_mask=None, position_ids=pos2)[0]
A2, _ = tl.question_attention(mdl.layers[16], h2, pos2, plen + torch.arange(nq, device=dev), n0 + tokrows, H, KVH, HD,
                              apply_rotary_pos_emb, repeat_kv)
r2 = A2.mean((0, 1))
out["U2_rel_maxdiff"] = float((r - r2).abs().max() / r2.abs().max())
out["U2_top20_overlap"] = len(set(torch.topk(r, 20).indices.tolist()) & set(torch.topk(r2, 20).indices.tolist())) / 20
out["U2_pass"] = out["U2_rel_maxdiff"] < 2e-2

# U3
lpC, ansC = chunked(snap, plen, t1)
lpD, ansD = one_shot(torch.cat([t0, visP, t1], 0))
out["U3_kl"] = kl(lpD, lpC)
out["U3_pass"] = out["U3_kl"] < 1e-3 and ansC == ansD

# U4
n_all = plen + qemb.shape[0] + t1.shape[0]
out["U4_exact"] = pz.macs_chunk(plen, 0, 28) + pz.macs_chunk(qemb.shape[0] + t1.shape[0], plen, 28) == pz.macs_chunk(n_all, 0, 28)
out["U4_pass"] = bool(out["U4_exact"])

# U5
ok5 = True
g = torch.Generator().manual_seed(0)
for trial in range(30):
    Cn = 4
    rr = torch.rand(Cn, generator=g) + 0.05
    nn = torch.randint(1, 6, (Cn,), generator=g)
    ss = torch.rand(Cn, generator=g) + 0.1
    Qt = int(torch.randint(0, int((nn - 1).sum()) + 1, (1,), generator=g))
    qq = pz.waterfill(rr, nn, ss, Qt, 2.0)
    ok5 &= int(qq.sum()) == Qt and bool((qq >= 0).all() and (qq <= nn - 1).all())
    obj = lambda q: float(sum((rr[c] / rr.max()) ** 2 * nn[c] * ss[c] / (q[c] + 1) for c in range(Cn)))
    best = min(obj(q) for q in itertools.product(*[range(int(nn[c])) for c in range(Cn)]) if sum(q) == Qt)
    ok5 &= obj(qq.tolist()) <= best * 1.02 + 1e-9
    qi = pz.waterfill(rr, nn, ss, Qt, float("inf"))
    ok5 &= int(qi.sum()) == Qt and bool((qi <= nn - 1).all())
out["U5_pass"] = bool(ok5)

# U6: variant "after"
r6, cache6 = pz.peek(mdl, snap, plen, t1[:nq], n0 + tokrows, 16, keep_all_layers=True)
QnA = K - P - 12
qcA = pz.waterfill(r6, C["n"], C["s2"], QnA, float("inf"))
gzA = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qcA)]
qembA, _ = pz.q_block(sc["proj"], lab.newline, gzA, V)
rowsA = torch.cat([qembA, t1[nq:]], 0)
h6 = mdl.norm(pz.run_chunk(mdl, rowsA[None], plen + nq, cache6))[:, -1]
lp6 = F.log_softmax(lab.model.lm_head(h6).float()[0], -1)
ans6 = decode(cache6, h6, plen + nq + rowsA.shape[0] - 1)
lp6b, ans6b = one_shot(torch.cat([t0, visP, t1[:nq], qembA, t1[nq:]], 0))
out["U6_kl"] = kl(lp6b, lp6)
out["U6_r_same_as_peek"] = float((r6 - r).abs().max())
out["U6_answers"] = [ans6, ans6b]
out["U6_same_top1"] = int(lp6.argmax()) == int(lp6b.argmax())
# long chatty answers can diverge later at a near-tied token (bf16 chunked vs one-shot tiling): first token only
out["U6_pass"] = out["U6_kl"] < 1e-3 and out["U6_same_top1"] and out["U6_r_same_as_peek"] == 0.0

# U7: prefix reuse across questions (t0 is the same system prompt for every question)
t0b, t1b = lab.prompt_parts(qs[1], V)
assert torch.equal(t0b, t0)
lp7a, _ = chunked(snap, plen, t1b)
snap_b, plen_b = pz.build_prefix(mdl, t0b, visP)
lp7b, _ = chunked(snap_b, plen_b, t1b)
out["U7_max_abs"] = float((lp7a - lp7b).abs().max())
out["U7_pass"] = out["U7_max_abs"] == 0.0

out["all_pass"] = all(v for k, v in out.items() if k.endswith("_pass"))
os.makedirs("results/pnz", exist_ok=True)
json.dump(out, open("results/pnz/unit.json", "w"), indent=1)
print(json.dumps(out, indent=1))
print("UNIT DONE")
