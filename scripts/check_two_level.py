"""
[Two-level track, label-free check] (user-approved 2026-12-03; math: docs/two_level_math.md)
Does a level-2 cut by the truncated transport objective J_tau inside the LLM move the pruned model closer to the
full-token model than (a) the single-stage DIEM selection and (b) CORA's top-B cut (question-aware) or a random cut
(question-free), at the same LLM compute?

Data: no test splits. SQA3D val and the ScanQA dev split (ScanQA-train scenes), 15 scenes x <= 20 questions each.
Budgets: the two lowest of CORA's for each dataset: SQA3D 4 / 8% (K = 350, 700), ScanQA 4.5 / 9% (K = 394, 787).

Configs (all at the LLM compute of K tokens through 28 layers, CORA Eq. 1, r = 1/2):
  full             all 8,748 tokens (reference)
  single           DIEM, K tokens in every layer (the report's method, seed 0)
  L{ell}:topk      DIEM M tokens; before layer ell, CORA's top-B by its layer-ell score (question-aware)
  L{ell}:rand      ... a random B (question-free baseline, CORA's "Stage 3 random")
  L{ell}:jq{c}     ... J_tau cut, beta = 1 (mass x question attention), init = CORA's top-B, tau = c x NN scale
  L{ell}:jf{c}     ... J_tau cut, beta = 0 (question-free), init = top-B by level-1 mass
  ell in {8, 16}, c in {1, 4, inf}
Metrics per config: KL(full || config) of the first answer token, first-token agreement, generated-answer agreement with
the full model, words, chatty rate, EM against the dev references.

Pre-declared rule (means over the 4 split x budget cells):
  question-aware: the jq config (over c and ell) with the lowest mean KL passes if its mean KL is below both single's
    and L{same ell}:topk's, its mean answer agreement is >= both, and its KL is below topk's in >= 3 of 4 cells.
  question-free:  the jf config with the lowest mean KL passes if its mean KL is below both single's and
    L{same ell}:rand's, its mean answer agreement is >= both, and its KL is below single's in >= 3 of 4 cells.
Pre-check (aborts on failure): the manual layer loop without a cut reproduces the model's own forward (first-token
logits within bf16 noise, identical answers) and a "cut" that keeps all M candidates equals no cut.
-> results/two_level/phase1.json, results/two_level/phase1_summary.json

Round 2 (TL_SOLVER=greedy TL_TAG=phase2; declared after round 1's first scene showed the Lloyd solver keeps 93-99% of
its initial set, so round 1 mostly tests its initializations): the J_tau cut is solved by greedy facility location
from the empty set (two_level.fl_greedy_select; G >= (1 - 1/e) max G). Question-aware (gq{c}): the output is replaced
by CORA's top-B whenever that has lower J_tau. Question-free (gf{c}): no initial set. Same data, budgets, other configs
and the same pre-declared rule with gq / gf in place of jq / jf.
-> results/two_level/phase2.json, results/two_level/phase2_summary.json
"""
import json
import math
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import copy  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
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
NT = L.NTOK
NL = len(lab.model.model.layers)
H, KVH, HD = lab.H, lab.KVH, lab.HD
OUT = "results/two_level"
SOLVER = os.environ.get("TL_SOLVER", "lloyd")      # lloyd: round 1 (jtau_select); greedy: round 2 (fl_greedy_select)
TAG = os.environ.get("TL_TAG", "phase1")
PQ, PF = ("gq", "gf") if SOLVER == "greedy" else ("jq", "jf")
os.makedirs(OUT, exist_ok=True)
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (350, 700)),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (394, 787))]
ELLS = (8, 16)
CS = (1.0, 4.0, float("inf"))
IM_END = 151645


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


def norm_ans(s):
    return " ".join(s.lower().strip().rstrip(".").split())


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def level1(sc, K):
    """DIEM (report's seed version, seed 0) at budget K -> mask (V, NT), transported mass and 3D point per global token"""
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    w = weights(sp)
    mask = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
    vidx, Z = sp["vidx"], spd["Z"]
    loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask.reshape(-1))[0]
    kl_ = loc[kept]
    assert bool((kl_ >= 0).all())
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[kl_]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    m = torch.zeros(kept.numel(), device=dev).index_add_(0, near, w.float())
    mass = torch.zeros(sc["V"] * NT, device=dev)
    mass[kept] = m
    P = torch.zeros(sc["V"] * NT, 3, device=dev)
    P[vidx] = sp["p"].float()
    return mask, mass, P


def question_rows(question, V, n0, nv):
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    end = int(torch.where(t1 == IM_END)[0][0])
    return n0 + nv + torch.arange(end, device=dev)


def prefill(emb, n0, nv, ell=None, selector=None):
    """manual pass over the decoder layers (flash attention, causal); before layer ell, selector(layer, h, pos) returns
    the visual-block rows to keep; layers < ell keep all rows in their KV cache"""
    mdl = lab.model.model
    N = emb.shape[0]
    h = emb[None]
    pos = torch.arange(N, device=dev)[None]
    cache = DynamicCache()
    for li, layer in enumerate(mdl.layers):
        if selector is not None and li == ell:
            keep = selector(layer, h, pos)
            idx = torch.cat([torch.arange(n0, device=dev), n0 + keep, torch.arange(n0 + nv, N, device=dev)])
            h, pos = h[:, idx], pos[:, idx]
        h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    h = mdl.norm(h)
    return cache, h[:, -1], int(pos[0, -1])


def decode(cache, h, nxt, max_new=128, penalty=1.05):
    """greedy decode as Lab._greedy (repetition penalty on generated tokens, stop at <|im_end|> / <|endoftext|>)"""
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
        e = lab.embed(torch.tensor([[tok]], device=dev))
        out = lab.model.model(inputs_embeds=e, past_key_values=cache, position_ids=torch.tensor([[nxt + 1]], device=dev),
                              use_cache=True)
        nxt += 1
        h = out[0][:, -1]
    return lab.tok.decode(gen, skip_special_tokens=True)


def run(t0, vis, t1, ell=None, selector=None):
    emb = torch.cat([t0, vis, t1], 0)
    cache, h, last = prefill(emb, t0.shape[0], vis.shape[0], ell, selector)
    logp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    return logp, decode(cache, h, last)


def make_selector(kind, B, gidx, mass, P, qrows, n0, beta=0.0, c=1.0, seed=0, info=None):
    cand = torch.where(gidx >= 0)[0]            # visual-block rows that are tokens (not per-view newlines)
    nlr = torch.where(gidx < 0)[0]
    m_c = mass[gidx[cand]]
    P_c = P[gidx[cand]]

    def sel(layer, h, pos):
        t = time.perf_counter()
        if kind == "all":
            keep = torch.arange(cand.numel(), device=dev)
        elif kind == "rand":
            g = torch.Generator(device=dev).manual_seed(seed)
            keep = torch.randperm(cand.numel(), generator=g, device=dev)[:B]
        else:
            A, kv = tl.question_attention(layer, h, pos, qrows, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
            s, meanA = tl.cora_score(A)
            if kind == "topk":
                keep = torch.topk(s, B).indices
            else:
                Z = tl.joint_space(P_c, kv)
                rel = meanA / meanA.mean().clamp_min(1e-30)
                am = m_c.clamp_min(1e-12) * rel.pow(beta) if beta > 0 else m_c.clamp_min(1e-12)
                init = torch.topk(s, B).indices if beta > 0 else torch.topk(m_c, B).indices
                tau = float("inf") if math.isinf(c) else c * tl.nn_scale(Z, am)
                if SOLVER == "greedy":
                    # round 2: greedy facility location from the empty set; question-aware guarded by CORA's top-B
                    keep = tl.fl_greedy_select(Z, am, B, tau, guard=init if beta > 0 else None)
                else:
                    keep = tl.jtau_select(Z, am, B, init, tau)
                if info is not None:
                    info["overlap_init"] = len(set(keep.tolist()) & set(init.tolist())) / B
        rows = torch.sort(torch.cat([cand[keep], nlr])).values
        if info is not None:
            torch.cuda.synchronize()
            info["ms"] = 1000 * (time.perf_counter() - t)
        return rows

    return sel


# ------------------------------------------------------------------------------------------------ pre-check
def precheck():
    split, js, fr, budgets = SPLITS[0]
    anns = json.load(open(js))
    sid = sorted({x["scene_id"] for x in anns if os.path.exists(os.path.join(fr, x["scene_id"]))})[0]
    sc = lab.load_scene(os.path.join(fr, sid))
    V = sc["V"]
    qs = [x for x in anns if x["scene_id"] == sid][:5]
    M, B = tl.compute_M(budgets[1], NL, 16, 0.5)
    mask, mass, P = level1(sc, M)
    res = []
    for x in qs:
        sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
        q = (sit + a.sit_join + bare) if sit else bare
        t0, t1 = lab.prompt_parts(q, V)
        vis, gidx = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
        out = lab.model.model(inputs_embeds=torch.cat([t0, vis, t1], 0)[None], use_cache=False)
        ref = lab.model.lm_head(out[0][:, -1]).float()[0]
        ans_ref = lab.answer_fresh(t0, vis, t1)[0]
        cache, h, last = prefill(torch.cat([t0, vis, t1], 0), t0.shape[0], vis.shape[0])
        d_full = float((lab.model.lm_head(h).float()[0] - ref).abs().max())
        ans = decode(cache, h, last)
        visM, gM = lab.visual_blocks(sc, mask)
        qr = question_rows(q, V, t0.shape[0], visM.shape[0])
        lpM, ansM = run(t0, visM, t1)
        lpA, ansA = run(t0, visM, t1, 16, make_selector("all", M, gM, mass, P, qr, t0.shape[0]))
        res.append(dict(d_logit_full=d_full, same_answer_full=ans == ans_ref, d_logp_cut_all=float((lpM - lpA).abs().max()),
                        same_answer_cut_all=ansM == ansA, ans=ans, ans_ref=ans_ref))
        print("precheck", json.dumps(res[-1]), flush=True)
    okk = all(r["d_logit_full"] < 0.5 and r["same_answer_full"] and r["d_logp_cut_all"] < 1e-3 and r["same_answer_cut_all"] for r in res)
    json.dump(res, open(f"{OUT}/precheck.json", "w"), indent=1)
    return okk


if os.path.exists(f"{OUT}/precheck.json") and all(
        r["d_logit_full"] < 0.5 and r["same_answer_full"] and r["d_logp_cut_all"] < 1e-3 and r["same_answer_cut_all"]
        for r in json.load(open(f"{OUT}/precheck.json"))):
    print("PRECHECK PASS (from an earlier attempt)", flush=True)
else:
    assert precheck(), "pre-check failed: the manual layer loop does not reproduce the model (see results/two_level/precheck.json)"
    print("PRECHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------ main loop
# resume: phase1.json is written after each complete scene, so every scene in it is complete
recs = json.load(open(f"{OUT}/{TAG}.json")) if os.path.exists(f"{OUT}/{TAG}.json") else []
done = {(r["split"], r["scene"]) for r in recs}
for split, js, fr, budgets in SPLITS:
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 15)][:15]
    for sid in scenes:
        if (split, sid) in done:
            continue
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        L1 = {}
        for K in budgets:
            L1[("single", K)] = level1(sc, K)
            for ell in ELLS:
                M, B = tl.compute_M(K, NL, ell, 0.5)
                L1[(ell, K)] = level1(sc, M) + (M, B)
        for x in by[sid][:20]:
            sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
            q = (sit + a.sit_join + bare) if sit else bare
            gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
            gset = {norm_ans(g) for g in gts}
            t0, t1 = lab.prompt_parts(q, V)
            vis_full, _ = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
            lp_full, ans_full = run(t0, vis_full, t1)
            rec = dict(split=split, scene=sid, qid=str(x["question_id"]), full=dict(ans=ans_full, em=norm_ans(ans_full) in gset), K={})

            def score(lp, ans, extra=None):
                d = dict(kl=float((lp_full.exp() * (lp_full - lp)).sum()), top1=int(lp.argmax() == lp_full.argmax()),
                         agree=norm_ans(ans) == norm_ans(ans_full), words=len(ans.split()), chatty=chatty(ans),
                         em=norm_ans(ans) in gset, ans=ans)
                if extra:
                    d.update(extra)
                return d

            for K in budgets:
                res = {}
                mk, _, _ = L1[("single", K)]
                vis, _ = lab.visual_blocks(sc, mk)
                res["single"] = score(*run(t0, vis, t1))
                for ell in ELLS:
                    mk, mass, P, M, B = L1[(ell, K)]
                    vis, gidx = lab.visual_blocks(sc, mk)
                    qr = question_rows(q, V, t0.shape[0], vis.shape[0])
                    cfgs = [("topk", "topk", 0.0, 1.0), ("rand", "rand", 0.0, 1.0)]
                    for c in CS:
                        tag = "inf" if math.isinf(c) else f"{c:g}"
                        cfgs += [(f"{PQ}{tag}", "jt", 1.0, c), (f"{PF}{tag}", "jt", 0.0, c)]
                    for name, kind, beta, c in cfgs:
                        info = {}
                        selfn = make_selector(kind, B, gidx, mass, P, qr, t0.shape[0], beta=beta, c=c, seed=0, info=info)
                        res[f"L{ell}:{name}"] = score(*run(t0, vis, t1, ell, selfn), dict(M=M, B=B, **info))
                rec["K"][K] = res
            recs.append(rec)
        print(split, sid, len(by[sid][:20]), time.strftime("%H:%M"), flush=True)
        json.dump(recs, open(f"{OUT}/{TAG}.json", "w"))
json.dump(recs, open(f"{OUT}/{TAG}.json", "w"))

# ------------------------------------------------------------------------------------------------ summary + rule
cells = {}
for r in recs:
    for K, res in r["K"].items():
        for vn, e in res.items():
            cells.setdefault(f"{r['split']}@{K}", {}).setdefault(vn, []).append(e)
S = {c: {vn: dict(kl=st.mean(e["kl"] for e in v), top1=st.mean(e["top1"] for e in v), agree=st.mean(e["agree"] for e in v),
                   words=st.mean(e["words"] for e in v), chatty=100 * st.mean(e["chatty"] for e in v),
                   em=100 * st.mean(e["em"] for e in v), n=len(v)) for vn, v in d.items()} for c, d in cells.items()}
names = sorted({vn for d in S.values() for vn in d})
mean = {vn: {k: st.mean(S[c][vn][k] for c in S) for k in ("kl", "agree", "top1", "em", "chatty", "words")} for vn in names}
print("\n| config | mean KL | first-token agree | answer agree | EM (dev) | chatty % | words |\n|---|---|---|---|---|---|---|")
for vn in sorted(names, key=lambda v: mean[v]["kl"]):
    m = mean[vn]
    print(f"| {vn} | {m['kl']:.4f} | {m['top1']:.3f} | {m['agree']:.3f} | {m['em']:.1f} | {m['chatty']:.1f} | {m['words']:.2f} |")


def rule(prefix, base):
    cands = [vn for vn in names if vn.split(":")[-1].startswith(prefix)]
    best = min(cands, key=lambda v: mean[v]["kl"])
    ell = best.split(":")[0]
    ref = f"{ell}:{base}"
    wins = sum(S[c][best]["kl"] < S[c][ref if prefix == PQ else "single"]["kl"] for c in S)
    ok = (mean[best]["kl"] < mean["single"]["kl"] and mean[best]["kl"] < mean[ref]["kl"]
          and mean[best]["agree"] >= mean["single"]["agree"] and mean[best]["agree"] >= mean[ref]["agree"] and wins >= 3)
    return dict(best=best, ref=ref, kl=mean[best]["kl"], kl_single=mean["single"]["kl"], kl_ref=mean[ref]["kl"],
                agree=mean[best]["agree"], agree_single=mean["single"]["agree"], agree_ref=mean[ref]["agree"], cell_wins=wins, passed=ok)


R = dict(question_aware=rule(PQ, "topk"), question_free=rule(PF, "rand"))
json.dump(dict(cells=S, mean=mean, rule=R), open(f"{OUT}/{TAG}_summary.json", "w"), indent=1)
print("\nRULE", json.dumps(R, indent=1))
print("PHASE1 DONE")
