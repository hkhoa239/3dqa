"""
VDA gate G1 (papers/proposal.md section 8): mechanism and calibration on dev data, label-free KL to the full model plus
dev EM. Same splits, scenes and questions as the two-level phase 1 (results/two_level/phase1.json):
SQA3D val and the ScanQA dev split (ScanQA-train scenes), 15 scenes x <= 20 questions each.

Stage A (full 8,748-token prompt; one plain reference pass per question, variants resume from its snapshots):
  wd{d}        withdraw every visual token at layer d (VTW), d in {12, 16, 20, 24}
  fz{e}-{d}    freeze every visual token at layer e (visible, k/v from h^e) and withdraw them at d,
               e in {4, 8, 12}, d in {12, 16, 20, 24, 28}, d > e
  diag(e, l)   premise of Proposition 2 (docs/vda_math.md): for every visual token j, question/answer-template query
               row and head at layer l, with the true attention of the full model: logit drift delta_j of the frozen
               key (from h^e), relative value staleness rho_j = |v~_j - v_j| / D_j, D_j = |v_j - o_{-j}|.
               Reported: attention-weighted share with |delta| < ln(2 / (1 + rho)) (freezing beats dropping,
               Prop. 1d) and share on the hull F_j <= (1 - c) D_j (Prop. 2), c = MAC_FROZEN / MAC_ACTIVE.
  Rule A (pre-declared): d* = smallest d in {12, 16, 20, 24, 28} with mean KL(wd d) <= 0.02 on both splits (28: no
  withdrawal); e* = smallest e in {4, 8, 12} with mean KL(fz e-d*) <= 0.05 on both splits. If no e passes, the
  premise fails (kill); stage B still runs with e = 12 for information, flagged.

Stage B (budget cells: SQA3D 4 / 8 %, ScanQA 4.5 / 9 %; all configs at <= the LLM MACs of CORA's compute-matched
two-level config, counted exactly per question):
  single       DIEM K tokens (the report's method)
  cut16        DIEM M = 28K/22, CORA's top-B (B = M/2) at layer 16, rest dropped (= phase 1's L16:topk)
  vdaq{rho}    DIEM W (largest W within cut16's MACs); at e*, R = top rho W by mean question attention active, the
               rest frozen; at d* everything frozen withdrawn (and, if d* < 28, the active visual tokens too)
  vda0{rho}    same W, R = top rho W by level-1 transported mass (question-free; no LLM signal)
  iso          freeze instead of drop at CORA's operating point: e = d_cut = 16, CORA's top-B active, rest frozen to 28
  neg          vdaq0.25 with the frozen rows' values permuted among themselves (keys kept): negative control
  rho in {0.25, 0.5}
  Rule B (go to test): the vdaq rho with the lower mean KL has KL < cut16's in >= 3 of 4 cells, its mean chatty rate is
  <= cut16's + 1 point, and Rule A found e*. Reported alongside: vda0 vs single (question-free), iso and neg vs cut16.
Pre-check (aborts): on the first scene, cut16 through vda.prefill reproduces phase 1's L16:topk answers.
-> results/vda/calib.json (per question), results/vda/calib_summary.json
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
from llava.model import vda  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
mdl = lab.model.model
NT, NL = L.NTOK, len(lab.model.model.layers)
H, KVH, HD = lab.H, lab.KVH, lab.HD
OUT = "results/vda"
os.makedirs(OUT, exist_ok=True)
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (350, 700)),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (394, 787))]
WD = (12, 16, 20, 24)
ES, DS = (4, 8, 12), (12, 16, 20, 24, 28)
DIAG = ((4, 8), (4, 12), (4, 16), (8, 12), (8, 16), (8, 20), (12, 16), (12, 20), (12, 24))
SNAP = (4, 8, 12, 16, 20, 24)
RHOS = (0.25, 0.5)
C_FROZEN = vda.MAC_FROZEN / vda.MAC_ACTIVE
IM_END = 151645


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


def norm_ans(s):
    return " ".join(s.lower().strip().rstrip(".").split())


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def level1(sc, K):
    """DIEM (report's seed version, seed 0) at budget K -> mask (V, NT), level-1 transported mass per global token"""
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    w = weights(sp)
    mask = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="nosync")[0]
    vidx, Z = sp["vidx"], spd["Z"]
    loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask.reshape(-1))[0]
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[loc[kept]]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    mass = torch.zeros(sc["V"] * NT, device=dev)
    mass[kept] = torch.zeros(kept.numel(), device=dev).index_add_(0, near, w.float())
    return mask, mass


def question_rows(question, V, n0, nv):
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return n0 + nv + torch.arange(int(torch.where(t1 == IM_END)[0][0]), device=dev)


def decode(cache, h, nxt, max_new=128, penalty=1.05):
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


def run(emb, n0, nv, is_tok, plan=None, start=None, snap=(), info=None):
    cache, h, last, snaps = vda.prefill(mdl, emb, n0, nv, is_tok, plan, snap=snap, start=start, info=info)
    lp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    snapc = vda.snapshot_cache(cache) if snap else None
    return lp, decode(cache, h, last), snaps, snapc


@torch.no_grad()
def diag(layer, h_l, h_e, pos, qrows, vrows):
    """Prop. 1 / 2 premise at one layer: true attention of the query rows; frozen keys/values of the visual rows from h_e"""
    att = layer.self_attn
    hn = layer.input_layernorm(h_l)
    N, nq, nv = hn.shape[1], qrows.numel(), vrows.numel()
    q = att.q_proj(hn[:, qrows]).view(1, nq, H, HD).transpose(1, 2)
    k = att.k_proj(hn).view(1, N, KVH, HD).transpose(1, 2)
    v = att.v_proj(hn).view(1, N, KVH, HD).transpose(1, 2)
    cos, sin = att.rotary_emb(v, seq_len=int(pos.max()) + 1)
    q = apply_rotary_pos_emb(q, q, cos, sin, pos[:, qrows])[0]
    k = apply_rotary_pos_emb(k, k, cos, sin, pos)[0]
    hne = layer.input_layernorm(h_e[:, vrows])
    ks = att.k_proj(hne).view(1, nv, KVH, HD).transpose(1, 2)
    vs = att.v_proj(hne).view(1, nv, KVH, HD).transpose(1, 2)
    ks = apply_rotary_pos_emb(ks, ks, cos, sin, pos[:, vrows])[0]
    g = H // KVH
    qf = q[0].float()                                                        # (H, nq, HD)
    kf = repeat_kv(k, g)[0].float()                                          # (H, N, HD)
    vf = repeat_kv(v, g)[0].float()
    logit = qf @ kf.transpose(1, 2) / math.sqrt(HD)                          # (H, nq, N)
    causal = torch.arange(N, device=dev)[None, :] > qrows[:, None]
    alpha = torch.softmax(logit.masked_fill(causal[None], -float("inf")), -1)
    o = alpha @ vf                                                           # (H, nq, HD)
    al = alpha[:, :, vrows]                                                  # (H, nq, nv)
    vj = vf[:, vrows]                                                        # (H, nv, HD)
    dvo2 = (vj.pow(2).sum(-1)[:, None, :] - 2 * o @ vj.transpose(1, 2) + o.pow(2).sum(-1)[:, :, None]).clamp_min(0)
    Dj = dvo2.sqrt() / (1 - al).clamp_min(1e-6)                              # |v_j - o_{-j}|
    ksf = repeat_kv(ks, g)[0].float()
    delta = (qf @ (ksf - kf[:, vrows]).transpose(1, 2)) / math.sqrt(HD)      # (H, nq, nv)
    dv = (repeat_kv(vs, g)[0].float() - vj).norm(dim=-1)                     # (H, nv)
    rho = dv[:, None, :] / Dj.clamp_min(1e-12)
    ad = delta.abs().clamp(max=30.0)
    beats = ad < (math.log(2) - torch.log1p(rho))
    Fj = torch.exp(ad) * dv[:, None, :] + (1 - al) * (torch.exp(ad) - 1) * Dj
    hull = Fj <= (1 - C_FROZEN) * Dj
    w = al
    tot = float(w.sum())
    return dict(beats=float((w * beats).sum()) / tot, hull=float((w * hull).sum()) / tot,
                fd=float((w * (Fj / Dj.clamp_min(1e-12))).sum()) / tot, delta_med=float(ad.median()),
                rho_med=float(rho.median()), vis_mass=float(al.sum((1, 2)).mean() / nq))


def scenes_of(split, js, fr):
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    sids = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 15)][:15]
    return [(s, by[s][:20]) for s in sids]


def qtext(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def score(lp, ans, lp_full, ans_full, gset, extra=None):
    d = dict(kl=float((lp_full.exp() * (lp_full - lp)).sum()), top1=int(lp.argmax() == lp_full.argmax()),
             agree=norm_ans(ans) == norm_ans(ans_full), words=len(ans.split()), chatty=chatty(ans),
             em=norm_ans(ans) in gset, ans=ans)
    if extra:
        d.update(extra)
    return d


def all_frozen(nv):
    return lambda layer, h, pos: torch.full((nv,), vda.FROZEN, dtype=torch.long, device=dev)


# ================================================================================================ pre-check
ph1 = {(r["split"], r["qid"]): r for r in json.load(open("results/two_level/phase1.json"))}


def cut16_choose(gidx, B, qr, n0):
    cand = torch.where(gidx >= 0)[0]

    def ch(layer, h, pos):
        A, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        st_ = torch.full((gidx.numel(),), vda.DROPPED, dtype=torch.long, device=dev)
        st_[cand[torch.topk(tl.cora_score(A)[0], B).indices]] = vda.ACTIVE
        return st_
    return ch


split, js, fr, budgets = SPLITS[0]
sid0, qs0 = scenes_of(split, js, fr)[0]
sc = lab.load_scene(os.path.join(fr, sid0))
okp = []
for K in budgets:
    M, B = tl.compute_M(K, NL, 16, 0.5)
    mask, _ = level1(sc, M)
    vis, gidx = lab.visual_blocks(sc, mask)
    for x in qs0[:3]:
        q = qtext(x)
        t0, t1 = lab.prompt_parts(q, sc["V"])
        n0 = t0.shape[0]
        qr = question_rows(q, sc["V"], n0, vis.shape[0])
        _, ans, _, _ = run(torch.cat([t0, vis, t1], 0), n0, vis.shape[0], gidx >= 0,
                           dict(e=16, d=16, after_d="keep", choose=cut16_choose(gidx, B, qr, n0)))
        ref = ph1[(split, str(x["question_id"]))]["K"][str(K)]["L16:topk"]["ans"]
        okp.append(ans == ref)
        print("precheck", K, x["question_id"], ans == ref, repr(ans), repr(ref), flush=True)
assert all(okp), "pre-check failed: cut16 via vda.prefill does not reproduce phase 1's L16:topk"
print("PRECHECK PASS", flush=True)

# ================================================================================================ stage A
recs = json.load(open(f"{OUT}/calib.json")) if os.path.exists(f"{OUT}/calib.json") else []
doneA = {(r["split"], r["scene"]) for r in recs if r["stage"] == "A"}
for split, js, fr, budgets in SPLITS:
    for sid, qs in scenes_of(split, js, fr):
        if (split, sid) in doneA:
            continue
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        vis, gidx = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
        nv, is_tok = vis.shape[0], gidx >= 0
        vrows_tok = torch.where(is_tok)[0]
        for x in qs:
            q = qtext(x)
            gset = {norm_ans(g) for g in (x["answers"] if isinstance(x["answers"], list) else [x["answers"]])}
            t0, t1 = lab.prompt_parts(q, V)
            n0 = t0.shape[0]
            emb = torch.cat([t0, vis, t1], 0)
            N = emb.shape[0]
            lp_full, ans_full, snaps, snapc = run(emb, n0, nv, is_tok, snap=SNAP)
            rec = dict(stage="A", split=split, scene=sid, qid=str(x["question_id"]), n_text=N - int(is_tok.sum()),
                       full=dict(ans=ans_full, em=norm_ans(ans_full) in gset), var={}, diag={})
            pos = torch.arange(N, device=dev)[None]
            qrows = n0 + nv + torch.arange(t1.shape[0], device=dev)          # question + answer-template rows
            for e, l in DIAG:
                rec["diag"][f"{e}-{l}"] = diag(mdl.layers[l], snaps[l], snaps[e], pos, qrows, n0 + vrows_tok)
            for d in WD:
                lp, ans, _, _ = run(emb, n0, nv, is_tok, dict(e=d, d=d, choose=all_frozen(nv)),
                                    start=(d, snaps[d], vda.resume_cache(snapc, d)))
                rec["var"][f"wd{d}"] = score(lp, ans, lp_full, ans_full, gset)
            for e in ES:
                for d in DS:
                    if d <= e:
                        continue
                    lp, ans, _, _ = run(emb, n0, nv, is_tok, dict(e=e, d=d, choose=all_frozen(nv)),
                                        start=(e, snaps[e], vda.resume_cache(snapc, e)))
                    rec["var"][f"fz{e}-{d}"] = score(lp, ans, lp_full, ans_full, gset)
            recs.append(rec)
            del snaps, snapc
        print("A", split, sid, len(qs), time.strftime("%H:%M"), flush=True)
        json.dump(recs, open(f"{OUT}/calib.json", "w"))

A = [r for r in recs if r["stage"] == "A"]
klA = {sp: {} for sp, *_ in SPLITS}
for r in A:
    for vn, e in r["var"].items():
        klA[r["split"]].setdefault(vn, []).append(e["kl"])
klA = {sp: {vn: st.mean(v) for vn, v in d.items()} for sp, d in klA.items()}
dstar = next((d for d in WD if all(klA[sp][f"wd{d}"] <= 0.02 for sp in klA)), 28)
estar = next((e for e in ES if e < dstar and all(klA[sp][f"fz{e}-{dstar}"] <= 0.05 for sp in klA)), None)
premise_ok = estar is not None
e_use = estar if premise_ok else 12
print("RULE A", json.dumps(dict(d_star=dstar, e_star=estar, kl=klA), indent=1), flush=True)

# ================================================================================================ stage B
after_d = "drop" if dstar < 28 else "keep"
ntext = {sp: st.median(r["n_text"] for r in A if r["split"] == sp) for sp, *_ in SPLITS}
plan_W = {}
for split, js, fr, budgets in SPLITS:
    for K in budgets:
        for rho in RHOS:
            plan_W[(split, K, rho)] = vda.matched_W(K, ntext[split], e_use, dstar, rho, after_d)
        plan_W[(split, K, "iso")] = vda.matched_W(K, ntext[split], 16, 28, 0.5, "keep")
print("PLAN W", {f"{k[0]}@{k[1]}:{k[2]}": v for k, v in plan_W.items()}, flush=True)

doneB = {(r["split"], r["scene"]) for r in recs if r["stage"] == "B"}
fullA = {(r["split"], r["qid"]): r for r in A}
for split, js, fr, budgets in SPLITS:
    for sid, qs in scenes_of(split, js, fr):
        if (split, sid) in doneB:
            continue
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        visF, gF = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
        L1 = {}

        def pool(n):
            if n not in L1:
                L1[n] = level1(sc, n)
            return L1[n]

        for x in qs:
            q = qtext(x)
            gset = {norm_ans(g) for g in (x["answers"] if isinstance(x["answers"], list) else [x["answers"]])}
            t0, t1 = lab.prompt_parts(q, V)
            n0 = t0.shape[0]
            lp_full, ans_full, _, _ = run(torch.cat([t0, visF, t1], 0), n0, visF.shape[0], gF >= 0)
            rec = dict(stage="B", split=split, scene=sid, qid=str(x["question_id"]), full=dict(ans=ans_full), K={})
            for K in budgets:
                res = {}
                M, B = tl.compute_M(K, NL, 16, 0.5)

                def go(name, n, plan=None, extra=None):
                    mask, mass = pool(n)
                    vis, gidx = lab.visual_blocks(sc, mask)
                    nv = vis.shape[0]
                    pl = plan(gidx, mass, question_rows(q, V, n0, nv)) if plan else None
                    info = {}
                    lp, ans, _, _ = run(torch.cat([t0, vis, t1], 0), n0, nv, gidx >= 0, pl, info=info)
                    res[name] = score(lp, ans, lp_full, ans_full, gset, dict(macs=info["macs"], W=int(mask.sum()), **(extra or {})))

                go("single", K)
                go("cut16", M, lambda gidx, mass, qr: dict(e=16, d=16, after_d="keep", choose=cut16_choose(gidx, B, qr, n0)))
                for rho in RHOS:
                    W, R, _, _ = plan_W[(split, K, rho)]

                    def qa(gidx, mass, qr, R=R, neg=False):
                        cand = torch.where(gidx >= 0)[0]

                        def ch(layer, h, pos):
                            A_, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
                            st_ = torch.full((gidx.numel(),), vda.FROZEN, dtype=torch.long, device=dev)
                            st_[cand[torch.topk(A_.mean((0, 1)), R).indices]] = vda.ACTIVE
                            return st_
                        return dict(e=e_use, d=dstar, after_d=after_d, choose=ch, vperm=neg, seed=0)

                    def q0(gidx, mass, qr, R=R):
                        cand = torch.where(gidx >= 0)[0]
                        st_ = torch.full((gidx.numel(),), vda.FROZEN, dtype=torch.long, device=dev)
                        st_[cand[torch.topk(mass[gidx[cand]], R).indices]] = vda.ACTIVE
                        return dict(e=e_use, d=dstar, after_d=after_d, choose=lambda layer, h, pos: st_)

                    go(f"vdaq{rho:g}", W, qa, dict(R=R))
                    go(f"vda0{rho:g}", W, q0, dict(R=R))
                    if rho == 0.25:
                        go("neg", W, lambda gidx, mass, qr, R=R: qa(gidx, mass, qr, R, True), dict(R=R))
                Wi, Bi, _, _ = plan_W[(split, K, "iso")]

                def iso(gidx, mass, qr, Bi=Bi):
                    cand = torch.where(gidx >= 0)[0]

                    def ch(layer, h, pos):
                        A_, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
                        st_ = torch.full((gidx.numel(),), vda.FROZEN, dtype=torch.long, device=dev)
                        st_[cand[torch.topk(tl.cora_score(A_)[0], Bi).indices]] = vda.ACTIVE
                        return st_
                    return dict(e=16, d=28, after_d="keep", choose=ch)

                go("iso", Wi, iso, dict(R=Bi))
                ref_macs = res["cut16"]["macs"]
                for v in res.values():
                    v["macs_vs_cut16"] = v["macs"] / ref_macs
                rec["K"][str(K)] = res
            recs.append(rec)
        print("B", split, sid, len(qs), time.strftime("%H:%M"), flush=True)
        json.dump(recs, open(f"{OUT}/calib.json", "w"))

# ================================================================================================ summary
Bq = [r for r in recs if r["stage"] == "B"]
cells = {}
for r in Bq:
    for K, res in r["K"].items():
        for vn, e in res.items():
            cells.setdefault(f"{r['split']}@{K}", {}).setdefault(vn, []).append(e)
S = {c: {vn: dict(kl=st.mean(e["kl"] for e in v), top1=st.mean(e["top1"] for e in v), agree=st.mean(e["agree"] for e in v),
                   chatty=100 * st.mean(e["chatty"] for e in v), em=100 * st.mean(e["em"] for e in v),
                   words=st.mean(e["words"] for e in v), macs_vs_cut16=max(e["macs_vs_cut16"] for e in v),
                   W=st.median(e["W"] for e in v), n=len(v)) for vn, v in d.items()} for c, d in cells.items()}
names = sorted({vn for d in S.values() for vn in d})
mean = {vn: {k: st.mean(S[c][vn][k] for c in S) for k in ("kl", "agree", "top1", "em", "chatty")} for vn in names}
best_q = min((f"vdaq{r:g}" for r in RHOS), key=lambda v: mean[v]["kl"])
best_0 = min((f"vda0{r:g}" for r in RHOS), key=lambda v: mean[v]["kl"])
wins_q = sum(S[c][best_q]["kl"] < S[c]["cut16"]["kl"] for c in S)
wins_0 = sum(S[c][best_0]["kl"] < S[c]["single"]["kl"] for c in S)
diagS = {}
for r in A:
    for k, v in r["diag"].items():
        diagS.setdefault(f"{r['split']}:{k}", []).append(v)
diagS = {k: {m: st.mean(e[m] for e in v) for m in v[0]} for k, v in diagS.items()}
ruleB = dict(best_q=best_q, cell_wins_vs_cut16=wins_q, kl=mean[best_q]["kl"], kl_cut16=mean["cut16"]["kl"],
             chatty=mean[best_q]["chatty"], chatty_cut16=mean["cut16"]["chatty"], premise_ok=premise_ok,
             passed=premise_ok and wins_q >= 3 and mean[best_q]["chatty"] <= mean["cut16"]["chatty"] + 1,
             best_0=best_0, cell_wins_vda0_vs_single=wins_0)
summ = dict(ruleA=dict(d_star=dstar, e_star=estar, e_used=e_use, kl=klA), ntext=ntext, plan_W={f"{k[0]}@{k[1]}:{k[2]}": v for k, v in plan_W.items()},
            diag=diagS, cells=S, mean=mean, ruleB=ruleB)
json.dump(summ, open(f"{OUT}/calib_summary.json", "w"), indent=1)
print("\n| config | mean KL | first-token agree | answer agree | EM (dev) | chatty % |\n|---|---|---|---|---|---|")
for vn in sorted(names, key=lambda v: mean[v]["kl"]):
    m = mean[vn]
    print(f"| {vn} | {m['kl']:.4f} | {m['top1']:.3f} | {m['agree']:.3f} | {m['em']:.1f} | {m['chatty']:.1f} |")
print("\nRULE B", json.dumps(ruleB, indent=1))
print("CALIB DONE")
