"""
PnZ gate G1 (papers/proposal_peek_zoom.md section 8): dev calibration, label-free KL to the full model plus dev EM.
Same splits, scenes and questions as two-level phase 1 / VDA (SQA3D val, ScanQA dev = ScanQA-train scenes; 15 scenes x
<= 20 questions), budget cells SQA3D 4 / 8 %, ScanQA 4.5 / 9 %.

Budget (token-layer accounting, proposal section 4): P = round(rho_P (K - 12 - tax_med)), tax = ceil(16 n_q / 28) with
n_q the question rows (tax_med: the split's median); per question Q = K - P - 12 - tax(n_q) (12 = upper bound on the Q
block's newlines). Exact MACs per config are recorded relative to the single-stage method at K.
Configs per cell:
  single         DIEM K (the report's method)
  cut16          DIEM M = 28K/22, CORA's top-B at layer 16 (= phase 1 L16:topk; our pool + CORA's cut)
  ponly{rho}     the prefix alone (DIEM P), answered from the cached prefix
  pnz{rho},{g}   peek at layer 16 on the cached prefix, zoom by water-filling (gamma g), answer [Q block; t1]
  rand{rho},{g}  same, relevance permuted across cells (control: is the peek doing the work?)
  raster{rho},{g}  the same final token set P u Zoom in raster order, one forward (diagnostic: layout cost)
  rel{rho},{g}   relative attention r / r_generic (generic question peek, cached per prefix; its rows are charged)
  after{rho},{g} zero-tax order [t0; P; question; Q block; template] (question rows run once, all layers)
  rho in {0.5, 0.65}, g in {2, inf}
Rule (pre-declared): the pnz config with the lowest mean KL passes if (1) KL < cut16 in >= 3/4 cells and < single in
>= 3/4 cells, (2) mean dev EM >= cut16's, (3) mean chatty <= cut16's + 1 point, (4) rand at the same (rho, g) has a
higher mean KL. Override: rel or after at the same (rho, g) replaces it if its mean KL is lower, its EM >= and its
chatty <= the main config's, and it passes (1)-(4) itself.
Pre-check (aborts): cut16 through vda.prefill reproduces phase 1's L16:topk answers on the first scene.
-> results/pnz/calib.json (per question), results/pnz/calib_summary.json
"""
import copy
import json
import zlib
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
NT, NL = L.NTOK, len(lab.model.model.layers)
H, KVH, HD = lab.H, lab.KVH, lab.HD
OUT = "results/pnz"
os.makedirs(OUT, exist_ok=True)
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (350, 700)),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (394, 787))]
RHOS, GAMMAS = (0.5, 0.65), (2.0, float("inf"))
ELL = 16
GENERIC = "Describe the scene."
AFTER_MAX_NEW = 16   # deviation 2026-12-13 17:00, see summary["deviations"]
IM_END = 151645


def gname(g):
    return "inf" if math.isinf(g) else f"{g:g}"


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


def norm_ans(s):
    return " ".join(s.lower().strip().rstrip(".").split())


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def diem(sc, K, seed=0):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, K, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    return mask, sp, spd


def cells(sc, P, seed=0):
    mask, sp, spd = diem(sc, P, seed)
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
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return int(torch.where(t1 == IM_END)[0][0])


def tax(nq):
    return math.ceil(ELL * nq / NL)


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


def finish(cache, h, last, max_new=128):
    lp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    return lp, decode(cache, h, last, max_new)


def one_shot(emb, n0=0, nv=0, is_tok=None, plan=None, info=None):
    is_tok = torch.zeros(0, dtype=torch.bool, device=dev) if is_tok is None else is_tok
    cache, h, last, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan, info=info)
    return finish(cache, h, last)


def chunked(snap, plen, rows):
    cache = vda.resume_cache(snap, len(snap[0]))
    h = mdl.norm(pz.run_chunk(mdl, rows[None], plen, cache))[:, -1]
    return finish(cache, h, plen + rows.shape[0] - 1)


def question_rows_idx(n0, nv, nq):
    return n0 + nv + torch.arange(nq, device=dev)


def cut16_choose(gidx, B, qr, n0):
    cand = torch.where(gidx >= 0)[0]

    def ch(layer, h, pos):
        A, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        s = torch.full((gidx.numel(),), vda.DROPPED, dtype=torch.long, device=dev)
        s[cand[torch.topk(tl.cora_score(A)[0], B).indices]] = vda.ACTIVE
        return s
    return ch


def scenes_of(js, fr):
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    sids = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 15)][:15]
    return [(s, by[s][:20]) for s in sids]


def qtext(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def score(lp, ans, ref, gset, macs, macs_single, extra=None):
    lp_full, ans_full = ref
    d = dict(kl=float((lp_full.exp() * (lp_full - lp)).sum()), top1=int(lp.argmax() == lp_full.argmax()),
             agree=norm_ans(ans) == norm_ans(ans_full), words=len(ans.split()), chatty=chatty(ans),
             em=norm_ans(ans) in gset, ans=ans, macs_ratio=macs / macs_single)
    if extra:
        d.update(extra)
    return d


# ================================================================================================ pre-check
ph1 = {(r["split"], r["qid"]): r for r in json.load(open("results/two_level/phase1.json"))}
split, js, fr, budgets = SPLITS[0]
sid0, qs0 = scenes_of(js, fr)[0]
sc = lab.load_scene(os.path.join(fr, sid0))
okp = []
for K in budgets:
    M, B = tl.compute_M(K, NL, 16, 0.5)
    mask = diem(sc, M)[0]
    vis, gidx = lab.visual_blocks(sc, mask)
    for x in qs0[:3]:
        q = qtext(x)
        t0, t1 = lab.prompt_parts(q, sc["V"])
        n0 = t0.shape[0]
        qr = question_rows_idx(n0, vis.shape[0], qrows_count(q, sc["V"]))
        _, ans = one_shot(torch.cat([t0, vis, t1], 0), n0, vis.shape[0], gidx >= 0,
                          dict(e=16, d=16, after_d="keep", choose=cut16_choose(gidx, B, qr, n0)))
        ref = ph1[(split, str(x["question_id"]))]["K"][str(K)]["L16:topk"]["ans"]
        okp.append(ans == ref)
        print("precheck", K, x["question_id"], ans == ref, repr(ans), repr(ref), flush=True)
assert all(okp), "pre-check failed: cut16 via vda.prefill does not reproduce phase 1's L16:topk"
print("PRECHECK PASS", flush=True)

# ================================================================================================ budgets
NQ = {}
for split, js, fr, budgets in SPLITS:
    NQ[split] = st.median(qrows_count(qtext(x), 12) for _, qs in scenes_of(js, fr) for x in qs)
PLAN = {(split, K, rho): int(round(rho * (K - 12 - tax(NQ[split])))) for split, _, _, bud in SPLITS for K in bud for rho in RHOS}
print("median question rows", NQ, "P", {f"{k[0]}@{k[1]}:{k[2]}": v for k, v in PLAN.items()}, flush=True)

# ================================================================================================ main loop
recs = json.load(open(f"{OUT}/calib.json")) if os.path.exists(f"{OUT}/calib.json") else []
done = {(r["split"], r["scene"]) for r in recs}
gperm = torch.Generator(device=dev)
for split, js, fr, budgets in SPLITS:
    for sid, qs in scenes_of(js, fr):
        if (split, sid) in done:
            continue
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        t0, _ = lab.prompt_parts(qtext(qs[0]), V)
        n0 = t0.shape[0]
        visF, gF = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
        _, tg = lab.prompt_parts(GENERIC, V)
        ng = qrows_count(GENERIC, V)
        S = {}                                                                 # per-scene, question-free state
        for K in budgets:
            M, B = tl.compute_M(K, NL, 16, 0.5)
            S[("single", K)] = lab.visual_blocks(sc, diem(sc, K)[0])
            S[("cut16", K)] = lab.visual_blocks(sc, diem(sc, M)[0]) + (B,)
            for rho in RHOS:
                C = cells(sc, PLAN[(split, K, rho)])
                visP, gP = lab.visual_blocks(sc, C["mask"])
                tokrows = torch.where(gP >= 0)[0]
                assert torch.equal(gP[tokrows], C["kept"])
                snap, plen = pz.build_prefix(mdl, t0, visP)
                rg, _ = pz.peek(mdl, snap, plen, tg[:ng], n0 + tokrows, ELL)
                S[("pnz", K, rho)] = dict(C=C, visP=visP, gP=gP, tokrows=tokrows, snap=snap, plen=plen, rg=rg)
        for x in qs:
            q = qtext(x)
            gset = {norm_ans(g) for g in (x["answers"] if isinstance(x["answers"], list) else [x["answers"]])}
            t0, t1 = lab.prompt_parts(q, V)
            nq = qrows_count(q, V)
            ref = one_shot(torch.cat([t0, visF, t1], 0))
            rec = dict(split=split, scene=sid, qid=str(x["question_id"]), n_q=nq, full=dict(ans=ref[1]), K={})
            for K in budgets:
                res = {}
                visK, gK = S[("single", K)]
                ms = pz.macs_chunk(n0 + visK.shape[0] + t1.shape[0], 0, NL)
                res["single"] = score(*one_shot(torch.cat([t0, visK, t1], 0)), ref, gset, ms, ms)
                visM, gM, B = S[("cut16", K)]
                info = {}
                lp, ans = one_shot(torch.cat([t0, visM, t1], 0), n0, visM.shape[0], gM >= 0,
                                   dict(e=16, d=16, after_d="keep",
                                        choose=cut16_choose(gM, B, question_rows_idx(n0, visM.shape[0], nq), n0)), info)
                res["cut16"] = score(lp, ans, ref, gset, info["macs"], ms)
                for rho in RHOS:
                    st_ = S[("pnz", K, rho)]
                    C, snap, plen, tokrows = st_["C"], st_["snap"], st_["plen"], st_["tokrows"]
                    P = PLAN[(split, K, rho)]
                    m_pre = pz.macs_chunk(plen, 0, NL)
                    res[f"ponly{rho:g}"] = score(*chunked(snap, plen, t1), ref, gset, m_pre + pz.macs_chunk(t1.shape[0], plen, NL), ms)
                    # one peek serves every variant: the layer-16 relevance of the plain peek and of the all-layer
                    # peek ("after") are identical (U6: max difference 0.0)
                    r, cacheA = pz.peek(mdl, snap, plen, t1[:nq], n0 + tokrows, ELL, keep_all_layers=True)
                    rA = r
                    snapA = vda.snapshot_cache(cacheA)
                    qid_s = str(x["question_id"])   # SQA3D ids are numeric, ScanQA ids are strings
                    gperm.manual_seed((int(qid_s) if qid_s.isdigit() else zlib.crc32(qid_s.encode())) % (2 ** 31))
                    perm = torch.randperm(r.numel(), generator=gperm, device=dev)
                    Qn = K - P - 12 - tax(nq)
                    for g in GAMMAS:
                        tag = f"{rho:g},{gname(g)}"

                        def zoom(rel, Qz):
                            qc = pz.waterfill(rel, C["n"], C["s2"], Qz, g)
                            gz = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qc)]
                            return gz, qc

                        gz, qc = zoom(r, Qn)
                        qemb, nlq = pz.q_block(sc["proj"], lab.newline, gz, V)
                        mz = m_pre + pz.macs_chunk(nq, plen, ELL) + pz.macs_chunk(qemb.shape[0] + t1.shape[0], plen, NL)
                        res[f"pnz{tag}"] = score(*chunked(snap, plen, torch.cat([qemb, t1], 0)), ref, gset, mz, ms,
                                                 dict(P=P, Q=int(gz.numel()), cells=int((qc > 0).sum())))
                        gzr, _ = zoom(r[perm], Qn)
                        qembr, _ = pz.q_block(sc["proj"], lab.newline, gzr, V)
                        res[f"rand{tag}"] = score(*chunked(snap, plen, torch.cat([qembr, t1], 0)), ref, gset,
                                                  m_pre + pz.macs_chunk(nq, plen, ELL) + pz.macs_chunk(qembr.shape[0] + t1.shape[0], plen, NL), ms)
                        mall = C["mask"].clone().reshape(-1)
                        mall[gz] = True
                        visR, _ = lab.visual_blocks(sc, mall.view(V, NT))
                        res[f"raster{tag}"] = score(*one_shot(torch.cat([t0, visR, t1], 0)), ref, gset,
                                                    pz.macs_chunk(n0 + visR.shape[0] + t1.shape[0], 0, NL), ms)
                        Qrel = Qn - tax(ng)
                        gzl, _ = zoom(r / st_["rg"].clamp_min(1e-12), Qrel)
                        qembl, _ = pz.q_block(sc["proj"], lab.newline, gzl, V)
                        res[f"rel{tag}"] = score(*chunked(snap, plen, torch.cat([qembl, t1], 0)), ref, gset,
                                                 m_pre + pz.macs_chunk(nq, plen, ELL) + pz.macs_chunk(ng, plen, ELL)
                                                 + pz.macs_chunk(qembl.shape[0] + t1.shape[0], plen, NL), ms)
                        gza, _ = zoom(rA, K - P - 12)
                        qemba, _ = pz.q_block(sc["proj"], lab.newline, gza, V)
                        rows = torch.cat([qemba, t1[nq:]], 0)
                        cache = vda.resume_cache(snapA, NL)
                        h = mdl.norm(pz.run_chunk(mdl, rows[None], plen + nq, cache))[:, -1]
                        # deviation (logged in the summary): decode capped at 16 tokens for "after" from scene 2 on
                        res[f"after{tag}"] = score(*finish(cache, h, plen + nq + rows.shape[0] - 1, AFTER_MAX_NEW), ref, gset,
                                                   m_pre + pz.macs_chunk(nq, plen, NL) + pz.macs_chunk(rows.shape[0], plen + nq, NL), ms)
                rec["K"][str(K)] = res
            recs.append(rec)
        print(split, sid, len(qs), time.strftime("%H:%M"), flush=True)
        json.dump(recs, open(f"{OUT}/calib.json", "w"))
        del S

# ================================================================================================ summary + rule
cells_ = {}
for r in recs:
    for K, res in r["K"].items():
        for vn, e in res.items():
            cells_.setdefault(f"{r['split']}@{K}", {}).setdefault(vn, []).append(e)
Sm = {c: {vn: dict(kl=st.mean(e["kl"] for e in v), top1=st.mean(e["top1"] for e in v), agree=st.mean(e["agree"] for e in v),
                    chatty=100 * st.mean(e["chatty"] for e in v), em=100 * st.mean(e["em"] for e in v),
                    words=st.mean(e["words"] for e in v), macs_max=max(e["macs_ratio"] for e in v),
                    macs_med=st.median(e["macs_ratio"] for e in v), n=len(v)) for vn, v in d.items()} for c, d in cells_.items()}
names = sorted({vn for d in Sm.values() for vn in d})
mean = {vn: {k: st.mean(Sm[c][vn][k] for c in Sm) for k in ("kl", "agree", "top1", "em", "chatty", "macs_max")} for vn in names}


def passes(vn, tag):
    w_cut = sum(Sm[c][vn]["kl"] < Sm[c]["cut16"]["kl"] for c in Sm)
    w_single = sum(Sm[c][vn]["kl"] < Sm[c]["single"]["kl"] for c in Sm)
    ok = (w_cut >= 3 and w_single >= 3 and mean[vn]["em"] >= mean["cut16"]["em"]
          and mean[vn]["chatty"] <= mean["cut16"]["chatty"] + 1 and mean[f"rand{tag}"]["kl"] > mean[f"pnz{tag}"]["kl"])
    return dict(config=vn, wins_vs_cut16=w_cut, wins_vs_single=w_single, kl=mean[vn]["kl"], em=mean[vn]["em"],
                chatty=mean[vn]["chatty"], kl_rand=mean[f"rand{tag}"]["kl"], passed=ok)


best = min((v for v in names if v.startswith("pnz")), key=lambda v: mean[v]["kl"])
tag = best[3:]
rule = dict(main=passes(best, tag), ref=dict(cut16=mean["cut16"], single=mean["single"]))
chosen = best if rule["main"]["passed"] else None
for alt in (f"rel{tag}", f"after{tag}"):
    pa = passes(alt, tag)
    rule[alt] = pa
    if (pa["passed"] and mean[alt]["kl"] < mean[best]["kl"] and mean[alt]["em"] >= mean[best]["em"]
            and mean[alt]["chatty"] <= mean[best]["chatty"]):
        chosen = alt if chosen is None or mean[alt]["kl"] < mean[chosen]["kl"] else chosen
rule["chosen"] = chosen
deviations = ["2026-12-13 17:00: after-variant answers decoded with max_new = 16 (was 128) from scene 2 of sqaval on "
              "(runtime: its long chatty answers dominated decode time; on scene 1 it was 10x worse than every other config in "
              "KL, and its first-token KL is unaffected). Scene 1 records keep their 128-token answers."]
summ = dict(deviations=deviations, nq_median=NQ, P={f"{k[0]}@{k[1]}:{k[2]}": v for k, v in PLAN.items()}, cells=Sm, mean=mean, rule=rule)
json.dump(summ, open(f"{OUT}/calib_summary.json", "w"), indent=1)
print("\n| config | mean KL | first-token agree | answer agree | EM (dev) | chatty % | max MACs / single |\n|---|---|---|---|---|---|---|")
for vn in sorted(names, key=lambda v: mean[v]["kl"]):
    m = mean[vn]
    print(f"| {vn} | {m['kl']:.4f} | {m['top1']:.3f} | {m['agree']:.3f} | {m['em']:.1f} | {m['chatty']:.1f} | {m['macs_max']:.3f} |")
print("\nRULE", json.dumps(rule, indent=1))
print("CALIB DONE")
