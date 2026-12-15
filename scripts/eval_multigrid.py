"""
Question-guided multigrid prefill (llava/model/multigrid.py; user-approved in-LLM track), evaluation.

  coarse   LLaVA-OV's video pooling (bilinear 27x27 -> 14x14) of every view; our selection (the report's DIEM, seed s)
           picks M_c coarse cells (3D coverage + decoder metric) before the LLM
  layers 0..ell-1 on [system; M_c coarse cells; question]
  at ell   late set of B tokens among {early coarse cells} U {their valid fine patches}: facility location on the fine
           patches (mass = mean question attention to their cell at layer ell; joint space [3D; layer-0 decoder
           feature]; tau = 1 x median patch-to-cell distance); a chosen patch enters by prolongation
           h_i = h_c + (e_i - e_c) at its cell's RoPE position
  compute  ell M_c + (28 - ell) B = 28 K (r = B / M_c = 1/2)
  keys     mg{ell}[:u][:seed=s]@K   (u: uniform cell relevance, the question-free control)
           coarse[:seed=s]@K        coarse cells only, K of them through all layers (matched compute)
           report key @K            the report's single-stage method (fine tokens, K)

--mode dev   label-free + dev-EM screen (SQA3D val / ScanQA dev, 15 scenes x <= 20 questions, K = 350 / 700 and
             394 / 787, seed 0): full, single, coarse, mg16, mg8, mg16:u; L16:topk (our pool + CORA's cut) merged from
             results/two_level/phase1.json (same questions, same deterministic full model). Prolongation fidelity on the
             first 3 scenes of each split. Pre-declared rule: ell* = the ell with the higher mean normalized EM over the
             4 cells (tie: lower KL). Reported, not gating: mg(ell*) vs single / coarse / L16:topk in >= 3 of 4 cells,
             and vs mg16:u.
--mode test  --dataset, --budgets, --ell, --seeds, --single K,...; mg{ell} (all seeds), coarse (seed 0), report method
             at --single budgets (all seeds). Pre-check (aborts on failure): prolongation is exact at ell = 0
             (h_i = e_i), and the single-stage path reproduces the report's runs (selection hash and answer).
"""
import argparse
import hashlib
import json
import math
import os
import re
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="dev")
ap.add_argument("--budgets", default="")
ap.add_argument("--ell", type=int, default=16)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--single", default="")
ap.add_argument("--c", type=float, default=1.0)
ap.add_argument("--out", default="")
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import diem as dm  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import multigrid as mg  # noqa: E402
from llava.model import fl_greedy_fast as ff  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
MET = lab.diem_metric(1024)
ff._load()
NT, NL, H, KVH, HD = L.NTOK, len(lab.model.model.layers), lab.H, lab.KVH, lab.HD
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
IM_END = 151645
_, F_OWNER = mg.layout(dev)
TABLE = torch.full((mg.GC * mg.GC, 4), -1, dtype=torch.long, device=dev)       # cell -> member fine slots (raster)
for c in range(mg.GC * mg.GC):
    s_ = torch.where(F_OWNER == c)[0]
    TABLE[c, :s_.numel()] = s_


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def fine_select(sc, K, seed):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    return L.quantize(lab, sc, K, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]


def coarse_select(scc, M, seed):
    sp = lab.space(scc, 1, 0.0, a.voxel, geo=1, avox=0.4, K=M)
    spd = lab.diem_space(scc, sp, 1024, 1.0)
    m = L.quantize(lab, scc, M, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    cm = m[:, scc["a_slot"]]
    assert int(cm.sum()) == int(m.sum()), "a selected slot is not an anchor"
    return cm


def members_of(sc, cells):
    """valid fine members of cells (m, 2): (parent index, view, fine slot, rank within the cell), cell then raster order"""
    _, valid = sc["geo"][1]
    slots = TABLE[cells[:, 1]]                                           # (m, 4)
    vv = cells[:, 0:1].expand_as(slots)
    ok = (slots >= 0) & valid[vv, slots.clamp_min(0)]
    par = torch.arange(cells.shape[0], device=dev)[:, None].expand_as(slots)
    rank = torch.cumsum(ok.long(), 1) - 1
    return par[ok], vv[ok], slots[ok], rank[ok]


def question_rows(question, V, n0, nv):
    import copy
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return n0 + nv + torch.arange(int(torch.where(t1 == IM_END)[0][0]), device=dev)


def make_transform(sc, scc, meta, n0, qrows, B, uniform=False, c=1.0, info=None):
    """the layer-ell refinement: returns transform(layer, h, pos) -> (h', pos')"""
    nv = meta.shape[0]
    cand = torch.where(meta[:, 1] >= 0)[0]
    cells = meta[cand]
    par, vv, fsl, rank = members_of(sc, cells)
    e_c = scc["pc"][cells[:, 0], cells[:, 1]]
    e_f = sc["proj"][vv, fsl]
    f_all = dm.decoder_features(torch.cat([e_c, e_f], 0), MET)
    p_all = torch.cat([scc["cxyz"][cells[:, 0], cells[:, 1]], sc["geo"][1][0][vv, fsl].float()], 0)
    Z, _ = dm.joint_embedding(f_all, p_all, lam=1.0)
    nc = cells.shape[0]
    Zc, Zf = Z[:nc], Z[nc:]
    d_par = ((Zf - Zc[par]) ** 2).sum(1)
    tau = c * float(d_par.median())
    if not tau > 0:
        tau = c * float(d_par.mean()) + 1e-6

    def tr(layer, h, pos):
        t = time.perf_counter()
        if uniform:
            rel = torch.ones(nc, device=dev)
        else:
            Aq, _ = tl.question_attention(layer, h, pos, qrows, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
            rel = Aq.mean((0, 1))
            rel = rel / rel.mean().clamp_min(1e-30)
        sel = ff.fl_greedy_rect(Zf, rel[par].clamp_min(1e-12), torch.cat([Zc, Zf], 0), B, tau)
        keep_c = torch.zeros(nc, dtype=torch.bool, device=dev)
        keep_c[sel[sel < nc]] = True
        keep_f = torch.zeros(par.numel(), dtype=torch.bool, device=dev)
        keep_f[sel[sel >= nc] - nc] = True
        hv, pv = h[0, n0:n0 + nv], pos[0, n0:n0 + nv]
        nl = torch.where(meta[:, 1] < 0)[0]
        rows_c = cand[keep_c]
        fi = torch.where(keep_f)[0]
        prow = cand[par[fi]]
        h_f = (hv[prow].float() + (e_f[fi].float() - e_c[par[fi]].float())).to(h.dtype)
        keys = torch.cat([rows_c * 8, nl * 8, prow * 8 + 1 + rank[fi]])
        hs = torch.cat([hv[rows_c], hv[nl], h_f], 0)
        ps = torch.cat([pv[rows_c], pv[nl], pv[prow]], 0)
        o = torch.argsort(keys)
        if info is not None:
            info.update(n_coarse=int(keep_c.sum()), n_fine=int(keep_f.sum()), n_cand_fine=int(par.numel()),
                        refined_cells=int(par[fi].unique().numel()), tau=tau)
            info["prol"] = (prow, fi, h_f)
            torch.cuda.synchronize()
            info["ms"] = 1000 * (time.perf_counter() - t)
        h2 = torch.cat([h[:, :n0], hs[o][None], h[:, n0 + nv:]], 1)
        p2 = torch.cat([pos[:, :n0], ps[o][None], pos[:, n0 + nv:]], 1)
        return h2, p2

    return tr, (cand, par, vv, fsl, e_c, e_f)


def prefill(emb, ell=None, transform=None, grab=None):
    mdl = lab.model.model
    h = emb[None]
    pos = torch.arange(emb.shape[0], device=dev)[None]
    cache = DynamicCache()
    for li, layer in enumerate(mdl.layers):
        if grab is not None and li == grab[0]:
            grab[1]["h"] = h.clone()
        if transform is not None and li == ell:
            h, pos = transform(layer, h, pos)
        h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    return cache, mdl.norm(h)[:, -1], int(pos[0, -1])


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
        out = lab.model.model(inputs_embeds=lab.embed(torch.tensor([[tok]], device=dev)), past_key_values=cache,
                              position_ids=torch.tensor([[nxt + 1]], device=dev), use_cache=True)
        nxt += 1
        h = out[0][:, -1]
    return lab.tok.decode(gen, skip_special_tokens=True)


def run(t0, vis, t1, ell=None, transform=None):
    cache, h, last = prefill(torch.cat([t0, vis, t1], 0), ell, transform)
    return F.log_softmax(lab.model.lm_head(h).float()[0], -1), decode(cache, h, last)


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def norm(s):
    return " ".join(re.sub(r"[^\w\s]", " ", s.lower()).split())


def scores(lp_full, ans_full, lp, ans, gts, extra=None):
    d = dict(kl=float((lp_full.exp() * (lp_full - lp)).sum()) if lp_full is not None else None,
             agree=norm(ans) == norm(ans_full) if ans_full is not None else None, ans=ans,
             em=ans.lower() in {g.lower() for g in gts}, em_norm=norm(ans) in {norm(g) for g in gts}, words=len(ans.split()))
    if extra:
        d.update(extra)
    return d


def answer_mg(sc, scc, t0, t1, q, K, ell, seed, uniform=False, info=None, sel_cache=None):
    M, B = tl.compute_M(K, NL, ell, 0.5)
    key = (M, seed)
    if sel_cache is not None and key in sel_cache:
        cm = sel_cache[key]
    else:
        cm = coarse_select(scc, M, seed)
        if sel_cache is not None:
            sel_cache[key] = cm
    vis, meta = mg.coarse_blocks(lab, scc, cm)
    qr = question_rows(q, sc["V"], t0.shape[0], vis.shape[0])
    trf, _ = make_transform(sc, scc, meta, t0.shape[0], qr, B, uniform=uniform, c=mine.c, info=info)
    lp, ans = run(t0, vis, t1, ell, trf)
    return lp, ans, dict(M=M, B=B, chash=shash(torch.where(cm.reshape(-1))[0]))


def answer_coarse(sc, scc, t0, t1, K, seed, sel_cache=None):
    key = (K, seed)
    if sel_cache is not None and key in sel_cache:
        cm = sel_cache[key]
    else:
        cm = coarse_select(scc, K, seed)
        if sel_cache is not None:
            sel_cache[key] = cm
    vis, _ = mg.coarse_blocks(lab, scc, cm)
    lp, ans = run(t0, vis, t1)
    return lp, ans, dict(kept=int(cm.sum()))


def precheck_prolongation(sc, scc, t0, t1, q):
    """ell = 0: h_c = e_c, so a prolongated patch must equal its own embedding exactly"""
    cm = coarse_select(scc, 300, 0)
    vis, meta = mg.coarse_blocks(lab, scc, cm)
    info = {}
    trf, (cand, par, vv, fsl, e_c, e_f) = make_transform(sc, scc, meta, t0.shape[0],
                                                          question_rows(q, sc["V"], t0.shape[0], vis.shape[0]), 200, info=info)
    prefill(torch.cat([t0, vis, t1], 0), 0, trf)
    prow, fi, h_f = info["prol"]
    err = float((h_f.float() - e_f[fi].float()).abs().max()) if fi.numel() else 0.0
    # bf16 rounding of (e_c + (e_f - e_c)) can differ from e_f by one ulp; require <= 1 bf16 ulp of the largest value
    tol = float(e_f.float().abs().max()) * 2 ** -7
    print(f"precheck prolongation at ell=0: {fi.numel()} patches, max |h_i - e_i| = {err:.3g} (tol {tol:.3g})", flush=True)
    return err <= tol


# =============================================================================================== dev screen
if mine.mode == "dev":
    OUT = "results/multigrid"
    os.makedirs(OUT, exist_ok=True)
    SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (350, 700)),
              ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (394, 787))]
    prior = {}
    for t_ in ("phase1",):
        for r in json.load(open(f"results/two_level/{t_}.json")):
            for K, res in r["K"].items():
                if "L16:topk" in res:
                    prior[(r["split"], r["qid"], int(K))] = res["L16:topk"]
    recs = json.load(open(f"{OUT}/dev.json")) if os.path.exists(f"{OUT}/dev.json") else []
    done = {(r["split"], r["scene"]) for r in recs}
    fid = []
    checked = False
    for split, js, fr, budgets in SPLITS:
        anns = json.load(open(js))
        by = {}
        for x in anns:
            by.setdefault(x["scene_id"], []).append(x)
        scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 15)][:15]
        for si, sid in enumerate(scenes):
            if (split, sid) in done:
                continue
            sc = lab.load_scene(os.path.join(fr, sid))
            scc = mg.coarse_scene(lab, sc)
            V = sc["V"]
            if not checked:
                t0, t1 = lab.prompt_parts(question_of(by[sid][0]), V)
                assert precheck_prolongation(sc, scc, t0, t1, question_of(by[sid][0])), "prolongation is not exact at ell=0"
                checked = True
            fsel, csel = {}, {}
            for x in by[sid][:20]:
                q = question_of(x)
                gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
                t0, t1 = lab.prompt_parts(q, V)
                vis_full, _ = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
                lp_full, ans_full = run(t0, vis_full, t1)
                rec = dict(split=split, scene=sid, qid=str(x["question_id"]), full=dict(ans=ans_full), K={})
                for K in budgets:
                    res = {}
                    if K not in fsel:
                        fsel[K] = fine_select(sc, K, 0)
                    vis, _ = lab.visual_blocks(sc, fsel[K])
                    res["single"] = scores(lp_full, ans_full, *run(t0, vis, t1), gts)
                    lp, ans, ex = answer_coarse(sc, scc, t0, t1, K, 0, csel)
                    res["coarse"] = scores(lp_full, ans_full, lp, ans, gts, ex)
                    for ell, uni in ((16, False), (8, False), (16, True)):
                        info = {}
                        lp, ans, ex = answer_mg(sc, scc, t0, t1, q, K, ell, 0, uniform=uni, info=info, sel_cache=csel)
                        ex.update({k: v for k, v in info.items() if k != "prol"})
                        res[f"mg{ell}" + (":u" if uni else "")] = scores(lp_full, ans_full, lp, ans, gts, ex)
                    p = prior.get((split, str(x["question_id"]), K))
                    if p is not None:
                        res["L16:topk"] = dict(kl=p["kl"], agree=p["agree"], ans=p["ans"],
                                               em=p["ans"].lower() in {g.lower() for g in gts},
                                               em_norm=norm(p["ans"]) in {norm(g) for g in gts}, words=p["words"])
                    rec["K"][K] = res
                recs.append(rec)
                # prolongation fidelity (first 3 scenes per split, first question, larger budget, ell = 16)
                if si < 3 and x is by[sid][0]:
                    K = budgets[1]
                    for ell in (16, 8):
                        M, B = tl.compute_M(K, NL, ell, 0.5)
                        cm = csel.get((M, 0)) if (M, 0) in csel else coarse_select(scc, M, 0)
                        vis, meta = mg.coarse_blocks(lab, scc, cm)
                        qr = question_rows(q, V, t0.shape[0], vis.shape[0])
                        info = {}
                        trf, (cand, par, vv, fsl, e_c, e_f) = make_transform(sc, scc, meta, t0.shape[0], qr, B, info=info)
                        prefill(torch.cat([t0, vis, t1], 0), ell, trf)
                        prow, fi, h_f = info["prol"]
                        if fi.numel() == 0:
                            continue
                        # reference: the chosen patches inserted after their cells from layer 0, at their cells' positions
                        n0 = t0.shape[0]
                        keys = torch.cat([torch.arange(vis.shape[0], device=dev) * 8, prow * 8 + 1 + torch.arange(fi.numel(), device=dev) % 4])
                        allv = torch.cat([vis, e_f[fi]], 0)
                        o = torch.argsort(keys, stable=True)
                        emb = torch.cat([t0, allv[o], t1], 0)
                        posv = torch.cat([torch.arange(vis.shape[0], device=dev), prow])[o] + n0
                        pos = torch.cat([torch.arange(n0, device=dev), posv, n0 + vis.shape[0] + torch.arange(t1.shape[0], device=dev)])[None]
                        hh = emb[None]
                        cache = DynamicCache()
                        for li in range(ell):
                            hh = lab.model.model.layers[li](hh, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
                        inv = torch.empty_like(o)
                        inv[o] = torch.arange(o.numel(), device=dev)
                        h_true = hh[0, n0 + inv[vis.shape[0]:]].float()
                        h_par = hh[0, n0 + inv[prow]].float()
                        nrm = h_true.norm(dim=1).clamp_min(1e-6)
                        fid.append(dict(split=split, scene=sid, ell=ell, n=int(fi.numel()),
                                        rel_err_prolong=float(((h_true - h_f.float()).norm(dim=1) / nrm).median()),
                                        rel_err_copy=float(((h_true - h_par).norm(dim=1) / nrm).median()),
                                        cos_prolong=float(F.cosine_similarity(h_true, h_f.float(), dim=1).median()),
                                        cos_copy=float(F.cosine_similarity(h_true, h_par, dim=1).median())))
                        print("fidelity", json.dumps(fid[-1]), flush=True)
            print(split, sid, time.strftime("%H:%M"), flush=True)
            json.dump(recs, open(f"{OUT}/dev.json", "w"))
            if fid:
                json.dump(fid, open(f"{OUT}/fidelity.json", "w"), indent=1)
    # summary + rule
    cells = {}
    for r in recs:
        for K, res in r["K"].items():
            for vn, e in res.items():
                cells.setdefault(f"{r['split']}@{K}", {}).setdefault(vn, []).append(e)
    S = {c: {vn: {k: st.mean(float(e[k]) for e in v if e.get(k) is not None) for k in ("kl", "agree", "em", "em_norm", "words")}
             for vn, v in d.items()} for c, d in cells.items()}
    names = sorted({vn for d in S.values() for vn in d})
    mean = {vn: {k: st.mean(S[c][vn][k] for c in S if vn in S[c]) for k in ("kl", "agree", "em", "em_norm", "words")} for vn in names}
    print("\n| config | mean KL | answer agree | EM | normalized EM | words |\n|---|---|---|---|---|---|")
    for vn in sorted(names, key=lambda v: -mean[v]["em_norm"]):
        m = mean[vn]
        print(f"| {vn} | {m['kl']:.4f} | {m['agree']:.3f} | {100 * m['em']:.2f} | {100 * m['em_norm']:.2f} | {m['words']:.2f} |")
    print("\nper cell normalized EM:")
    for c in sorted(S):
        print(c, {vn: round(100 * S[c][vn]["em_norm"], 1) for vn in names if vn in S[c]})
    best = max((16, 8), key=lambda e: (mean[f"mg{e}"]["em_norm"], -mean[f"mg{e}"]["kl"]))
    b = f"mg{best}"
    wins = {ref: sum(S[c][b]["em_norm"] > S[c][ref]["em_norm"] for c in S if ref in S[c]) for ref in ("single", "coarse", "L16:topk")}
    rule = dict(ell_star=best, cell_wins_norm_em=wins, beats_uniform=mean[b]["em_norm"] > mean["mg16:u"]["em_norm"],
                mean_norm_em={vn: mean[vn]["em_norm"] for vn in names})
    json.dump(dict(cells=S, mean=mean, rule=rule), open(f"{OUT}/dev_summary.json", "w"), indent=1)
    if fid:
        print("\nprolongation fidelity (median over patches, then mean over scenes):")
        for ell in (16, 8):
            v = [f_ for f_ in fid if f_["ell"] == ell]
            if v:
                print(f"  ell={ell}: rel. error prolongation {st.mean(f_['rel_err_prolong'] for f_ in v):.3f} vs copy "
                      f"{st.mean(f_['rel_err_copy'] for f_ in v):.3f}; cosine {st.mean(f_['cos_prolong'] for f_ in v):.3f} vs "
                      f"{st.mean(f_['cos_copy'] for f_ in v):.3f}")
    print("\nRULE", json.dumps(rule))
    print("DEV DONE")
    sys.exit(0)

# =============================================================================================== test runs
budgets = [int(x) for x in mine.budgets.split(",")]
singles = [int(x) for x in mine.single.split(",") if x]
seeds = [int(x) for x in mine.seeds.split(",")]
ELL = mine.ell
if a.dataset == "scanqa":
    json_path, frames_root = a.json_path or "data/ScanQA/ScanQA_v1.0_val.json", a.frames_root or "data/scannetv2/ScanQA_uniform12"
else:
    json_path, frames_root = a.json_path or "data/SQA/SQA_val.json", a.frames_root or "data/scannetv2/SQA_uniform12"
anns = json.load(open(json_path))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])

# pre-check: prolongation exact at ell = 0, single-stage path = report runs
CB = 787 if a.dataset == "scanqa" else 700
ref = {}
for line in open(f"results/emq/diem/xd_{'scanqa' if a.dataset == 'scanqa' else 'sqa'}_{CB}.jsonl"):
    r = json.loads(line)
    if not r.get("_summary"):
        ref[r["question_id"]] = r["res"]
sid0 = anns[0]["scene_id"]
sc = lab.load_scene(os.path.join(frames_root, sid0))
scc = mg.coarse_scene(lab, sc)
x0 = anns[0]
t0, t1 = lab.prompt_parts(question_of(x0), sc["V"])
assert precheck_prolongation(sc, scc, t0, t1, question_of(x0)), "prolongation is not exact at ell=0"
m = fine_select(sc, CB, 0)
vis, _ = lab.visual_blocks(sc, m)
_, ans = run(t0, vis, t1)
r0 = ref[x0["question_id"]][f"{A}@{CB}"]
ok = shash(torch.where(m.reshape(-1))[0]) == r0["sel_hash"] and ans == r0["answer"]
print("precheck single-stage vs report:", ok, ans, r0["answer"], flush=True)
assert ok, "single-stage path does not reproduce the report"
print("PRECHECK PASS", flush=True)

os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = {json.loads(l)["question_id"] for l in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, ell {ELL}, seeds {seeds}, single {singles}, out {mine.out}", flush=True)
cur, t_start, nq = None, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        scc = mg.coarse_scene(lab, sc)
        cur, csel, fsel = x["scene_id"], {}, {}
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    t0, t1 = lab.prompt_parts(q, sc["V"])
    rec = {"question_id": qid, "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        for s in seeds:
            info = {}
            _, ans, ex = answer_mg(sc, scc, t0, t1, q, K, ELL, s, info=info, sel_cache=csel)
            ex.update({k: (round(v, 3) if isinstance(v, float) else v) for k, v in info.items() if k != "prol"})
            rec["res"][f"mg{ELL}" + (f":seed={s}" if s else "") + f"@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts), **ex)
        _, ans, ex = answer_coarse(sc, scc, t0, t1, K, seeds[0], csel)
        rec["res"][f"coarse@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts), **ex)
    for K in singles:
        for s in seeds:
            if (K, s) not in fsel:
                fsel[(K, s)] = fine_select(sc, K, s)
            vis, _ = lab.visual_blocks(sc, fsel[(K, s)])
            _, ans = run(t0, vis, t1)
            rec["res"][A + (f":seed={s}" if s else "") + f"@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts),
                                                                          sel_hash=shash(torch.where(fsel[(K, s)].reshape(-1))[0]))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nq += 1
    if nq % 50 == 0:
        print(f"{nq + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nq:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
