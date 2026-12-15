"""
Zoom-then-cut (ZnC), the 4-4.5 % target (memory: target-low-budget-win; proposal: papers/proposal_peek_zoom.md, outcome
and direction (A)). User-approved in-LLM track.

  pool     prefix [t0; P block] (the report's DIEM at budget P, seed s) through layers 0..15, cached per scene
  peek     question rows through layers 0..15 against the prefix; relevance on the prefix tokens at layer 16
  zoom     water-filling over the DIEM cells (gamma = 2), farthest-point members; Q block per view + newline
  cut      [Q block; t1] through layers 0..15 against the prefix; at layer 16 CORA's score (minmax(peak) + minmax(mean)
           question attention) over every visual token of the zoomed pool [P; Q]; top B kept; layers 16..27 on the kept
           rows (layers 0..15 keep every row in their cache, as our pool + CORA's cut)
  budget   CORA's compute matching, M = 28K/22, B = M/2. Early pool P + Q = M - 12 (Q newlines) - n_q (peek: n_q rows x
           16 layers) - 9 (12 Q newlines x 12 late layers / 16); P = round(0.5 (M - 21 - n_q median)), question-free.
           Exact MACs per question are recorded relative to CORA's config at the same text length.
  config   rho_P = 0.5, gamma = 2: the best PnZ config of the dev calibration (results/pnz/calib_summary.json); fixed in
           advance, not tuned for ZnC.
Modes
  unit  U1 staged ZnC == one forward with the same kept set (vda.prefill, cut at 16): KL < 1e-3, same answer
        U2 peek_partial (prefix cached to layer 16) == peek (prefix cached to 28): relative max diff < 1e-3
        U3 no zoom (P = M, rows = t1) == our pool + CORA's cut (one forward): same kept set, KL < 1e-3, same answer
        U4 exact MACs <= CORA's config x 1.005           -> results/znc/unit.json
  dev   failure-catching gate on large dev sets (SQA3D val_dev 2,080 at K = 350; ScanQA dev 1,004 at K = 394), seed 0:
        znc vs cut16 (our pool + CORA's cut). Pre-declared: stop if znc is significantly worse (McNemar p < 0.05) on
        either set, or its chatty rate is > 1 point higher.   -> results/znc/dev_{ds}.jsonl
  test  full test split, keys znc[:seed=s]@K; pre-check: cut16 reproduces our stored cora16@K test answers, and staged
        ZnC == one forward (KL < 1e-3).
"""
import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True, choices=["unit", "dev", "test", "zoomcheck"])
ap.add_argument("--budgets", default="")
ap.add_argument("--seeds", default="0")
ap.add_argument("--out", default="")
ap.add_argument("--nq_median", type=float, default=0)
ap.add_argument("--skip_cut", action="store_true", help="dev mode: do not recompute our pool + CORA's cut (cut16)")
ap.add_argument("--grid", default="", help="dev mode: comma list of configs r<rho>g<gamma>l<ell>, keys znc:<cfg>@K")
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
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
ELL, RHO, GAMMA = 16, 0.5, 2.0
IM_END = 151645


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def diem(sc, K, seed):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, K, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    return mask, sp, spd


def cells(sc, P, seed):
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


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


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


def cora_score(layer, h, pos, qrows, cand):
    A, _ = tl.question_attention(layer, h, pos, qrows, cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
    return tl.cora_score(A)[0]


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def cut16(sc, t0, t1, nq, K, seed, M_cache, keep_override=None, info=None):
    """our pool + CORA's cut: DIEM M, one forward, CORA's top-B at layer 16 (vda.prefill e = d = 16)"""
    M, B = tl.compute_M(K, NL, ELL, 0.5)
    if (M, seed) not in M_cache:
        M_cache[(M, seed)] = diem(sc, M, seed)[0]
    vis, gidx = lab.visual_blocks(sc, M_cache[(M, seed)])
    n0, nv = t0.shape[0], vis.shape[0]
    cand = torch.where(gidx >= 0)[0]
    qr = n0 + nv + torch.arange(nq, device=dev)

    def ch(layer, h, pos):
        s = torch.full((nv,), vda.DROPPED, dtype=torch.long, device=dev)
        if keep_override is not None:
            s[keep_override] = vda.ACTIVE
        else:
            s[cand[torch.topk(cora_score(layer, h, pos, qr, n0 + cand), B).indices]] = vda.ACTIVE
        if info is not None:
            info["kept_rows"] = torch.where(s == vda.ACTIVE)[0]
        return s
    cache, h, last, _ = vda.prefill(mdl, torch.cat([t0, vis, t1], 0), n0, nv, gidx >= 0,
                                    dict(e=ELL, d=ELL, after_d="keep", choose=ch))
    lp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    return lp, decode(cache, h, last), gidx


def overhead(ell):
    """early-pool rows reserved for the Q block's newlines: 12 rows in layers < ell plus 12 rows in layers >= ell,
    expressed in early-layer units"""
    return 12 + math.ceil(12 * (NL - ell) / ell)


class Prefix:
    """question-free per (scene, K, seed, rho, ell): cells at P, P block, prefix cached to layer ell, its layer-ell input"""

    def __init__(self, sc, K, seed, t0, nq_med, rho=RHO, ell=ELL):
        M, B = tl.compute_M(K, NL, ell, 0.5)
        self.M, self.B, self.ell = M, B, ell
        self.P = int(round(rho * (M - overhead(ell) - nq_med)))
        self.C = cells(sc, self.P, seed)
        self.visP, gP = lab.visual_blocks(sc, self.C["mask"])
        self.tokrows = torch.where(gP >= 0)[0]
        assert torch.equal(gP[self.tokrows], self.C["kept"])
        self.n0 = t0.shape[0]
        self.snap, self.plen, self.h = pz.build_prefix_to(mdl, t0, self.visP, ell)


def znc(sc, pre, t1, nq, info, P_override_rows=None, keep=None, gamma=GAMMA):
    """returns (log-prob of the first answer token, answer, one-shot sequence parts, kept absolute rows)"""
    C, V, plen = pre.C, sc["V"], pre.plen
    ell = getattr(pre, "ell", ELL)
    Qn = pre.M - overhead(ell) - nq - pre.P
    if P_override_rows is None:
        r = pz.peek_partial(mdl, pre.snap, plen, pre.h, t1[:nq], pre.n0 + pre.tokrows, ell)
        qc = pz.waterfill(r, C["n"], C["s2"], Qn, gamma)
        gz = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qc)]
    else:
        qc, gz = torch.zeros(1, dtype=torch.long), torch.zeros(0, dtype=torch.long, device=dev)
    qemb, nlq = pz.q_block(sc["proj"], lab.newline, gz, V)
    rows = torch.cat([qemb, t1], 0)
    vis_tok = torch.zeros(plen + rows.shape[0], dtype=torch.bool, device=dev)
    vis_tok[pre.n0 + pre.tokrows] = True
    # Q block: token rows are the non-newline rows (q_block puts one newline after each non-empty view)
    if gz.numel():
        qtok = torch.ones(qemb.shape[0], dtype=torch.bool, device=dev)
        g = torch.sort(gz).values
        off = 0
        for v in range(V):
            cnt = int(((g >= v * NT) & (g < (v + 1) * NT)).sum())
            if cnt:
                off += cnt
                qtok[off] = False
                off += 1
        vis_tok[plen:plen + qemb.shape[0]] = qtok
    qrows = plen + qemb.shape[0] + torch.arange(nq, device=dev)
    cache, h, last, kept, n_late = pz.znc_prefill(mdl, pre.snap, plen, pre.h, rows, vis_tok, qrows, pre.B, cora_score, ell, keep)
    lp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    ans = decode(cache, h, last)
    nr = rows.shape[0]
    macs = (pz.macs_chunk(plen, 0, ell) + pz.macs_chunk(nq, plen, ell) + pz.macs_chunk(nr, plen, ell)
            + pz.macs_chunk(n_late, 0, NL - ell))
    nkz = int(((kept >= plen) & (kept < plen + qemb.shape[0])).sum())
    info.update(P=pre.P, Q=int(gz.numel()), q_newlines=nlq, cells=int((qc > 0).sum()), B=pre.B, kept_from_zoom=nkz, macs=macs)
    return lp, ans, (qemb, rows, vis_tok), kept


def cora_macs(K, n_text):
    M, B = tl.compute_M(K, NL, ELL, 0.5)
    return vda.plan_macs(n_text, [(ELL, M, 0), (NL - ELL, B, 0)])


def kl(p, q):
    return float((p.exp() * (p - q)).sum())


# ================================================================================================ unit
if mine.mode == "unit":
    out = {}
    anns = json.load(open("data/ScanQA/ScanQA_dev.json"))
    fr = "data/scannetv2/ScanQA_dev12"
    sid = sorted({x["scene_id"] for x in anns if os.path.exists(os.path.join(fr, x["scene_id"]))})[0]
    sc = lab.load_scene(os.path.join(fr, sid))
    V = sc["V"]
    x = [y for y in anns if y["scene_id"] == sid][0]
    q = question_of(x)
    t0, t1 = lab.prompt_parts(q, V)
    nq = qrows_count(q, V)
    K = 394
    pre = Prefix(sc, K, 0, t0, 10)
    info = {}
    lpA, ansA, (qemb, rows, vis_tok), kept = znc(sc, pre, t1, nq, info)
    # U1: one forward over [t0; P; Q; t1] with the same kept set
    emb = torch.cat([t0, pre.visP, rows], 0)
    nvis = emb.shape[0] - t0.shape[0] - t1.shape[0]
    is_tok = vis_tok[t0.shape[0]:t0.shape[0] + nvis]
    keep_local = kept - t0.shape[0]

    def ch_fixed(layer, h, pos):
        s = torch.full((nvis,), vda.DROPPED, dtype=torch.long, device=dev)
        s[keep_local] = vda.ACTIVE
        return s
    cache, h, last, _ = vda.prefill(mdl, emb, t0.shape[0], nvis, is_tok, dict(e=ELL, d=ELL, after_d="keep", choose=ch_fixed))
    lpB = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    ansB = decode(cache, h, last)
    out.update(P=pre.P, Q=info["Q"], B=pre.B, kept_from_zoom=info["kept_from_zoom"], U1_kl=kl(lpB, lpA), U1_answers=[ansA, ansB])
    out["U1_pass"] = out["U1_kl"] < 1e-3 and ansA == ansB
    # U2
    snapF, plenF = pz.build_prefix(mdl, t0, pre.visP)
    rF, _ = pz.peek(mdl, snapF, plenF, t1[:nq], pre.n0 + pre.tokrows, ELL)
    rP = pz.peek_partial(mdl, pre.snap, pre.plen, pre.h, t1[:nq], pre.n0 + pre.tokrows, ELL)
    out["U2_rel_maxdiff"] = float((rF - rP).abs().max() / rF.abs().max())
    out["U2_pass"] = out["U2_rel_maxdiff"] < 1e-3
    # U3: no zoom with P = M equals our pool + CORA's cut
    M, B = tl.compute_M(K, NL, ELL, 0.5)
    preM = Prefix.__new__(Prefix)
    preM.M, preM.B, preM.P = M, B, M
    preM.C = cells(sc, M, 0)
    preM.visP, gPM = lab.visual_blocks(sc, preM.C["mask"])
    preM.tokrows = torch.where(gPM >= 0)[0]
    preM.n0 = t0.shape[0]
    preM.snap, preM.plen, preM.h = pz.build_prefix_to(mdl, t0, preM.visP, ELL)
    info3, inf_cut = {}, {}
    lp3, ans3, _, kept3 = znc(sc, preM, t1, nq, info3, P_override_rows=True)
    lp4, ans4, _ = cut16(sc, t0, t1, nq, K, 0, {}, info=inf_cut)
    out["U3_same_kept"] = bool(torch.equal(torch.sort(kept3 - t0.shape[0]).values, torch.sort(inf_cut["kept_rows"][(gPM >= 0)[inf_cut["kept_rows"]]]).values))
    out["U3_kl"] = kl(lp4, lp3)
    out["U3_answers"] = [ans3, ans4]
    out["U3_pass"] = out["U3_same_kept"] and out["U3_kl"] < 1e-3 and ans3 == ans4
    # U4
    out["U4_macs_ratio"] = info["macs"] / cora_macs(K, t0.shape[0] + 12 + t1.shape[0])
    out["U4_pass"] = out["U4_macs_ratio"] <= 1.005
    out["all_pass"] = all(v for k, v in out.items() if k.endswith("_pass"))
    os.makedirs("results/znc", exist_ok=True)
    json.dump(out, open("results/znc/unit.json", "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("UNIT DONE")
    sys.exit(0)

# ================================================================================================ dev / test
budgets = [int(x) for x in mine.budgets.split(",")]
seeds = [int(x) for x in mine.seeds.split(",")]
ds = "scanqa" if a.dataset == "scanqa" else "sqa"
if mine.mode == "dev":
    json_path = a.json_path or ("data/ScanQA/ScanQA_dev.json" if ds == "scanqa" else "data/SQA/SQA_val_dev.json")
    frames_root = a.frames_root or ("data/scannetv2/ScanQA_dev12" if ds == "scanqa" else "data/scannetv2/SQA_uniform12")
else:
    json_path = a.json_path or ("data/ScanQA/ScanQA_v1.0_val.json" if ds == "scanqa" else "data/SQA/SQA_test.json")
    frames_root = a.frames_root or ("data/scannetv2/ScanQA_uniform12" if ds == "scanqa" else "data/scannetv2/SQA_uniform12")
anns = json.load(open(json_path))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])
NQMED = mine.nq_median or (10 if ds == "scanqa" else 29)


def parse_cfg(c):
    import re as _re
    m = _re.fullmatch(r"r([\d.]+)g([\d.]+|inf)l(\d+)", c)
    assert m, c
    return (c, float(m.group(1)), float(m.group(2)), int(m.group(3)))


GRID = [parse_cfg(c) for c in mine.grid.split(",") if c]
print("config", dict(mode=mine.mode, ds=ds, rho=RHO, gamma=GAMMA, nq_median=NQMED, budgets=budgets, seeds=seeds, json=json_path), flush=True)

if mine.mode == "test":
    ref_c3 = {}
    for line in open(f"results/emq/cut3d/c3_{ds}.jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            ref_c3[r["question_id"]] = r["res"]
    sid0 = anns[0]["scene_id"]
    sc = lab.load_scene(os.path.join(frames_root, sid0))
    chk = []
    for i, x in enumerate([y for y in anns if y["scene_id"] == sid0][:3]):
        q = question_of(x)
        t0, t1 = lab.prompt_parts(q, sc["V"])
        nq = qrows_count(q, sc["V"])
        for K in budgets:
            if f"cora16@{K}" not in ref_c3.get(x["question_id"], {}):
                print(f"precheck: no stored cut answer at K={K}; skipped (staged == one-shot still checked)", flush=True)
                continue
            _, ans, _ = cut16(sc, t0, t1, nq, K, 0, {})
            ref = ref_c3[x["question_id"]][f"cora16@{K}"]["answer"]
            chk.append(dict(qid=x["question_id"], path=f"cora16@{K}", ok=ans == ref, ans=ans, ref=ref))
            print("precheck", json.dumps(chk[-1]), flush=True)
        if i == 0:
            K = budgets[0]
            pre = Prefix(sc, K, 0, t0, NQMED)
            info = {}
            lpA, ansA, (qemb, rows, vis_tok), kept = znc(sc, pre, t1, nq, info)
            emb = torch.cat([t0, pre.visP, rows], 0)
            nvis = emb.shape[0] - t0.shape[0] - t1.shape[0]
            kl_ = None

            def ch_fixed(layer, h, pos, kept=kept, nvis=nvis, n0=t0.shape[0]):
                s = torch.full((nvis,), vda.DROPPED, dtype=torch.long, device=dev)
                s[kept - n0] = vda.ACTIVE
                return s
            cache, h, last, _ = vda.prefill(mdl, emb, t0.shape[0], nvis, vis_tok[t0.shape[0]:t0.shape[0] + nvis],
                                            dict(e=ELL, d=ELL, after_d="keep", choose=ch_fixed))
            lpB = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
            chk.append(dict(qid=x["question_id"], path="znc staged == one forward", ok=kl(lpB, lpA) < 1e-3, kl=kl(lpB, lpA), ans=ansA))
            print("precheck", json.dumps(chk[-1]), flush=True)
    assert all(c["ok"] for c in chk), "pre-check failed"
    print("PRECHECK PASS", flush=True)

if mine.mode == "zoomcheck":
    # docs/znc_fast.md: on every question of the test split, the low-latency zoom (waterfill_fast, zoom_tokens_fast,
    # q_block_fast) returns exactly what the evaluated zoom returns; the evaluated path also reproduces the test run's
    # stored integer outcomes (Q, cells). --grid gives the configuration (default: the base one), --budgets K.
    K = budgets[0]
    name, rho, gamma, ell = GRID[0] if GRID else ("base", RHO, GAMMA, ELL)
    key = (f"znc:{name}@{K}" if GRID else f"znc@{K}")
    ref = {}
    for fn in (f"results/emq/znc/znc_final_{ds}.jsonl", f"results/emq/znc/znc_{ds}.jsonl"):
        if os.path.exists(fn):
            for line in open(fn):
                r_ = json.loads(line)
                if key in r_.get("res", {}):
                    ref[r_["question_id"]] = r_["res"][key]
    st_ = dict(ds=ds, K=K, cfg=name, n=0, waterfill_equal=0, zoom_equal=0, qblock_equal=0, mask_equal=0, stored_Q_cells_equal=0,
               n_stored=0, ms_orig=[], ms_fast=[], mismatches=[])
    cur = None
    for x in anns:
        if x["scene_id"] != cur:
            sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
            cur, pre = x["scene_id"], None
        V = sc["V"]
        q = question_of(x)
        t0, t1 = lab.prompt_parts(q, V)
        nq = qrows_count(q, V)
        if pre is None:
            pre = Prefix(sc, K, 0, t0, NQMED, rho, ell)
        C = pre.C
        Qn = pre.M - overhead(ell) - nq - pre.P
        r = pz.peek_partial(mdl, pre.snap, pre.plen, pre.h, t1[:nq], pre.n0 + pre.tokrows, ell)
        torch.cuda.synchronize()
        s0 = time.perf_counter()
        qo = pz.waterfill(r, C["n"], C["s2"], Qn, gamma)
        go = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qo)]
        qbo, nlo = pz.q_block(sc["proj"], lab.newline, go, V)
        mo = torch.ones(qbo.shape[0], dtype=torch.bool, device=dev)
        if go.numel():
            g, off = torch.sort(go).values, 0
            for v in range(V):
                cnt = int(((g >= v * NT) & (g < (v + 1) * NT)).sum())
                if cnt:
                    off += cnt
                    mo[off] = False
                    off += 1
        torch.cuda.synchronize()
        s1 = time.perf_counter()
        qf = pz.waterfill_fast(r, C["n"], C["s2"], Qn, gamma)
        gf = C["vidx"][pz.zoom_tokens_fast(C["Z"], C["cell"], C["med"], qf)]
        qbf, nlf, mf = pz.q_block_fast(sc["proj"], lab.newline, gf, V)
        torch.cuda.synchronize()
        s2 = time.perf_counter()
        e = dict(w=torch.equal(qo, qf), z=torch.equal(go, gf), b=torch.equal(qbo, qbf) and nlo == nlf, m=torch.equal(mo, mf))
        st_["n"] += 1
        st_["waterfill_equal"] += e["w"]
        st_["zoom_equal"] += e["z"]
        st_["qblock_equal"] += e["b"]
        st_["mask_equal"] += e["m"]
        st_["ms_orig"].append(1e3 * (s1 - s0))
        st_["ms_fast"].append(1e3 * (s2 - s1))
        if x["question_id"] in ref:
            st_["n_stored"] += 1
            st_["stored_Q_cells_equal"] += (ref[x["question_id"]]["Q"] == int(go.numel()) and ref[x["question_id"]]["cells"] == int((qo > 0).sum()))
        if not all(e.values()):
            st_["mismatches"].append(dict(qid=x["question_id"], **e))
        if st_["n"] % 200 == 0:
            print(f"{st_['n']}/{len(anns)} equal w/z/b/m {st_['waterfill_equal']}/{st_['zoom_equal']}/{st_['qblock_equal']}/{st_['mask_equal']}, "
                  f"stored {st_['stored_Q_cells_equal']}/{st_['n_stored']}, {time.strftime('%H:%M')}", flush=True)
    import statistics as _st
    st_["ms_orig"], st_["ms_fast"] = _st.median(st_["ms_orig"]), _st.median(st_["ms_fast"])
    st_["all_equal"] = st_["waterfill_equal"] == st_["zoom_equal"] == st_["qblock_equal"] == st_["mask_equal"] == st_["n"]
    os.makedirs("results/znc", exist_ok=True)
    json.dump(st_, open(f"results/znc/zoomcheck_{ds}.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in st_.items() if k != "mismatches"}), "mismatches", len(st_["mismatches"]))
    print("ZOOMCHECK DONE")
    sys.exit(0)

os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done ={json.loads(line)["question_id"] for line in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), out {mine.out}", flush=True)
cur, PRE, MC, t_start, nqd = None, {}, {}, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        cur, PRE, MC = x["scene_id"], {}, {}
    V = sc["V"]
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    t0, t1 = lab.prompt_parts(q, V)
    nq = qrows_count(q, V)
    rec = {"question_id": qid, "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        for s in seeds:
          for cfg in (GRID or [None]):
            rho, gamma, ell = (RHO, GAMMA, ELL) if cfg is None else cfg[1:]
            name = "znc" if cfg is None else f"znc:{cfg[0]}"
            sfx = (f":seed={s}" if s else "") + f"@{K}"
            if (K, s, rho, ell) not in PRE:
                PRE[(K, s, rho, ell)] = Prefix(sc, K, s, t0, NQMED, rho, ell)
            info = {}
            torch.cuda.synchronize()
            t = time.perf_counter()
            _, ans, _, _ = znc(sc, PRE[(K, s, rho, ell)], t1, nq, info, gamma=gamma)
            torch.cuda.synchronize()
            rec["res"][f"{name}{sfx}"] = dict(answer=ans, ok=L.em_ok(ans, gts), chatty=chatty(ans), P=info["P"], Q=info["Q"],
                                           B=info["B"], kept_from_zoom=info["kept_from_zoom"], cells=info["cells"],
                                           macs_ratio=round(info["macs"] / cora_macs(K, t0.shape[0] + 12 + t1.shape[0]), 4),
                                           t_gen=round(1000 * (time.perf_counter() - t), 1))
          if mine.mode == "dev" and not mine.skip_cut:
            _, ans, _ = cut16(sc, t0, t1, nq, K, s, MC)
            rec["res"][f"cut16{sfx}"] = dict(answer=ans, ok=L.em_ok(ans, gts), chatty=chatty(ans))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nqd += 1
    if nqd % 50 == 0:
        print(f"{nqd + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nqd:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
