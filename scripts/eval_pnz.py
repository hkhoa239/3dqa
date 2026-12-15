"""
PnZ gate G2 (papers/proposal_peek_zoom.md section 8): test-split accuracy with the single configuration chosen by the
dev calibration (results/pnz/calib_summary.json, rule.chosen; scripts/calib_pnz.py). User-approved in-LLM track.

  prefix   [t0; P block], P = the report's DIEM (seed s) at the calibrated P for the dataset and budget; cached per scene
  peek     question rows through layers 0..15 against the cached prefix; relevance at layer 16 on the prefix tokens
           (variant "rel": divided by the relevance of a generic question, cached per prefix; "after": the question rows
           run through all layers and stay in the cache)
  zoom     water-filling over the DIEM cells (calibrated gamma), farthest-point members; Q block per view + newline
  answer   [Q block; t1] (or [Q block; template] for "after") against the cache; greedy decode
  key      pnz[:seed=s]@K with P, Q, cells used, macs_ratio (exact MACs / single-stage MACs at K for this question)
Pre-check (aborts), first scene, 3 questions: (1) the single-stage path reproduces the report (selection hash, answer);
(2) CORA's cut through vda.prefill reproduces our stored cora16@K test answers; (3) the PnZ answer pass equals a one-shot
forward over the same sequence (first-token KL < 1e-3).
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
ap.add_argument("--budgets", required=True)
ap.add_argument("--seeds", default="0")
ap.add_argument("--out", required=True)
ap.add_argument("--calib", default="results/pnz/calib_summary.json")
ap.add_argument("--config", default="", help="override rule.chosen, e.g. pnz0.5,2 (exploratory, gate override)")
ap.add_argument("--nq_median", type=float, default=0, help="median question rows of the dev split (with --config)")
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
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
IM_END = 151645
ELL = 16
GENERIC = "Describe the scene."
budgets = [int(x) for x in mine.budgets.split(",")]
seeds = [int(x) for x in mine.seeds.split(",")]
ds = "scanqa" if a.dataset == "scanqa" else "sqa"
dsplit = "sqaval" if ds == "sqa" else "scanqadev"

if mine.config:   # user-requested override of the dev gate (exploratory); P from the dev median question length
    CHOSEN = mine.config
    assert mine.nq_median > 0, "--config needs --nq_median"
else:
    cal = json.load(open(mine.calib))
    CHOSEN = cal["rule"]["chosen"]
    assert CHOSEN, "the dev rule did not pass; no configuration to evaluate"
VARIANT = next(v for v in ("pnz", "rel", "after") if CHOSEN.startswith(v))
RHO_S, G_S = CHOSEN[len(VARIANT):].split(",")
RHO, GAMMA = float(RHO_S), float(G_S)
if mine.config:
    PS = {K: int(round(RHO * (K - 12 - math.ceil(ELL * mine.nq_median / NL)))) for K in budgets}
else:
    PS = {K: cal["P"][f"{dsplit}@{K}:{RHO_S}"] for K in budgets}
print("config", dict(chosen=CHOSEN, variant=VARIANT, rho=RHO, gamma=GAMMA, P=PS), flush=True)

if ds == "scanqa":
    json_path, frames_root = a.json_path or "data/ScanQA/ScanQA_v1.0_val.json", a.frames_root or "data/scannetv2/ScanQA_uniform12"
else:
    json_path, frames_root = a.json_path or "data/SQA/SQA_val.json", a.frames_root or "data/scannetv2/SQA_uniform12"
anns = json.load(open(json_path))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])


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


def tax(nq):
    return math.ceil(ELL * nq / NL)


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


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


def one_shot(emb, n0=0, nv=0, is_tok=None, plan=None):
    is_tok = torch.zeros(0, dtype=torch.bool, device=dev) if is_tok is None else is_tok
    cache, h, last, _ = vda.prefill(mdl, emb, n0, nv, is_tok, plan)
    return F.log_softmax(lab.model.lm_head(h).float()[0], -1), decode(cache, h, last)


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


class Prefix:
    """question-free per (scene, K, seed): cells, P block, cached prefix, generic-question relevance (rel variant)"""

    def __init__(self, sc, K, seed, t0, tg, ng):
        torch.cuda.synchronize()
        t = time.perf_counter()
        self.P = PS[K]
        self.C = cells(sc, self.P, seed)
        self.visP, gP = lab.visual_blocks(sc, self.C["mask"])
        self.tokrows = torch.where(gP >= 0)[0]
        assert torch.equal(gP[self.tokrows], self.C["kept"])
        self.n0 = t0.shape[0]
        self.snap, self.plen = pz.build_prefix(mdl, t0, self.visP)
        self.rg = pz.peek(mdl, self.snap, self.plen, tg[:ng], self.n0 + self.tokrows, ELL)[0] if VARIANT == "rel" else None
        torch.cuda.synchronize()
        self.ms = 1000 * (time.perf_counter() - t)


def pnz_answer(sc, pre, t1, nq, K, ng, info):
    """the chosen configuration; returns (answer, rows appended after the prefix (for the one-shot check))"""
    C, V = pre.C, sc["V"]
    keep_all = VARIANT == "after"
    r, cache = pz.peek(mdl, pre.snap, pre.plen, t1[:nq], pre.n0 + pre.tokrows, ELL, keep_all_layers=keep_all)
    if VARIANT == "after":
        Qn = K - pre.P - 12
    elif VARIANT == "rel":
        Qn = K - pre.P - 12 - tax(nq) - tax(ng)
        r = r / pre.rg.clamp_min(1e-12)
    else:
        Qn = K - pre.P - 12 - tax(nq)
    qc = pz.waterfill(r, C["n"], C["s2"], Qn, GAMMA)
    gz = C["vidx"][pz.zoom_tokens(C["Z"], C["cell"], C["med"], qc)]
    qemb, nlq = pz.q_block(sc["proj"], lab.newline, gz, V)
    if VARIANT == "after":
        rows, start = torch.cat([qemb, t1[nq:]], 0), pre.plen + nq
        macs = pz.macs_chunk(pre.plen, 0, NL) + pz.macs_chunk(nq, pre.plen, NL) + pz.macs_chunk(rows.shape[0], start, NL)
    else:
        rows, start = torch.cat([qemb, t1], 0), pre.plen
        cache = vda.resume_cache(pre.snap, NL)
        macs = (pz.macs_chunk(pre.plen, 0, NL) + pz.macs_chunk(nq, pre.plen, ELL) + pz.macs_chunk(rows.shape[0], start, NL)
                + (pz.macs_chunk(ng, pre.plen, ELL) if VARIANT == "rel" else 0))
    h = mdl.norm(pz.run_chunk(mdl, rows[None], start, cache))[:, -1]
    lp = F.log_softmax(lab.model.lm_head(h).float()[0], -1)
    ans = decode(cache, h, start + rows.shape[0] - 1)
    info.update(P=pre.P, Q=int(gz.numel()), cells=int((qc > 0).sum()), q_newlines=nlq, macs=macs, lp=lp)
    return ans, (t1[:nq] if VARIANT == "after" else None, qemb)


def plan_cut16(gidx, qr, n0, B):
    cand = torch.where(gidx >= 0)[0]

    def ch(layer, h, pos):
        A_, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        s = torch.full((gidx.numel(),), vda.DROPPED, dtype=torch.long, device=dev)
        s[cand[torch.topk(tl.cora_score(A_)[0], B).indices]] = vda.ACTIVE
        return s
    return dict(e=16, d=16, after_d="keep", choose=ch)


# ------------------------------------------------------------------------------------------------ pre-check
def load_rows(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if not r.get("_summary"):
            rows[r["question_id"]] = r["res"]
    return rows


CB = 787 if ds == "scanqa" else 700
ref_single = load_rows(f"results/emq/diem/xd_{ds}_{CB}.jsonl")
ref_c3 = load_rows(f"results/emq/cut3d/c3_{ds}.jsonl")
sid0 = anns[0]["scene_id"]
sc = lab.load_scene(os.path.join(frames_root, sid0))
V = sc["V"]
_, tg = lab.prompt_parts(GENERIC, V)
NG = qrows_count(GENERIC, V)
chk = []
for i, x in enumerate([y for y in anns if y["scene_id"] == sid0][:3]):
    q = question_of(x)
    t0, t1 = lab.prompt_parts(q, V)
    n0, nq = t0.shape[0], qrows_count(q, V)
    mask = diem(sc, CB, 0)[0]
    vis, gidx = lab.visual_blocks(sc, mask)
    _, ans = one_shot(torch.cat([t0, vis, t1], 0))
    r0 = ref_single[x["question_id"]][f"{A}@{CB}"]
    chk.append(dict(qid=x["question_id"], path="single", ok=shash(torch.where(mask.reshape(-1))[0]) == r0["sel_hash"] and ans == r0["answer"],
                    ans=ans, ref=r0["answer"]))
    for K in budgets:
        M, B = tl.compute_M(K, NL, 16, 0.5)
        mask = diem(sc, M, 0)[0]
        vis, gidx = lab.visual_blocks(sc, mask)
        _, ans = one_shot(torch.cat([t0, vis, t1], 0), n0, vis.shape[0], gidx >= 0,
                          plan_cut16(gidx, n0 + vis.shape[0] + torch.arange(nq, device=dev), n0, B))
        ref = ref_c3[x["question_id"]][f"cora16@{K}"]["answer"]
        chk.append(dict(qid=x["question_id"], path=f"cora16@{K}", ok=ans == ref, ans=ans, ref=ref))
    if i == 0:
        K = budgets[-1]
        pre = Prefix(sc, K, 0, t0, tg, NG)
        info = {}
        ans, (qrows_after, qemb) = pnz_answer(sc, pre, t1, nq, K, NG, info)
        seq = [t0, pre.visP] + ([qrows_after, qemb, t1[nq:]] if VARIANT == "after" else [qemb, t1])
        lp1, _ = one_shot(torch.cat(seq, 0))
        klv = float((lp1.exp() * (lp1 - info["lp"])).sum())
        chk.append(dict(qid=x["question_id"], path="pnz chunked == one-shot", ok=klv < 1e-3, kl=klv, ans=ans))
    for c in chk:
        if not c.get("printed"):
            c["printed"] = True
            print("precheck", json.dumps({k: v for k, v in c.items() if k != "printed"}), flush=True)
assert all(c["ok"] for c in chk), "pre-check failed"
print("PRECHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------ main loop
os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = {json.loads(line)["question_id"] for line in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, seeds {seeds}, out {mine.out}", flush=True)
cur, PRE, t_start, nqd = None, {}, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        cur, PRE = x["scene_id"], {}
    V = sc["V"]
    t0, t1 = lab.prompt_parts(q, V)
    nq = qrows_count(q, V)
    rec = {"question_id": qid, "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        ms_single = pz.macs_chunk(t0.shape[0] + K + 12 + t1.shape[0], 0, NL)
        for s in seeds:
            if (K, s) not in PRE:
                PRE[(K, s)] = Prefix(sc, K, s, t0, tg, NG)
            pre = PRE[(K, s)]
            info = {}
            torch.cuda.synchronize()
            t = time.perf_counter()
            ans, _ = pnz_answer(sc, pre, t1, nq, K, NG, info)
            torch.cuda.synchronize()
            rec["res"]["pnz" + (f":seed={s}" if s else "") + f"@{K}"] = dict(
                answer=ans, ok=L.em_ok(ans, gts), config=CHOSEN, gate_override=bool(mine.config), P=info["P"], Q=info["Q"],
                cells=info["cells"], q_newlines=info["q_newlines"],
                macs_ratio=round(info["macs"] / ms_single, 4), t_prefix=round(pre.ms, 1), t_gen=round(1000 * (time.perf_counter() - t), 1))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nqd += 1
    if nqd % 50 == 0:
        print(f"{nqd + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nqd:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
