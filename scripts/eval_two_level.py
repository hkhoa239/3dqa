"""
Two-level track, step 2: test-split accuracy of the question-free two-level method chosen by the label-free check
(results/two_level/phase2_summary.json, config L16:gf1), 3 seeds, at CORA's budgets. User-approved 2026-12-03.

  level 1  DIEM (the report's seed version, seed s) keeps M tokens before the LLM
  level 2  before decoder layer 16, the question-free truncated transport cut (greedy facility location in the joint
           space [3D point; layer-16 keys and values], masses = level-1 transported mass, tau = 1 x NN scale) keeps
           B = M/2 tokens (fl_greedy_fast, identical to the screened cut on 64/64 real cases); layers 16-27 run on B
  compute  16 M + 12 B = 28 K (CORA Eq. 1, r = 1/2): the LLM compute of K tokens through all 28 layers
  key      tl16:gf1[:seed=s]@K
Optionally (--single K,...) the report's single-stage method at extra budgets, under the report's key
(wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4[:seed=s]@K), through the same manual layer loop.
Pre-check (aborts on mismatch): on the first scene, the single-stage path reproduces the report's accuracy runs (same
selection hash and answer) at an existing budget.
Usage: python scripts/eval_two_level.py --budgets 394,787,1225,2012 --single 394 --out results/emq/two_level/tl_scanqa.jsonl
       python scripts/eval_two_level.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700,1487,2274 ...
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--budgets", required=True)
ap.add_argument("--single", default="")
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--ell", type=int, default=16)
ap.add_argument("--r", type=float, default=0.5)
ap.add_argument("--c", type=float, default=1.0)
ap.add_argument("--out", required=True)
ap.add_argument("--check_budget", type=int, default=0, help="existing report budget for the pre-check (default 787 / 700)")
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import fl_greedy_fast as ff  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
ff._load()
NT, NL = L.NTOK, len(lab.model.model.layers)
KVH, HD = lab.KVH, lab.HD
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
TLK = f"tl{mine.ell}:gf{mine.c:g}" + ("" if mine.r == 0.5 else f":r={mine.r:g}")
budgets = [int(x) for x in mine.budgets.split(",")]
singles = [int(x) for x in mine.single.split(",") if x]
seeds = [int(x) for x in mine.seeds.split(",")]

if a.dataset == "scanqa":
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


def level1(sc, K, seed):
    """the report's DIEM at budget K (seed) -> mask, level-1 transported mass and 3D point per global token, ms"""
    torch.cuda.synchronize()
    t = time.perf_counter()
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    w = weights(sp)
    mask = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - t)
    vidx, Z = sp["vidx"], spd["Z"]
    loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask.reshape(-1))[0]
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[loc[kept]]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    mass = torch.zeros(sc["V"] * NT, device=dev)
    mass[kept] = torch.zeros(kept.numel(), device=dev).index_add_(0, near, w.float())
    P = torch.zeros(sc["V"] * NT, 3, device=dev)
    P[vidx] = sp["p"].float()
    return mask, mass, P, ms


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def prefill(emb, n0, nv, ell=None, selector=None):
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


def answer(t0, vis, t1, ell=None, selector=None):
    torch.cuda.synchronize()
    t = time.perf_counter()
    cache, h, last = prefill(torch.cat([t0, vis, t1], 0), t0.shape[0], vis.shape[0], ell, selector)
    ans = decode(cache, h, last)
    torch.cuda.synchronize()
    return ans, 1000 * (time.perf_counter() - t)


def cut_selector(gidx, mass, P, B, info):
    cand = torch.where(gidx >= 0)[0]
    nlr = torch.where(gidx < 0)[0]
    m_c, P_c = mass[gidx[cand]].clamp_min(1e-12), P[gidx[cand]]

    def sel(layer, h, pos):
        torch.cuda.synchronize()
        t = time.perf_counter()
        Z = tl.joint_space(P_c, tl.visual_kv(layer, h, info["n0"] + cand, KVH, HD))
        keep = ff.fl_greedy_fast(Z, m_c, B, mine.c)
        rows = torch.sort(torch.cat([cand[keep], nlr])).values
        torch.cuda.synchronize()
        info["ms_cut"] = 1000 * (time.perf_counter() - t)
        info["kept_hash"] = shash(gidx[cand[keep]].sort().values)
        return rows

    return sel


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


# ------------------------------------------------------------------------------------------------ pre-check
CB = mine.check_budget or (787 if a.dataset == "scanqa" else 700)
ref_rows = {}
for line in open(f"results/emq/diem/xd_{'scanqa' if a.dataset == 'scanqa' else 'sqa'}_{CB}.jsonl"):
    r = json.loads(line)
    if not r.get("_summary"):
        ref_rows[r["question_id"]] = r["res"]
sid0 = anns[0]["scene_id"]
sc = lab.load_scene(os.path.join(frames_root, sid0))
chk = []
for x in [y for y in anns if y["scene_id"] == sid0][:3]:
    t0, t1 = lab.prompt_parts(question_of(x), sc["V"])
    for s in seeds:
        k = A + (f":seed={s}" if s else "") + f"@{CB}"
        if k not in ref_rows.get(x["question_id"], {}):
            continue
        mask, _, _, _ = level1(sc, CB, s)
        vis, _ = lab.visual_blocks(sc, mask)
        ans, _ = answer(t0, vis, t1)
        ref = ref_rows[x["question_id"]][k]
        chk.append(dict(qid=x["question_id"], seed=s, hash_ok=shash(torch.where(mask.reshape(-1))[0]) == ref.get("sel_hash"),
                        ans_ok=ans == ref["answer"], ans=ans, ref=ref["answer"]))
        print("precheck", json.dumps(chk[-1]), flush=True)
assert chk and all(c["hash_ok"] and c["ans_ok"] for c in chk), "pre-check failed: single-stage path does not reproduce the report"
print("PRECHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------ main loop
os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = set()
if os.path.exists(mine.out):
    done = {json.loads(line)["question_id"] for line in open(mine.out)}
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, single {singles}, seeds {seeds}, key {TLK}, out {mine.out}", flush=True)
cur, L1, t_start, nq = None, {}, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    sid = x["scene_id"]
    if sid != cur:
        sc = lab.load_scene(os.path.join(frames_root, sid))
        cur, L1 = sid, {}
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    t0, t1 = lab.prompt_parts(q, sc["V"])
    rec = {"question_id": qid, "scene_id": sid, "question": q, "gts": gts, "res": {}}
    for K in budgets:
        M, B = tl.compute_M(K, NL, mine.ell, mine.r)
        for s in seeds:
            if (M, s) not in L1:
                L1[(M, s)] = level1(sc, M, s)
            mask, mass, P, ms1 = L1[(M, s)]
            vis, gidx = lab.visual_blocks(sc, mask)
            info = {"n0": t0.shape[0]}
            ans, ms_gen = answer(t0, vis, t1, mine.ell, cut_selector(gidx, mass, P, B, info))
            rec["res"][TLK + (f":seed={s}" if s else "") + f"@{K}"] = dict(
                answer=ans, ok=L.em_ok(ans, gts), M=M, B=B, t_l1=round(ms1, 2), t_cut=round(info["ms_cut"], 2),
                t_gen=round(ms_gen, 1), l1_hash=shash(torch.where(mask.reshape(-1))[0]), kept_hash=info["kept_hash"])
    for K in singles:
        for s in seeds:
            if (K, s) not in L1:
                L1[(K, s)] = level1(sc, K, s)
            mask, _, _, ms1 = L1[(K, s)]
            vis, _ = lab.visual_blocks(sc, mask)
            ans, ms_gen = answer(t0, vis, t1)
            rec["res"][A + (f":seed={s}" if s else "") + f"@{K}"] = dict(
                answer=ans, ok=L.em_ok(ans, gts), kept=int(mask.sum()), t_sel=round(ms1, 2), t_gen=round(ms_gen, 1),
                sel_hash=shash(torch.where(mask.reshape(-1))[0]))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nq += 1
    if nq % 50 == 0:
        el = time.time() - t_start
        print(f"{nq + len(done)}/{len(anns)} questions, {el / nq:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
