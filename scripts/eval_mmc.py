"""
Question-weighted minimax coverage with a proxy probe (user-approved in-LLM track, probe pass approved 2026-12-07;
math: docs/mmc_math.md).

  1 proxies  the report's DIEM (seed s) keeps P = round(K/2) tokens; every valid scene token belongs to its nearest
             proxy in the joint space z = [3D; layer-0 decoder feature] (Voronoi cell)
  2 probe    LLM layers 0-15 on [system; P proxies; question]; r_proxy = mean question attention at layer 16
  3 relevance  r_j = r_proxy(j) for every valid token, 3D-diffused (EMQ defaults sigma = 0.5 m, eta = 0.5), mean 1;
             weight w_j = (floor + r_j)^(1/4)   (k-center density ~ w^d; d = 2 for surfaces gives density ~ r^(1/2),
             the distortion-optimal high-resolution density for relevance-weighted squared error)
  4 select   weighted farthest-first traversal (greedy weighted k-center) over all valid tokens in 3D:
             S <- S + argmax_j w_j min_{s in S} ||p_j - p_s||, start at the most relevant token, isolated tokens
             (top 2% 3D nearest-neighbour distance) excluded. (A first version ran it in z; the check showed it
             spreads tokens in appearance and leaves larger 3D gaps than DIEM, so coverage is measured in 3D.)
  5 answer   fresh forward + greedy decode on the K2 selected tokens
  compute    28 K2 + 16 (P + 12 + n_text) = 28 K   (the probe's text and newline tokens are counted)
  keys       mmc[:seed=s]@K   the method
             mmc_u@K          ablation: uniform weights, K tokens, no probe (3D farthest-point coverage)
--mode check: 3 scenes per dataset, no answers: K2, covering radius (3D p90 / max) and relevance concentration for
              DIEM (K), mmc_u (K), mmc (K2); selection time.
--mode test : full split, pre-check (single-stage path = report runs), keys above.
"""
import argparse
import hashlib
import json
import os
import statistics as st
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="test")
ap.add_argument("--budgets", default="")
ap.add_argument("--seeds", default="0")
ap.add_argument("--out", default="")
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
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
NT, NL, H, KVH, HD = L.NTOK, len(lab.model.model.layers), lab.H, lab.KVH, lab.HD
ELL, TRIM, EXP = 16, 0.02, 0.25
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"


def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def diem(sc, K, seed):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, K, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    return mask, sp, spd


def scene_geometry(sc):
    """joint space z of all valid tokens (independent of the budget) and the isolated-token mask"""
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=700)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    Z, vidx, p = spd["Z"].float(), sp["vidx"], sp["p"].float()
    # isolated tokens in 3D (stray depth points): top TRIM of the nearest-neighbour distance
    nn = torch.cat([torch.cdist(p[i:i + 2048], p).topk(2, largest=False).values[:, 1] for i in range(0, p.shape[0], 2048)])
    iso = nn > torch.quantile(nn, 1 - TRIM)
    return dict(Z=Z, vidx=vidx, p=p, iso=iso)


def wfps(Z, w, k, excl):
    """greedy weighted k-center (farthest-first on w_j * d(j, S)); device-side, no host sync in the loop"""
    n = Z.shape[0]
    k = min(k, int((~excl).sum()))
    sel = torch.empty(k, dtype=torch.long, device=Z.device)
    taken = excl.clone()
    j = torch.where(taken, torch.full_like(w, -1.0), w).argmax()
    dmin = torch.full((n,), float("inf"), device=Z.device)
    for i in range(k):
        sel[i] = j
        taken[j] = True
        dmin = torch.minimum(dmin, (Z - Z[j]).pow(2).sum(1))
        j = torch.where(taken, torch.full_like(w, -1.0), w * dmin.sqrt()).argmax()
    return sel


def question_rows(question, V, n0, nv):
    import copy
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    t1 = ids[int(pos[-1]) + 1:]
    return n0 + nv + torch.arange(int(torch.where(t1 == 151645)[0][0]), device=dev)


def probe(t0, vis, t1, q, V):
    """layers 0..15 on [system; proxies; question]; mean question attention on the visual rows at layer 16"""
    emb = torch.cat([t0, vis, t1], 0)
    n0, nv = t0.shape[0], vis.shape[0]
    h = emb[None]
    pos = torch.arange(emb.shape[0], device=dev)[None]
    cache = DynamicCache()
    for li in range(ELL):
        h = lab.model.model.layers[li](h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    A_, _ = tl.question_attention(lab.model.model.layers[ELL], h, pos, question_rows(q, V, n0, nv),
                                  n0 + torch.arange(nv, device=dev), H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
    return A_.mean((0, 1))


def answer(t0, vis, t1):
    return lab.answer_fresh(t0, vis, t1)[0]


def mmc_select(sc, geo, t0, t1, q, K, seed, info=None):
    """the method: returns a (V, NT) mask of K2 tokens"""
    V = sc["V"]
    P = int(round(K / 2))
    n_text = t0.shape[0] + t1.shape[0]
    K2 = int(round(K - ELL * (P + V + n_text) / NL))
    torch.cuda.synchronize()
    t = time.perf_counter()
    pm, _, _ = diem(sc, P, seed)
    vis, gidx = lab.visual_blocks(sc, pm)
    att = probe(t0, vis, t1, q, V)                                        # per visual row (incl. newlines)
    tokrow = torch.where(gidx >= 0)[0]
    loc = torch.full((V * NT,), -1, dtype=torch.long, device=dev)
    loc[geo["vidx"]] = torch.arange(geo["vidx"].numel(), device=dev)
    prox_local = loc[gidx[tokrow]]                                        # proxies as local indices
    r_prox = att[tokrow]
    Z = geo["Z"]
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[prox_local]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    r = r_prox[near]
    r = r / r.mean().clamp_min(1e-30)
    r = em.diffuse_3d(r, geo["p"], a.sigma, a.eta)
    r = r / r.mean().clamp_min(1e-30)
    w = (a.floor + r).pow(EXP)
    sel = wfps(geo["p"], w, K2, geo["iso"])                              # minimax coverage in 3D
    m = torch.zeros(V * NT, dtype=torch.bool, device=dev)
    m[geo["vidx"][sel]] = True
    torch.cuda.synchronize()
    if info is not None:
        info.update(P=P, K2=K2, ms=round(1000 * (time.perf_counter() - t), 1), r=r, w=w, sel=sel)
    return m.view(V, NT)


def mmc_u_select(sc, geo, K):
    sel = wfps(geo["p"], torch.ones(geo["p"].shape[0], device=dev), K, geo["iso"])
    m = torch.zeros(sc["V"] * NT, dtype=torch.bool, device=dev)
    m[geo["vidx"][sel]] = True
    return m.view(sc["V"], NT), sel


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def cover_stats(geo, sel):
    P3 = geo["p"]
    d = torch.cat([torch.cdist(P3[i:i + 4096], P3[sel]).min(1).values for i in range(0, P3.shape[0], 4096)])
    return float(torch.quantile(d, 0.9)), float(d.max())


# =============================================================================================== check
if mine.mode == "check":
    out = []
    for ds, js, fr, K in (("sqa", "data/SQA/SQA_test.json", "data/scannetv2/SQA_uniform12", 700),
                          ("scanqa", "data/ScanQA/ScanQA_v1.0_val.json", "data/scannetv2/ScanQA_uniform12", 787)):
        anns = json.load(open(js))
        sids = sorted({x["scene_id"] for x in anns})[::40][:3]
        for sid in sids:
            sc = lab.load_scene(os.path.join(fr, sid))
            geo = scene_geometry(sc)
            x = [y for y in anns if y["scene_id"] == sid][0]
            q = question_of(x)
            t0, t1 = lab.prompt_parts(q, sc["V"])
            info = {}
            mmc_select(sc, geo, t0, t1, q, K, 0, info)
            dm, sp, spd = diem(sc, K, 0)
            loc = torch.full((sc["V"] * NT,), -1, dtype=torch.long, device=dev)
            loc[geo["vidx"]] = torch.arange(geo["vidx"].numel(), device=dev)
            d_sel = loc[torch.where(dm.reshape(-1))[0]]
            torch.cuda.synchronize()
            t = time.perf_counter()
            _, u_sel = mmc_u_select(sc, geo, K)
            torch.cuda.synchronize()
            t_u = 1000 * (time.perf_counter() - t)
            r = info["r"]
            top = r >= torch.quantile(r, 0.9)                                  # top-10% relevance region
            share = lambda s: float(top[s].float().mean())
            rec = dict(ds=ds, scene=sid, K=K, P=info["P"], K2=info["K2"], ms_mmc=info["ms"], ms_mmc_u=round(t_u, 1),
                       w_ratio_p99_p1=float(torch.quantile(info["w"], 0.99) / torch.quantile(info["w"], 0.01)),
                       share_top10=dict(diem=share(d_sel), mmc_u=share(u_sel), mmc=share(info["sel"])),
                       cover_p90_max=dict(diem=cover_stats(geo, d_sel), mmc_u=cover_stats(geo, u_sel), mmc=cover_stats(geo, info["sel"])))
            out.append(rec)
            print(json.dumps(rec), flush=True)
    os.makedirs("results/mmc", exist_ok=True)
    json.dump(out, open("results/mmc/check.json", "w"), indent=1)
    print("CHECK DONE")
    sys.exit(0)

# =============================================================================================== test
budgets = [int(x) for x in mine.budgets.split(",")]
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
CB = 787 if a.dataset == "scanqa" else 700
ref = {}
for line in open(f"results/emq/diem/xd_{'scanqa' if a.dataset == 'scanqa' else 'sqa'}_{CB}.jsonl"):
    r = json.loads(line)
    if not r.get("_summary"):
        ref[r["question_id"]] = r["res"]
sc = lab.load_scene(os.path.join(frames_root, anns[0]["scene_id"]))
ok_all = True
for x in [y for y in anns if y["scene_id"] == anns[0]["scene_id"]][:3]:
    t0, t1 = lab.prompt_parts(question_of(x), sc["V"])
    m, _, _ = diem(sc, CB, 0)
    vis, _ = lab.visual_blocks(sc, m)
    ans = answer(t0, vis, t1)
    r0 = ref[x["question_id"]][f"{A}@{CB}"]
    ok = shash(torch.where(m.reshape(-1))[0]) == r0["sel_hash"] and ans == r0["answer"]
    ok_all &= ok
    print("precheck", x["question_id"], ok, ans, r0["answer"], flush=True)
assert ok_all, "single-stage path does not reproduce the report"
print("PRECHECK PASS", flush=True)

os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = {json.loads(l)["question_id"] for l in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, seeds {seeds}, out {mine.out}", flush=True)
cur, t_start, nq = None, time.time(), 0
for x in anns:
    if x["question_id"] in done:
        continue
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        geo = scene_geometry(sc)
        cur, ucache = x["scene_id"], {}
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    t0, t1 = lab.prompt_parts(q, sc["V"])
    rec = {"question_id": x["question_id"], "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        for s in seeds:
            info = {}
            m = mmc_select(sc, geo, t0, t1, q, K, s, info)
            vis, _ = lab.visual_blocks(sc, m)
            ans = answer(t0, vis, t1)
            rec["res"]["mmc" + (f":seed={s}" if s else "") + f"@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts), P=info["P"],
                                                                              K2=info["K2"], kept=int(m.sum()), ms=info["ms"])
        if 0 in seeds:
            if K not in ucache:
                ucache[K] = mmc_u_select(sc, geo, K)[0]
            vis, _ = lab.visual_blocks(sc, ucache[K])
            ans = answer(t0, vis, t1)
            rec["res"][f"mmc_u@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts), kept=int(ucache[K].sum()))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nq += 1
    if nq % 50 == 0:
        print(f"{nq + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nq:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
