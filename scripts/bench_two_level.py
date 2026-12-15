"""
Latency benchmark for the two-level track (NO reuse: every question pays each method's full cost), ~100 questions
evenly spaced over the test split, idle GPU. Methods, all decoded by the same manual layer loop + greedy decode
(bit-identical to the accuracy runs' decoder, results/two_level/precheck.json):
  CoVeR     released selector (patch_xyz + voxel skeleton + FPS), K tokens through all layers
  DIEM      the report's method, low-latency path (DIEM-exact+dynvox-fast of bench_time_diem.py), K tokens
  TwoLevel  DIEM low-latency path at M = 28K/22, level-1 transported mass, then before layer 16 the question-free
            truncated transport cut (fl_greedy_fast) to B = M/2; layers 16-27 on B (same LLM compute as K)
Per method and budget: selection ms (before the LLM), cut ms (inside the forward, TwoLevel only), prefill ms
(includes the cut), time to first token = vision + selection + prefill, decode ms, total.
Checks before timing (first picked question): CoVeR and DIEM selections equal the accuracy-run path; TwoLevel's
level-1 selection and kept set equal the test run's l1_hash / kept_hash (results/emq/two_level/tl_{ds}.jsonl).
usage: python scripts/bench_two_level.py --dataset sqa|scanqa --budgets 350,700,1487,2274 --n 100
"""
import hashlib
import json
import os
import statistics as stt
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


N_Q = int(arg("--n", 100))
DS = arg("--dataset", "sqa")
BUDGETS = [int(x) for x in arg("--budgets", "350,700,1487,2274").split(",")]
WARM = int(arg("--warmup", 3))
OUT = arg("--out", f"results/timing/bench_tl_{DS}")
JSON = {"sqa": "data/SQA/SQA_test.json", "scanqa": "data/ScanQA/ScanQA_v1.0_val.json"}[DS]
FRAMES = {"sqa": "data/scannetv2/SQA_uniform12", "scanqa": "data/scannetv2/ScanQA_uniform12"}[DS]
sys.argv = ["emq_lab.py", "--dataset", DS, "--json_path", JSON, "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import fl_greedy_fast as ff  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
ev, dev = lab.ev, lab.dev
lab.diem_metric(1024)
ff._load()
NT, NL, KVH, HD = L.NTOK, len(lab.model.model.layers), lab.KVH, lab.HD
ELL = 16
METHODS = ["CoVeR", "DIEM", "TwoLevel"]


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def load_raw(scene_dir):
    from PIL import Image
    cps = ev.list_first_n_frames(os.path.join(scene_dir, "color"))
    dps = ev.list_first_n_frames(os.path.join(scene_dir, "depth"))
    pps = ev.list_first_n_frames(os.path.join(scene_dir, "pose"))
    imgs = [ev.load_image(p).to(dtype=torch.float16, device=dev) for p in cps]
    size0 = Image.open(cps[0]).size
    return imgs, [ev.load_depth(d) for d in dps], [ev.load_pose(p) for p in pps], ev.build_intrinsic(scene_dir, size0)


def vision(imgs):
    images = torch.stack(imgs, 0)
    vt = lab.model.get_model().get_vision_tower()(images)
    return images, vt, lab.model.get_model().mm_projector(vt)


def geo_ours(images, depths, poses, intrinsic, V):
    """identical to Lab.load_scene's geometry (bench_time_diem.geo_ours)"""
    G, P = L.GRID, L.PATCH
    xyz = torch.zeros(V, NT, 3, device=dev)
    frac = torch.zeros(V, NT, device=dev)
    Hc = G * P
    for b in range(V):
        world = lab.model.compute_projection(intrinsic, depths[b], poses[b])[:Hc, :Hc]
        ok = (depths[b][:Hc, :Hc] > 0).float()
        cnt = ok.reshape(G, P, G, P).sum((1, 3))
        s = (world * ok[..., None]).reshape(G, P, G, P, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NT, 3)
        frac[b] = (cnt / (P * P)).reshape(NT)
    pix = images[:, :, :Hc, :Hc].float().reshape(V, 3, G, P, G, P)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NT)
    valid = (frac >= a.valid_frac) & ~is_pad & torch.isfinite(xyz).all(-1)
    return L.fill_holes(xyz, valid, ~is_pad)


def diem_fast(sc, K):
    """the report's method, low-latency path (bench_time_diem DIEM-exact+dynvox-fast); also returns (sp, spd, w)"""
    sp = lab.space(sc, 1, 0.0, a.voxel, avox=0.4, K=K, fast=True)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = r / r.mean().clamp_min(1e-12)
    w = sp["wcov"] * (a.floor + r).pow(a.gamma)
    m, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=spd, seed=0, revive_impl="graph_lazy")
    return m, sp, spd, w


def select(method, raw, images, vt, proj, K):
    imgs, depths, poses, intrinsic = raw
    V = vt.shape[0]
    if method == "CoVeR":
        sc = dict(V=V, proj=proj, xyz_cover=lab.model.patch_xyz(intrinsic, L.PATCH, depths, poses).to(dev))
        return L.cover_mask(lab, sc, K), sc
    xyz_f, valid_f = geo_ours(images, depths, poses, intrinsic, V)
    sc = dict(V=V, vt=vt, proj=proj, geo={1: (xyz_f, valid_f)}, spaces={})
    if method == "DIEM":
        return diem_fast(sc, K)[0], sc
    M, B = tl.compute_M(K, NL, ELL, 0.5)
    m, sp, spd, w = diem_fast(sc, M)
    vidx, Z = sp["vidx"], spd["Z"]
    loc = torch.full((V * NT,), -1, dtype=torch.long, device=dev)
    loc[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(m.reshape(-1))[0]
    near = torch.cat([torch.cdist(Z[i:i + 4096], Z[loc[kept]]).argmin(1) for i in range(0, Z.shape[0], 4096)])
    mass = torch.zeros(V * NT, device=dev)
    mass[kept] = torch.zeros(kept.numel(), device=dev).index_add_(0, near, w.float())
    P = torch.zeros(V * NT, 3, device=dev)
    P[vidx] = sp["p"].float()
    sc["tl"] = (mass, P, B)
    return m, sc


def run(t0, vis, t1, gidx=None, tlinfo=None):
    """prefill (with the layer-16 cut when tlinfo is given) + greedy decode; returns answer and timings (ms)"""
    info = {}
    n0, nv = t0.shape[0], vis.shape[0]
    emb = torch.cat([t0, vis, t1], 0)
    s0 = sync()
    mdl = lab.model.model
    h = emb[None]
    pos = torch.arange(emb.shape[0], device=dev)[None]
    cache = DynamicCache()
    for li, layer in enumerate(mdl.layers):
        if tlinfo is not None and li == ELL:
            c0 = sync()
            mass, P, B = tlinfo
            cand = torch.where(gidx >= 0)[0]
            nlr = torch.where(gidx < 0)[0]
            Z = tl.joint_space(P[gidx[cand]], tl.visual_kv(layer, h, n0 + cand, KVH, HD))
            keep = ff.fl_greedy_fast(Z, mass[gidx[cand]].clamp_min(1e-12), B, 1.0)
            rows = torch.sort(torch.cat([cand[keep], nlr])).values
            idx = torch.cat([torch.arange(n0, device=dev), n0 + rows, torch.arange(n0 + nv, emb.shape[0], device=dev)])
            h, pos = h[:, idx], pos[:, idx]
            info["cut_ms"] = 1e3 * (sync() - c0)
            info["kept_hash"] = shash(gidx[cand[keep]].sort().values)
        h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    hl = mdl.norm(h)[:, -1]
    logits = lab.model.lm_head(hl).float()[0]
    tok = int(logits.argmax())
    s1 = sync()
    gen, nxt = [], int(pos[0, -1])
    while tok not in (151645, 151643) and len(gen) < 128:
        gen.append(tok)
        out = lab.model.model(inputs_embeds=lab.embed(torch.tensor([[tok]], device=dev)), past_key_values=cache,
                              position_ids=torch.tensor([[nxt + 1]], device=dev), use_cache=True)
        nxt += 1
        logits = lab.model.lm_head(out[0][:, -1]).float()[0]
        ids = torch.tensor(sorted(set(gen)), device=dev)
        s_ = logits[ids]
        logits[ids] = torch.where(s_ < 0, s_ * 1.05, s_ / 1.05)
        tok = int(logits.argmax())
    s2 = sync()
    info.update(prefill_ms=1e3 * (s1 - s0), decode_ms=1e3 * (s2 - s1))
    return lab.tok.decode(gen, skip_special_tokens=True), info


anns = json.load(open(JSON))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])
pick = [round(i * (len(anns) - 1) / (N_Q - 1)) for i in range(N_Q)]
warm = [pick[0] + 1 + j for j in range(WARM)]


def qtext(x):
    sit = (x.get("situation") or "").strip()
    return (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()


# ---- checks against the accuracy runs (first picked question)
x0 = anns[pick[0]]
acc = {}
for fn, kind in ((f"results/emq/two_level/tl_{DS}.jsonl", "tl"),) + tuple(
        (f"results/emq/diem/xd_{DS}_{K}.jsonl", "xd") for K in BUDGETS):
    if os.path.exists(fn):
        for line in open(fn):
            r = json.loads(line)
            if r.get("question_id") == x0["question_id"]:
                acc.update(r["res"])
sc_ref = lab.load_scene(os.path.join(FRAMES, x0["scene_id"]))
raw0 = load_raw(os.path.join(FRAMES, x0["scene_id"]))
images0, vt0, proj0 = vision(raw0[0])
t0_, t1_ = lab.prompt_parts(qtext(x0), vt0.shape[0])
checks = {}
for K in BUDGETS:
    m, _ = select("CoVeR", raw0, images0, vt0, proj0, K)
    checks[f"CoVeR@{K}"] = bool(torch.equal(m, L.cover_mask(lab, sc_ref, K)))
    m, _ = select("DIEM", raw0, images0, vt0, proj0, K)
    k = f"wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4@{K}"
    if k in acc:
        checks[f"DIEM@{K}"] = shash(torch.where(m.reshape(-1))[0]) == acc[k].get("sel_hash")
    m, sc = select("TwoLevel", raw0, images0, vt0, proj0, K)
    k = f"tl16:gf1@{K}"
    if k in acc:
        vis, gidx = lab.visual_blocks(sc, m)
        ans, info = run(t0_, vis, t1_, gidx, sc["tl"])
        checks[f"TwoLevel-l1@{K}"] = shash(torch.where(m.reshape(-1))[0]) == acc[k]["l1_hash"]
        checks[f"TwoLevel-kept@{K}"] = info["kept_hash"] == acc[k]["kept_hash"]
        checks[f"TwoLevel-answer@{K}"] = ans == acc[k]["answer"]
print("CHECKS", checks, flush=True)
assert checks and all(checks.values()), "benchmark path differs from the accuracy runs"
del sc_ref

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT + ".jsonl", "w")
rows = []
for qi, idx in enumerate(warm + pick):
    x = anns[idx]
    q = qtext(x)
    s0 = time.perf_counter()
    raw = load_raw(os.path.join(FRAMES, x["scene_id"]))
    s1 = sync()
    images, vt, proj = vision(raw[0])
    s2 = sync()
    rec = dict(question_id=x["question_id"], scene_id=x["scene_id"], warmup=qi < len(warm),
               disk_ms=1e3 * (s1 - s0), vision_ms=1e3 * (s2 - s1), res={})
    t0_, t1_ = lab.prompt_parts(q, vt.shape[0])
    for K in BUDGETS:
        for mth in METHODS:
            c0 = sync()
            m, sc = select(mth, raw, images, vt, proj, K)
            c1 = sync()
            vis, gidx = lab.visual_blocks(sc, m)
            ans, info = run(t0_, vis, t1_, gidx, sc.get("tl"))
            e = dict(sel_ms=1e3 * (c1 - c0), **{k: v for k, v in info.items() if k != "kept_hash"}, answer=ans)
            e["ttft_ms"] = rec["vision_ms"] + e["sel_ms"] + e["prefill_ms"]
            e["total_ms"] = e["ttft_ms"] + e["decode_ms"]
            rec["res"][f"{mth}@{K}"] = e
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    if not rec["warmup"]:
        rows.append(rec)
    if (qi + 1) % 10 == 0:
        print(f"[{qi + 1}/{len(warm) + len(pick)}]", flush=True)

summ = dict(n=len(rows), budgets=BUDGETS, checks=checks, vision_ms=stt.median(r["vision_ms"] for r in rows), methods={})
print(f"\n{DS}: median ms over {len(rows)} questions (vision {summ['vision_ms']:.1f} ms, shared)")
print("| budget | method | selection | cut | prefill | time to first token | decode | total |\n|---|---|---|---|---|---|---|---|")
for K in BUDGETS:
    for mth in METHODS:
        v = [r["res"][f"{mth}@{K}"] for r in rows]
        md = {k: stt.median(e[k] for e in v) for k in ("sel_ms", "prefill_ms", "ttft_ms", "decode_ms", "total_ms")}
        if mth == "TwoLevel":
            md["cut_ms"] = stt.median(e["cut_ms"] for e in v)
        summ["methods"][f"{mth}@{K}"] = md
        print(f"| {K} | {mth} | {md['sel_ms']:.1f} | {md.get('cut_ms', 0):.1f} | {md['prefill_ms']:.1f} | {md['ttft_ms']:.1f} | "
              f"{md['decode_ms']:.1f} | {md['total_ms']:.1f} |")
json.dump(summ, open(OUT + "_summary.json", "w"), indent=1)
print("BENCH DONE")
