"""
Latency of ZnC (rho 0.65, gamma 2, cut at layer 16: the configuration of the final test run) against our pool + CORA's
cut and two references. Same protocol as scripts/bench_two_level.py: ~100 questions evenly spaced over the test split,
3 warm-up questions, medians, the accuracy runs' greedy decoder (eval_znc.decode), one process on the GPU.

Methods at K (ScanQA 394, SQA3D 350), each from a fresh scene dict (no cached spaces):
  Full        all 8,748 visual tokens, no pruning
  DIEM        question-free single stage: geometry + DIEM at K, K tokens through all layers
  Cut         our DIEM pool at M + CORA's question-attention top-B at layer 16, one pass
  CutStaged   the same, but the question-free [t0; pool] prefix is run to layer 16 first (cacheable per scene)
  ZnC(fast)   geometry + DIEM cells at P (question-free), [t0; P] to layer 16, peek (question over the prefix, layer-16
              attention), water-fill + zoom (Q new tokens), [Q; t1] through layers 0-15, CORA's cut of [P; Q] to B at 16,
              layers 16-27 on the kept rows. ZnCfast: the same with the low-latency zoom (docs/znc_fast.md)
Components (ms): disk, vision (shared), sel (question-free selection incl. geometry), prefix, peek, zoom, prefill
(incl. the cut), cut, decode. Three protocols:
  none      every question pays everything: TTFT = vision + sel + prefix + peek + zoom + prefill
  cora      CORA's Table 9 protocol: selection amortised over the scene's questions; encoder and LLM per question:
            TTFT = vision + sel / n_scene + prefix + peek + zoom + prefill
  kv        question-free work cached per scene, including the prefix KV to layer 16 (CutStaged, ZnC):
            TTFT = peek + zoom + prefill
Checks: every timed answer is compared with the accuracy run's stored answer (match rates reported); ZnC's P, Q, number
of zoomed cells and kept-from-zoom must equal the stored ones on every question (integer outcomes of the selection);
the first question's DIEM masks at M and P equal the accuracy path (eval_znc.diem on lab.load_scene).
usage: python scripts/bench_znc.py --dataset sqa|scanqa --n 100
"""
import copy
import json
import math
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
WARM = int(arg("--warmup", 3))
RHO, GAMMA, ELL, CFG = 0.65, 2.0, 16, "r0.65g2l16"
K = {"sqa": 350, "scanqa": 394}[DS]
NQMED = {"sqa": 29, "scanqa": 10}[DS]
OUT = arg("--out", f"results/timing/bench_znc_{DS}")
JSON = {"sqa": "data/SQA/SQA_test.json", "scanqa": "data/ScanQA/ScanQA_v1.0_val.json"}[DS]
FRAMES = {"sqa": "data/scannetv2/SQA_uniform12", "scanqa": "data/scannetv2/ScanQA_uniform12"}[DS]
sys.argv = ["emq_lab.py", "--dataset", DS, "--json_path", JSON, "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import peek_zoom as pz  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
ev, dev = lab.ev, lab.dev
lab.diem_metric(1024)
mdl = lab.model.model
NT, NL = L.NTOK, len(mdl.layers)
H, KVH, HD = lab.H, lab.KVH, lab.HD
IM_END = 151645
M, B = tl.compute_M(K, NL, ELL, 0.5)
A_KEY = f"wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4@{K}"


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


# ---------------------------------------------------------------- inputs (bench_two_level.py)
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
    """identical to Lab.load_scene's geometry (bench_two_level.geo_ours)"""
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


def fresh_sc(images, vt, proj, raw):
    """question-free geometry from the raw inputs; a new scene dict (no cached spaces)"""
    imgs, depths, poses, intrinsic = raw
    V = vt.shape[0]
    return dict(V=V, vt=vt, proj=proj, geo={1: geo_ours(images, depths, poses, intrinsic, V)}, spaces={})


# ---------------------------------------------------------------- selection (eval_znc.py, low-latency space path)
def weights(sp):
    r = em.diffuse_3d(torch.ones(sp["vidx"].numel(), device=dev), sp["p"], a.sigma, a.eta)
    return sp["wcov"] * (a.floor + r / r.mean().clamp_min(1e-12)).pow(a.gamma)


def diem(sc, k, seed=0, accuracy_path=False):
    """eval_znc.diem. The latency path builds the space with fast=True and lam=0 (the DIEM space replaces the
    appearance block, so lam does not reach the selection) and revives with graph_lazy; the first question checks
    that its mask equals the accuracy path's."""
    if accuracy_path:
        sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=k)
    else:
        sp = lab.space(sc, 1, 0.0, a.voxel, avox=0.4, K=k, fast=True)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, k, weights(sp), emit="medoid", space=spd, seed=seed,
                      revive_impl="nosync" if accuracy_path else "graph_lazy")[0]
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


def overhead(ell):
    return 12 + math.ceil(12 * (NL - ell) / ell)


def decode(cache, h, nxt, max_new=128, penalty=1.05):
    """eval_znc.decode"""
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


CUT_MS = []


def cora_score(layer, h, pos, qrows, cand):
    c0 = sync()
    A, _ = tl.question_attention(layer, h, pos, qrows, cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
    s = tl.cora_score(A)[0]
    CUT_MS.append(1e3 * (sync() - c0))
    return s


# ---------------------------------------------------------------- methods
def run_plain(t0, vis, t1):
    """Full / DIEM: one prefill through all layers + decode"""
    emb = torch.cat([t0, vis, t1], 0)[None]
    s0 = sync()
    cache = DynamicCache()
    h = pz.run_chunk(mdl, emb, 0, cache)
    hl = mdl.norm(h)[:, -1]
    s1 = sync()
    ans = decode(cache, hl, emb.shape[1] - 1)
    s2 = sync()
    return ans, dict(prefill=1e3 * (s1 - s0), decode=1e3 * (s2 - s1))


def run_cut(t0, vis, gidx, t1, nq):
    """our pool + CORA's cut, one pass (two-level semantics: layers < 16 keep every row, layers >= 16 the kept rows)"""
    n0, nv = t0.shape[0], vis.shape[0]
    emb = torch.cat([t0, vis, t1], 0)
    s0 = sync()
    h = emb[None]
    pos = torch.arange(emb.shape[0], device=dev)[None]
    cache = DynamicCache()
    qr = n0 + nv + torch.arange(nq, device=dev)
    cand = n0 + torch.where(gidx >= 0)[0]
    CUT_MS.clear()
    for li, layer in enumerate(mdl.layers):
        if li == ELL:
            s = cora_score(layer, h, pos, qr, cand)
            keep = cand[torch.topk(s, B).indices]
            sel = torch.ones(h.shape[1], dtype=torch.bool, device=dev)
            sel[cand] = False
            sel[keep] = True
            h, pos = h[:, sel], pos[:, sel]
        h = layer(h, attention_mask=None, position_ids=pos, past_key_value=cache, use_cache=True)[0]
    hl = mdl.norm(h)[:, -1]
    s1 = sync()
    ans = decode(cache, hl, int(pos[0, -1]))
    s2 = sync()
    return ans, dict(prefill=1e3 * (s1 - s0), cut=CUT_MS[0], decode=1e3 * (s2 - s1))


def run_cut_staged(t0, vis, gidx, t1, nq):
    """the same cut with the question-free [t0; pool] prefix run first to layer 16 (U3 of eval_znc: equals the cut)"""
    n0 = t0.shape[0]
    s0 = sync()
    snap, plen, h_pre = pz.build_prefix_to(mdl, t0, vis, ELL)
    s1 = sync()
    vis_tok = torch.zeros(plen + t1.shape[0], dtype=torch.bool, device=dev)
    vis_tok[n0 + torch.where(gidx >= 0)[0]] = True
    qrows = plen + torch.arange(nq, device=dev)
    CUT_MS.clear()
    cache, h, last, _, _ = pz.znc_prefill(mdl, snap, plen, h_pre, t1, vis_tok, qrows, B, cora_score, ELL)
    s2 = sync()
    ans = decode(cache, h, last)
    s3 = sync()
    return ans, dict(prefix=1e3 * (s1 - s0), prefill=1e3 * (s2 - s1), cut=CUT_MS[0], decode=1e3 * (s3 - s2))


def run_znc(sc, t0, t1, nq, fast=False):
    """eval_znc.Prefix + eval_znc.znc with timers; returns answer, timings, and the integer outcomes to check.
    fast: the low-latency zoom (peek_zoom.waterfill_fast / zoom_tokens_fast / q_block_fast, docs/znc_fast.md)"""
    V, n0 = sc["V"], t0.shape[0]
    P = int(round(RHO * (M - overhead(ELL) - NQMED)))
    Qn = M - overhead(ELL) - nq - P
    c0 = sync()
    C = cells(sc, P)
    visP, gP = lab.visual_blocks(sc, C["mask"])
    tokrows = torch.where(gP >= 0)[0]
    c1 = sync()
    snap, plen, h_pre = pz.build_prefix_to(mdl, t0, visP, ELL)
    c2 = sync()
    r = pz.peek_partial(mdl, snap, plen, h_pre, t1[:nq], n0 + tokrows, ELL)
    c3 = sync()
    qc = (pz.waterfill_fast if fast else pz.waterfill)(r, C["n"], C["s2"], Qn, GAMMA)
    z1 = sync()
    gz = C["vidx"][(pz.zoom_tokens_fast if fast else pz.zoom_tokens)(C["Z"], C["cell"], C["med"], qc)]
    z2 = sync()
    if fast:
        qemb, _, qtok = pz.q_block_fast(sc["proj"], lab.newline, gz, V)
    else:
        qemb, _ = pz.q_block(sc["proj"], lab.newline, gz, V)
    rows = torch.cat([qemb, t1], 0)
    vis_tok = torch.zeros(plen + rows.shape[0], dtype=torch.bool, device=dev)
    vis_tok[n0 + tokrows] = True
    if fast:
        vis_tok[plen:plen + qemb.shape[0]] = qtok
    elif gz.numel():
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
    c4 = sync()
    CUT_MS.clear()
    cache, h, last, kept, _ = pz.znc_prefill(mdl, snap, plen, h_pre, rows, vis_tok, qrows, B, cora_score, ELL)
    c5 = sync()
    ans = decode(cache, h, last)
    c6 = sync()
    nkz = int(((kept >= plen) & (kept < plen + qemb.shape[0])).sum())
    t = dict(sel=1e3 * (c1 - c0), prefix=1e3 * (c2 - c1), peek=1e3 * (c3 - c2), zoom=1e3 * (c4 - c3),
             prefill=1e3 * (c5 - c4), cut=CUT_MS[0], decode=1e3 * (c6 - c5),
             zoom_waterfill=1e3 * (z1 - c3), zoom_fps=1e3 * (z2 - z1), zoom_qblock=1e3 * (c4 - z2))
    return ans, t, dict(P=P, Q=int(gz.numel()), cells=int((qc > 0).sum()), kept_from_zoom=nkz)


# ---------------------------------------------------------------- stored answers of the accuracy runs
def stored(paths):
    R = {}
    for p in paths:
        if os.path.exists(p):
            for line in open(p):
                r = json.loads(line)
                if not r.get("_summary"):
                    R.setdefault(r["question_id"], {}).update(r["res"])
    return R


REF = stored([f"results/emq/znc/znc_final_{DS}.jsonl", f"results/emq/cut3d/c3_{DS}.jsonl", f"results/emq/two_level/tl_{DS}.jsonl"])
REF_KEY = dict(ZnC=f"znc:{CFG}@{K}", ZnCfast=f"znc:{CFG}@{K}", Cut=f"cora16@{K}", CutStaged=f"cora16@{K}", DIEM=A_KEY)

anns = json.load(open(JSON))
first = {}
for i, x in enumerate(anns):
    first.setdefault(x["scene_id"], i)
anns = sorted(anns, key=lambda x: first[x["scene_id"]])
n_scene = {}
for x in anns:
    n_scene[x["scene_id"]] = n_scene.get(x["scene_id"], 0) + 1
pick = [round(i * (len(anns) - 1) / (N_Q - 1)) for i in range(N_Q)]
warm = [pick[0] + 1 + j for j in range(WARM)]


def qtext(x):
    sit = (x.get("situation") or "").strip()
    return (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()


# ---- check: the latency path's DIEM masks (at M and at P) equal the accuracy path's on the first question
x0 = anns[pick[0]]
sc_ref = lab.load_scene(os.path.join(FRAMES, x0["scene_id"]))
raw0 = load_raw(os.path.join(FRAMES, x0["scene_id"]))
im0, vt0, pj0 = vision(raw0[0])
P0 = int(round(RHO * (M - overhead(ELL) - NQMED)))
checks = {}
for k in (M, P0):
    m_fast = diem(fresh_sc(im0, vt0, pj0, raw0), k)[0]
    m_acc = diem(sc_ref, k, accuracy_path=True)[0]
    checks[f"diem_mask@{k}"] = bool(torch.equal(m_fast, m_acc))
print("CHECKS", checks, flush=True)
assert all(checks.values()), "latency path selects different tokens from the accuracy path"
del sc_ref

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fo = open(OUT + ".jsonl", "w")
rows = []
METHODS = ["Full", "DIEM", "Cut", "CutStaged", "ZnC", "ZnCfast"]
for qi, idx in enumerate(warm + pick):
    x = anns[idx]
    q = qtext(x)
    s0 = time.perf_counter()
    raw = load_raw(os.path.join(FRAMES, x["scene_id"]))
    s1 = sync()
    images, vt, proj = vision(raw[0])
    s2 = sync()
    V = vt.shape[0]
    t0, t1 = lab.prompt_parts(q, V)
    nq = qrows_count(q, V)
    rec = dict(question_id=x["question_id"], scene_id=x["scene_id"], n_scene=n_scene[x["scene_id"]], warmup=qi < len(warm),
               disk=1e3 * (s1 - s0), vision=1e3 * (s2 - s1), res={})
    for mth in METHODS:
        if mth == "Full":
            vis, _ = lab.visual_blocks(dict(V=V, proj=proj), torch.ones(V, NT, dtype=torch.bool, device=dev))
            ans, t = run_plain(t0, vis, t1)
            t["sel"] = 0.0
        elif mth == "DIEM":
            c0 = sync()
            sc = fresh_sc(images, vt, proj, raw)
            m = diem(sc, K)[0]
            vis, _ = lab.visual_blocks(sc, m)
            t_sel = 1e3 * (sync() - c0)
            ans, t = run_plain(t0, vis, t1)
            t["sel"] = t_sel
        elif mth in ("Cut", "CutStaged"):
            c0 = sync()
            sc = fresh_sc(images, vt, proj, raw)
            m = diem(sc, M)[0]
            vis, gidx = lab.visual_blocks(sc, m)
            t_sel = 1e3 * (sync() - c0)
            ans, t = (run_cut if mth == "Cut" else run_cut_staged)(t0, vis, gidx, t1, nq)
            t["sel"] = t_sel
        else:
            c0 = sync()
            sc = fresh_sc(images, vt, proj, raw)
            t_geo = 1e3 * (sync() - c0)
            ans, t, ints = run_znc(sc, t0, t1, nq, fast=mth == "ZnCfast")
            t["sel"] += t_geo
            ref = REF.get(x["question_id"], {}).get(REF_KEY["ZnC"], {})
            t["ints_match"] = all(ref.get(k_) == v_ for k_, v_ in ints.items())
        for k_ in ("prefix", "peek", "zoom", "cut"):
            t.setdefault(k_, 0.0)
        t["ttft_none"] = rec["vision"] + t["sel"] + t["prefix"] + t["peek"] + t["zoom"] + t["prefill"]
        t["ttft_cora"] = rec["vision"] + t["sel"] / rec["n_scene"] + t["prefix"] + t["peek"] + t["zoom"] + t["prefill"]
        t["ttft_kv"] = (t["peek"] + t["zoom"] + t["prefill"]) if mth in ("CutStaged", "ZnC", "ZnCfast") else float("nan")
        t["total_none"] = t["ttft_none"] + t["decode"]
        t["total_cora"] = t["ttft_cora"] + t["decode"]
        ref = REF.get(x["question_id"], {}).get(REF_KEY.get(mth, ""), {})
        t["answer"] = ans
        t["answer_match"] = (ans == ref["answer"]) if "answer" in ref else None
        rec["res"][mth] = t
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    if not rec["warmup"]:
        rows.append(rec)
    if (qi + 1) % 10 == 0:
        print(f"[{qi + 1}/{len(warm) + len(pick)}] {time.strftime('%H:%M:%S')}", flush=True)

COMP = ["sel", "prefix", "peek", "zoom", "prefill", "cut", "decode", "ttft_none", "ttft_cora", "ttft_kv", "total_none", "total_cora"]
summ = dict(n=len(rows), K=K, M=M, B=B, gpu=torch.cuda.get_device_name(0), checks=checks,
            disk=stt.median(r["disk"] for r in rows), vision=stt.median(r["vision"] for r in rows),
            mean_questions_per_scene=stt.mean(r["n_scene"] for r in rows), methods={})
for mth in METHODS:
    v = [r["res"][mth] for r in rows]
    md = {c: stt.median(e[c] for e in v) for c in COMP}
    am = [e["answer_match"] for e in v if e["answer_match"] is not None]
    md["answer_match"] = (sum(am) / len(am), len(am)) if am else None
    if mth.startswith("ZnC"):
        md["ints_match"] = sum(e["ints_match"] for e in v) / len(v)
        md.update({c: stt.median(e[c] for e in v) for c in ("zoom_waterfill", "zoom_fps", "zoom_qblock")})
    summ["methods"][mth] = md
print(f"\n{DS} K={K} (M={M}, B={B}): median ms over {len(rows)} questions on {summ['gpu']}; vision {summ['vision']:.1f}, "
      f"disk {summ['disk']:.1f}, questions per scene {summ['mean_questions_per_scene']:.1f}")
print("| method | sel | prefix | peek | zoom | prefill | (cut) | decode | TTFT none | TTFT cora | TTFT kv | total none | "
      "answer match |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for mth in METHODS:
    md = summ["methods"][mth]
    am = md["answer_match"]
    print(f"| {mth} | " + " | ".join(f"{md[c]:.1f}" for c in ("sel", "prefix", "peek", "zoom", "prefill", "cut", "decode",
                                                              "ttft_none", "ttft_cora", "ttft_kv", "total_none"))
          + f" | {'' if am is None else f'{100 * am[0]:.0f}% of {am[1]}'} |")
for mth in METHODS:
    if mth.startswith("ZnC"):
        z = summ["methods"][mth]
        print(f"{mth} zoom = water-fill {z['zoom_waterfill']:.1f} + farthest-point members {z['zoom_fps']:.1f} + Q block "
              f"{z['zoom_qblock']:.1f} ms; integer outcomes (P, Q, cells, kept-from-zoom) equal the test run: {z['ints_match']}")
json.dump(summ, open(OUT + "_summary.json", "w"), indent=1)
print("BENCH DONE")
