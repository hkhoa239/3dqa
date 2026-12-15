"""
Geometry-corrected question cut (user-approved in-LLM track, 2026-12-07; math: docs/cut3d_math.md), full test splits.

All configs: level 1 = the report's DIEM (seed s) keeps M = 28K/22 tokens before the LLM; layers 0-15 on
[system; M; question]; before layer 16 the cut keeps B = M/2 (same LLM compute as K tokens through 28 layers).
  cora16[:seed=s]@K      CORA's cut: top-B by its layer-16 score minmax(peak) + minmax(mean) question attention
  cut3d[:seed=s]@K       ours: a_t = mean question attention; per-view log-bias beta identified from cross-view
                         duplicates (< 0.10 m) by least squares; a~ = a exp(-beta_view); 3D fusion over all views
                         (Gaussian, 0.10 m); facility location (fl_greedy_fast, tau = 1 x NN scale) in the joint space
                         [3D; layer-16 keys and values] with mass rho^
  cut3d_topk@K           ablation (seed 0): top-B by rho^ (bias removal + fusion, no facility location)
  report key @K          the report's single-stage method at --single budgets (all seeds)
Pre-check (aborts on failure): the single-stage path reproduces the report's runs (selection hash and answer).
usage: python scripts/eval_cut3d.py --budgets 394,787 --single 394 --out results/emq/cut3d/c3_scanqa.jsonl
       python scripts/eval_cut3d.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --out ...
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
ap.add_argument("--out", required=True)
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from llava.model import two_level as tl  # noqa: E402
from llava.model import fl_greedy_fast as ff  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb, repeat_kv  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
ff._load()
NT, NL, H, KVH, HD = L.NTOK, len(lab.model.model.layers), lab.H, lab.KVH, lab.HD
ELL, R_DUP, SIGMA = 16, 0.10, 0.10
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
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


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


def level1(sc, K, seed):
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
    spd = lab.diem_space(sc, sp, 1024, 1.0)
    mask = L.quantize(lab, sc, K, weights(sp), emit="medoid", space=spd, seed=seed, revive_impl="nosync")[0]
    P = torch.zeros(sc["V"] * NT, 3, device=dev)
    P[sp["vidx"]] = sp["p"].float()
    return mask, P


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


def prefill(emb, n0, nv, ell=None, selector=None):
    mdl = lab.model.model
    h = emb[None]
    pos = torch.arange(emb.shape[0], device=dev)[None]
    cache = DynamicCache()
    for li, layer in enumerate(mdl.layers):
        if selector is not None and li == ell:
            keep = selector(layer, h, pos)
            idx = torch.cat([torch.arange(n0, device=dev), n0 + keep, torch.arange(n0 + nv, emb.shape[0], device=dev)])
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
    cache, h, last = prefill(torch.cat([t0, vis, t1], 0), t0.shape[0], vis.shape[0], ell, selector)
    return decode(cache, h, last)


def make_cut(kind, B, gidx, P, qrows, n0, V, info):
    cand = torch.where(gidx >= 0)[0]
    nlr = torch.where(gidx < 0)[0]
    g = gidx[cand]
    view = g // NT
    Pc = P[g]

    def sel(layer, h, pos):
        t = time.perf_counter()
        Aq, kv = tl.question_attention(layer, h, pos, qrows, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        s, meanA = tl.cora_score(Aq)
        if kind == "cora":
            keep = torch.topk(s, B).indices
        else:
            beta, npair = tl.view_bias(torch.log(meanA.clamp_min(1e-30)), view, Pc, V, R_DUP)
            rho = tl.fuse3d(meanA * torch.exp(-beta[view]), Pc, SIGMA)
            if kind == "cut3d_topk":
                keep = torch.topk(rho, B).indices
            else:
                keep = ff.fl_greedy_fast(tl.joint_space(Pc, kv), rho.clamp_min(1e-12), B, 1.0)
            info.update(beta=[round(float(x), 4) for x in beta], n_pairs=npair)
        torch.cuda.synchronize()
        info["ms_cut"] = round(1000 * (time.perf_counter() - t), 2)
        info["view_share"] = [round(float(x), 4) for x in torch.bincount(view[keep], minlength=V).float() / B]
        info["pool_share"] = [round(float(x), 4) for x in torch.bincount(view, minlength=V).float() / view.numel()]
        return torch.sort(torch.cat([cand[keep], nlr])).values

    return sel


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


# ------------------------------------------------------------------------------------------------ pre-check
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
    m, _ = level1(sc, CB, 0)
    vis, _ = lab.visual_blocks(sc, m)
    ans = answer(t0, vis, t1)
    r0 = ref[x["question_id"]][f"{A}@{CB}"]
    ok = shash(torch.where(m.reshape(-1))[0]) == r0["sel_hash"] and ans == r0["answer"]
    ok_all &= ok
    print("precheck", x["question_id"], ok, ans, r0["answer"], flush=True)
assert ok_all, "single-stage path does not reproduce the report"
print("PRECHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------ main loop
os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = {json.loads(l)["question_id"] for l in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, seeds {seeds}, single {singles}, out {mine.out}", flush=True)
cur, t_start, nq = None, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        cur, L1 = x["scene_id"], {}
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    V = sc["V"]
    t0, t1 = lab.prompt_parts(q, V)
    rec = {"question_id": qid, "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        M, B = tl.compute_M(K, NL, ELL, 0.5)
        for s in seeds:
            if (M, s) not in L1:
                L1[(M, s)] = level1(sc, M, s)
            mask, P = L1[(M, s)]
            vis, gidx = lab.visual_blocks(sc, mask)
            qr = question_rows(q, V, t0.shape[0], vis.shape[0])
            kinds = ["cora", "cut3d"] + (["cut3d_topk"] if s == seeds[0] else [])
            for kind in kinds:
                info = {}
                ans = answer(t0, vis, t1, ELL, make_cut(kind, B, gidx, P, qr, t0.shape[0], V, info))
                name = {"cora": "cora16", "cut3d": "cut3d", "cut3d_topk": "cut3d_topk"}[kind]
                if s == seeds[0] or kind == "cut3d":
                    pass
                if s != seeds[0]:
                    info.pop("view_share", None)
                    info.pop("pool_share", None)
                rec["res"][name + (f":seed={s}" if s else "") + f"@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts), M=M, B=B, **info)
    for K in singles:
        for s in seeds:
            if (K, s) not in L1:
                L1[(K, s)] = level1(sc, K, s)
            mask, _ = L1[(K, s)]
            vis, _ = lab.visual_blocks(sc, mask)
            ans = answer(t0, vis, t1)
            rec["res"][A + (f":seed={s}" if s else "") + f"@{K}"] = dict(answer=ans, ok=L.em_ok(ans, gts),
                                                                          sel_hash=shash(torch.where(mask.reshape(-1))[0]))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nq += 1
    if nq % 50 == 0:
        print(f"{nq + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nq:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
