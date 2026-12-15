"""
VDA gate G2 (papers/proposal.md section 8): test-split accuracy with the single configuration fixed by the dev
calibration (results/vda/calib_summary.json; scripts/calib_vda.py). User-approved in-LLM track for vdaq; vda0 makes
every decision before the LLM runs (question-free).

  pool     the report's DIEM (seed s) keeps W tokens before the LLM, W = the largest pool whose LLM MACs are <= CORA's
           compute-matched two-level config (M = 28K/22 for 16 layers, M/2 after) at the dataset's median text length
  layer e  R = round(rho W) tokens stay active; the other W - R are frozen (keys and values from h^e, no FFN/Q/O)
           vdaq: R = top by mean question attention at layer e      vda0: R = top by level-1 transported mass
  layer d  frozen tokens withdrawn (and active visual tokens too when d < 28)
  keys     vdaq[:seed=s]@K, vda0[:seed=s]@K; per question: exact MACs and the analytic MACs of CORA's config at the same
           text length (macs_ratio), W, R
Pre-check (aborts on mismatch), first scene, 3 questions: (1) the single-stage path reproduces the report (selection
hash and answer); (2) CORA's cut through vda.prefill (e = d = 16) reproduces our stored test answers cora16@K
(results/emq/cut3d/c3_*.jsonl).
Usage: python scripts/eval_vda.py --dataset sqa --json_path data/SQA/SQA_test.json --budgets 350,700 --out ...
       python scripts/eval_vda.py --budgets 394,787 --out ...
"""
import argparse
import copy
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
ap = argparse.ArgumentParser()
ap.add_argument("--budgets", required=True)
ap.add_argument("--seeds", default="0")
ap.add_argument("--out", required=True)
ap.add_argument("--calib", default="results/vda/calib_summary.json")
mine, rest = ap.parse_known_args()
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"] + rest
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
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
A = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
IM_END = 151645
budgets = [int(x) for x in mine.budgets.split(",")]
seeds = [int(x) for x in mine.seeds.split(",")]
ds = "scanqa" if a.dataset == "scanqa" else "sqa"

cal = json.load(open(mine.calib))
E, D = cal["ruleA"]["e_used"], cal["ruleA"]["d_star"]
AFTER = "drop" if D < 28 else "keep"
RHO_Q = float(cal["ruleB"]["best_q"][len("vdaq"):])
RHO_0 = float(cal["ruleB"]["best_0"][len("vda0"):])
if "ntext" in cal:
    NTEXT = cal["ntext"]["sqaval" if ds == "sqa" else "scanqadev"]
else:   # median always-active rows (system + newlines + question) of the dev questions, as calib_vda.py computes it
    import statistics as st
    NTEXT = st.median(r["n_text"] for r in json.load(open("results/vda/calib.json"))
                      if r["stage"] == "A" and r["split"] == ("sqaval" if ds == "sqa" else "scanqadev"))
PLAN = {}
for K in budgets:
    PLAN[("q", K)] = vda.matched_W(K, NTEXT, E, D, RHO_Q, AFTER)
    PLAN[("0", K)] = vda.matched_W(K, NTEXT, E, D, RHO_0, AFTER)
print("config", dict(e=E, d=D, after_d=AFTER, rho_q=RHO_Q, rho_0=RHO_0, ntext=NTEXT,
                     plan={f"{k[0]}@{k[1]}": v for k, v in PLAN.items()}), flush=True)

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


def level1(sc, K, seed):
    """the report's DIEM at budget K (seed) -> mask (V, NT), level-1 transported mass per global token, ms"""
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
    return mask, mass, ms


def shash(idx):
    return hashlib.sha1(idx.cpu().numpy().astype("int64").tobytes()).hexdigest()[:16]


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


def answer(t0, vis, t1, gidx, plan=None):
    info = {}
    torch.cuda.synchronize()
    t = time.perf_counter()
    cache, h, last, _ = vda.prefill(mdl, torch.cat([t0, vis, t1], 0), t0.shape[0], vis.shape[0], gidx >= 0, plan, info=info)
    ans = decode(cache, h, last)
    torch.cuda.synchronize()
    return ans, 1000 * (time.perf_counter() - t), info["macs"]


def plan_q(gidx, qr, n0, R):
    cand = torch.where(gidx >= 0)[0]

    def ch(layer, h, pos):
        A_, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        st = torch.full((gidx.numel(),), vda.FROZEN, dtype=torch.long, device=dev)
        st[cand[torch.topk(A_.mean((0, 1)), R).indices]] = vda.ACTIVE
        return st
    return dict(e=E, d=D, after_d=AFTER, choose=ch)


def plan_0(gidx, mass, R):
    cand = torch.where(gidx >= 0)[0]
    st = torch.full((gidx.numel(),), vda.FROZEN, dtype=torch.long, device=dev)
    st[cand[torch.topk(mass[gidx[cand]], R).indices]] = vda.ACTIVE
    return dict(e=E, d=D, after_d=AFTER, choose=lambda layer, h, pos: st)


def plan_cut16(gidx, qr, n0, B):
    cand = torch.where(gidx >= 0)[0]

    def ch(layer, h, pos):
        A_, _ = tl.question_attention(layer, h, pos, qr, n0 + cand, H, KVH, HD, apply_rotary_pos_emb, repeat_kv)
        st = torch.full((gidx.numel(),), vda.DROPPED, dtype=torch.long, device=dev)
        st[cand[torch.topk(tl.cora_score(A_)[0], B).indices]] = vda.ACTIVE
        return st
    return dict(e=16, d=16, after_d="keep", choose=ch)


def question_of(x):
    sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def cora_macs(K, n_text):
    M, B = tl.compute_M(K, NL, 16, 0.5)
    return vda.plan_macs(n_text, [(16, M, 0), (12, B, 0)])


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
chk = []
for x in [y for y in anns if y["scene_id"] == sid0][:3]:
    q = question_of(x)
    t0, t1 = lab.prompt_parts(q, sc["V"])
    mask, _, _ = level1(sc, CB, 0)
    vis, gidx = lab.visual_blocks(sc, mask)
    ans, _, _ = answer(t0, vis, t1, gidx)
    r0 = ref_single[x["question_id"]][f"{A}@{CB}"]
    chk.append(dict(qid=x["question_id"], path="single", ok=shash(torch.where(mask.reshape(-1))[0]) == r0["sel_hash"] and ans == r0["answer"],
                    ans=ans, ref=r0["answer"]))
    for K in budgets:
        M, B = tl.compute_M(K, NL, 16, 0.5)
        mask, _, _ = level1(sc, M, 0)
        vis, gidx = lab.visual_blocks(sc, mask)
        ans, _, _ = answer(t0, vis, t1, gidx, plan_cut16(gidx, question_rows(q, sc["V"], t0.shape[0], vis.shape[0]), t0.shape[0], B))
        ref = ref_c3[x["question_id"]][f"cora16@{K}"]["answer"]
        chk.append(dict(qid=x["question_id"], path=f"cora16@{K}", ok=ans == ref, ans=ans, ref=ref))
    for c in chk[-1 - len(budgets):]:
        print("precheck", json.dumps(c), flush=True)
assert all(c["ok"] for c in chk), "pre-check failed"
print("PRECHECK PASS", flush=True)

# ------------------------------------------------------------------------------------------------ main loop
os.makedirs(os.path.dirname(mine.out), exist_ok=True)
done = {json.loads(line)["question_id"] for line in open(mine.out)} if os.path.exists(mine.out) else set()
fo = open(mine.out, "a")
print(f"{len(anns)} questions ({len(done)} done), budgets {budgets}, seeds {seeds}, out {mine.out}", flush=True)
cur, L1, t_start, nq = None, {}, time.time(), 0
for x in anns:
    qid = x["question_id"]
    if qid in done:
        continue
    if x["scene_id"] != cur:
        sc = lab.load_scene(os.path.join(frames_root, x["scene_id"]))
        cur, L1 = x["scene_id"], {}
    V = sc["V"]
    q = question_of(x)
    gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
    t0, t1 = lab.prompt_parts(q, V)
    n0 = t0.shape[0]
    rec = {"question_id": qid, "scene_id": x["scene_id"], "question": q, "gts": gts, "res": {}}
    for K in budgets:
        for s in seeds:
            sfx = (f":seed={s}" if s else "") + f"@{K}"
            for var in ("q", "0"):
                W, R, _, _ = PLAN[(var, K)]
                if (W, s) not in L1:
                    L1[(W, s)] = level1(sc, W, s)
                mask, mass, ms1 = L1[(W, s)]
                vis, gidx = lab.visual_blocks(sc, mask)
                n_text = t0.shape[0] + t1.shape[0] + int((gidx < 0).sum())
                if var == "q":
                    plan = plan_q(gidx, question_rows(q, V, n0, vis.shape[0]), n0, R)
                else:
                    plan = plan_0(gidx, mass, R)
                ans, ms, macs = answer(t0, vis, t1, gidx, plan)
                rec["res"][f"vda{var}{sfx}"] = dict(answer=ans, ok=L.em_ok(ans, gts), W=int(mask.sum()), R=R, e=E, d=D,
                                                   macs_ratio=round(macs / cora_macs(K, n_text), 4), t_sel=round(ms1, 1),
                                                   t_gen=round(ms, 1))
    fo.write(json.dumps(rec) + "\n")
    fo.flush()
    nq += 1
    if nq % 50 == 0:
        print(f"{nq + len(done)}/{len(anns)} questions, {(time.time() - t_start) / nq:.2f} s/question, {time.strftime('%H:%M')}", flush=True)
print("EVAL DONE", flush=True)
