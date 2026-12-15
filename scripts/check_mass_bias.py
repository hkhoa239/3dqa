"""
[IWAQ, phase 0 kill check] Does a log-mass attention bias move a pruned model toward the unpruned model? No test data:
SQA3D val and the ScanQA dev split (ScanQA-train scenes), 15 scenes x <= 20 questions each, two small budgets each.
All variants, including the full model, run under the sdpa backend in one process (the bias hook needs sdpa).

  configs   full (8,748 tokens); CoVeR; dynvox (DIEM-exact + dynamic voxel, seed 0); focus (dynvox + SigLIP focus, 0.25)
            each pruned config also with the log-mass bias (alpha = 1) and with bias + padding sink
  mass      the same definition for every selection: m_i = number of valid tokens whose nearest kept token (joint 3D +
            decoder space of dynvox at that budget) is i; bias log m_i on that key at every layer, 0 elsewhere
  pad sink  one padding token per view kept (replacing the lowest-mass kept tokens, so still exactly K) with bias
            log(#padding tokens of the view): the full model puts ~22-26% of its attention on padding
  metrics   KL(full || pruned) of the first answer-token distribution, first-token agreement, generated-answer agreement
            with the full model, answer words, chatty rate, EM against the reference answers (dev splits only)

Pre-declared pass rule (averaged over the 4 split x budget cells): with the bias, dynvox's KL to the full model drops by
>= 10% relative AND its answer agreement with the full model rises AND its chatty rate does not rise.
-> results/iwaq/phase0.json
"""
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0", "--attn", "sdpa"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import emq_lab as L  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from transformers.cache_utils import DynamicCache  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
lab.diem_metric(1024)
sg = lab.siglip()
NT = L.NTOK
os.makedirs("results/iwaq", exist_ok=True)
SPLITS = [("sqaval", "data/SQA/SQA_val.json", "data/scannetv2/SQA_uniform12", (700, 1487)),
          ("scanqadev", "data/ScanQA/ScanQA_dev.json", "data/scannetv2/ScanQA_dev12", (787, 1225))]


def chatty(s):
    return len(s.split()) >= 4 and (s.strip().endswith(".") or s.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


def norm_ans(s):
    return " ".join(s.lower().strip().rstrip(".").split())


def weights(sp):
    r = torch.ones(sp["vidx"].numel(), device=dev)
    r = em.diffuse_3d(r, sp["p"], a.sigma, a.eta)
    r = r / r.mean().clamp_min(1e-12)
    return sp["wcov"] * (a.floor + r).pow(a.gamma)


def masses(mask, Z, vidx, V):
    """m over all V*NT tokens: kept valid token i gets #valid tokens nearest to it in Z; other kept tokens 1"""
    pos = torch.full((V * NT,), -1, dtype=torch.long, device=dev)
    pos[vidx] = torch.arange(vidx.numel(), device=dev)
    kept = torch.where(mask)[0]
    kv = kept[pos[kept] >= 0]
    Zk = Z[pos[kv]]
    nearest = torch.cat([torch.cdist(Z[i:i + 4096], Zk).argmin(1) for i in range(0, Z.shape[0], 4096)])
    cnt = torch.bincount(nearest, minlength=kv.numel()).float()
    m = torch.ones(V * NT, device=dev)
    m[kv] = cnt.clamp_min(1)
    return m


def with_pad_sink(mask, m, is_pad, V):
    """one padding token per view (first padding slot) with mass = #padding tokens of the view; drop the same number
    of lowest-mass kept non-padding tokens so the count stays K"""
    mask, m = mask.clone(), m.clone()
    add = []
    for v in range(V):
        pv = torch.where(is_pad[v])[0]
        if pv.numel():
            g = v * NT + int(pv[0])
            add.append(g)
            m[g] = float(pv.numel())
    add = torch.tensor(add, dtype=torch.long, device=dev)
    cand = torch.where(mask & ~is_pad.reshape(-1))[0]
    drop = cand[m[cand].argsort()[:add.numel()]]
    mask[drop] = False
    mask[add] = True
    return mask, m


def run(t0, vis, t1, bias):
    lab.model._cover_key_bias = bias
    lab.model._cover_mask_cache = None
    emb = torch.cat([t0, vis, t1], 0)
    out = lab.model.model(inputs_embeds=emb[None], use_cache=False)
    logp = F.log_softmax(lab.model.lm_head(out[0][:, -1]).float()[0], -1)
    ans, _, _ = lab.answer_fresh(t0, vis, t1)
    lab.model._cover_key_bias = None
    return logp, ans


def bias_vec(t0, gidx, t1, m, alpha=1.0):
    b = torch.zeros(t0.shape[0] + gidx.numel() + t1.shape[0], device=dev)
    vis_b = torch.zeros(gidx.numel(), device=dev)
    ok = gidx >= 0
    vis_b[ok] = alpha * m[gidx[ok]].log()
    b[t0.shape[0]:t0.shape[0] + gidx.numel()] = vis_b
    return b[None]


recs = []
for split, js, fr, budgets in SPLITS:
    anns = json.load(open(js))
    by = {}
    for x in anns:
        by.setdefault(x["scene_id"], []).append(x)
    scenes = [s for s in sorted(by) if os.path.exists(os.path.join(fr, s))][::max(1, len(by) // 15)][:15]
    for sid in scenes:
        sc = lab.load_scene(os.path.join(fr, sid))
        V = sc["V"]
        is_pad = sc["is_pad"]
        dense = sg.dense_from_llava(sc["vt"]).reshape(-1, 1152)
        sel = {}
        for K in budgets:
            nf = int(round(0.25 * K))
            spx = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K)
            spxd = lab.diem_space(sc, spx, 1024, 1.0)
            Z = spxd["Z"]
            dyn = L.quantize(lab, sc, K, weights(spx), emit="medoid", space=spxd, seed=0, revive_impl="nosync")[0].reshape(-1)
            cov = L.cover_mask(lab, sc, K).reshape(-1)
            spf = lab.space(sc, 1, 1.0, a.voxel, geo=1, avox=0.4, K=K - nf)
            sel[K] = dict(Z=Z, vidx=spx["vidx"], dyn=dyn, cov=cov, spf=spf, spfd=lab.diem_space(sc, spf, 1024, 1.0), wf=weights(spf), nf=nf)
        for x in by[sid][:20]:
            sit, bare = (x.get("situation") or "").strip(), x["question"].strip()
            q = (sit + a.sit_join + bare) if sit else bare
            t0, t1 = lab.prompt_parts(q, V)
            vis_full, _ = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
            lp_full, ans_full = run(t0, vis_full, t1, None)
            gts = x["answers"] if isinstance(x["answers"], list) else [x["answers"]]
            rec = dict(split=split, scene=sid, qid=str(x["question_id"]), full=dict(ans=ans_full), K={})
            rec["full"]["em"] = norm_ans(ans_full) in {norm_ans(g) for g in gts}
            for K in budgets:
                s = sel[K]
                fi = (dense[s["spf"]["vidx"]] @ sg.text(q)).topk(s["nf"]).indices
                foc = L.quantize(lab, sc, K, s["wf"], emit="medoid", space=s["spfd"], seed=0, revive_impl="nosync",
                                 anchor=1.0, anchor_kind="idx", anchor_idx=fi)[0].reshape(-1)
                res = {}
                for name, mk in (("cover", s["cov"]), ("dynvox", s["dyn"]), ("focus", foc)):
                    m = masses(mk, s["Z"], s["vidx"], V)
                    variants = {name: (mk, None), name + "+mass": (mk, m)}
                    mk2, m2 = with_pad_sink(mk, m, is_pad, V)
                    variants[name + "+mass+pad"] = (mk2, m2)
                    for vn, (mask, mm) in variants.items():
                        vis, gidx = lab.visual_blocks(sc, mask.view(V, NT))
                        bias = None if mm is None else bias_vec(t0, gidx, t1, mm)
                        lp, ans = run(t0, vis, t1, bias)
                        res[vn] = dict(kl=float((lp_full.exp() * (lp_full - lp)).sum()), top1=int(lp.argmax() == lp_full.argmax()),
                                       agree=norm_ans(ans) == norm_ans(ans_full), words=len(ans.split()), chatty=chatty(ans),
                                       em=norm_ans(ans) in {norm_ans(g) for g in gts}, kept=int(mask.sum()))
                rec["K"][K] = res
            recs.append(rec)
        print(split, sid, len(by[sid][:20]), flush=True)
        json.dump(recs, open("results/iwaq/phase0.json", "w"))

json.dump(recs, open("results/iwaq/phase0.json", "w"))
cells = {}
for r in recs:
    for K, res in r["K"].items():
        for vn, e in res.items():
            cells.setdefault((r["split"], int(K)), {}).setdefault(vn, []).append(e)
summary = {}
print("| split | K | config | KL to full | first-token agree | answer agree | words | chatty % | EM |\n|---|---|---|---|---|---|---|---|---|")
for (split, K), d in sorted(cells.items()):
    full_words = st.mean(len(r["full"]["ans"].split()) for r in recs if r["split"] == split)
    full_em = 100 * st.mean(r["full"]["em"] for r in recs if r["split"] == split)
    print(f"| {split} | {K} | full | 0 | 1 | 1 | {full_words:.2f} | {100 * st.mean(chatty(r['full']['ans']) for r in recs if r['split'] == split):.1f} | {full_em:.1f} |")
    for vn, v in d.items():
        s_ = dict(kl=st.mean(e["kl"] for e in v), top1=st.mean(e["top1"] for e in v), agree=st.mean(e["agree"] for e in v),
                  words=st.mean(e["words"] for e in v), chatty=100 * st.mean(e["chatty"] for e in v), em=100 * st.mean(e["em"] for e in v))
        summary.setdefault(f"{split}@{K}", {})[vn] = s_
        print(f"| {split} | {K} | {vn} | {s_['kl']:.4f} | {s_['top1']:.3f} | {s_['agree']:.3f} | {s_['words']:.2f} | {s_['chatty']:.1f} | {s_['em']:.1f} |")
dkl = st.mean((summary[c]["dynvox+mass"]["kl"] - summary[c]["dynvox"]["kl"]) / summary[c]["dynvox"]["kl"] for c in summary)
dag = st.mean(summary[c]["dynvox+mass"]["agree"] - summary[c]["dynvox"]["agree"] for c in summary)
dch = st.mean(summary[c]["dynvox+mass"]["chatty"] - summary[c]["dynvox"]["chatty"] for c in summary)
passed = dkl <= -0.10 and dag > 0 and dch <= 0
json.dump(dict(summary=summary, rule=dict(rel_kl_change=dkl, agree_change=dag, chatty_change=dch, passed=passed)),
          open("results/iwaq/phase0_summary.json", "w"), indent=1)
print(f"\nRULE: dynvox+mass vs dynvox: relative KL change {dkl:+.3f}, answer-agreement change {dag:+.3f}, chatty change {dch:+.2f} -> PASS={passed}")
