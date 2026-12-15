"""
[EMQ] End-to-end latency of one question, with nothing cached or amortized.

Every run starts from the files on disk and ends with the decoded answer:
  load    read and preprocess the 12 RGB views, depth maps and poses (CPU)
  vision  SigLIP + projector
  geo     EMQ geometry: back-projection, padding mask, hole fill, PCA-64 embedding, voxel prior
  prefill LLM prefill of header + all 8,748 visual tokens (the KV cache the probe reads), built fresh
  probe   question tokens over that cache to layer 20 -> relevance
  select  3D smoothing, weights, weighted e-means, medoid emission
  answer  prefill of the K-token sequence + greedy decoding to the end of the answer
Reference ("all tokens"): load + vision + answer with all 8,748 tokens, no pruning.
Each (budget) is run --reps times from scratch after one warm-up; medians are reported.

  python scripts/bench_e2e.py --out results/timing/bench_e2e.json
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import emq_lab as L  # noqa: E402  (sets cwd to the repo root)
import torch  # noqa: E402
from llava.model import emeans as em  # noqa: E402
from bench_time import lab_args, load_inputs, vision  # noqa: E402

BUDGETS = [175, 437, 787, 1225, 2012, 3499, 4724]


def sync():
    torch.cuda.synchronize()


def geometry(lab, imgs, depths, poses, intrinsic, vt, voxel=0.1):
    """EMQ scene geometry and embedding (fill=1, lam=1, rank=64, coverage voxel `voxel`), as in emq_lab."""
    V, G, P, NT = len(depths), L.GRID, L.PATCH, L.NTOK
    Hc = G * P
    xyz = torch.zeros(V, NT, 3, device=lab.dev)
    frac = torch.zeros(V, NT, device=lab.dev)
    for b in range(V):
        world = lab.model.compute_projection(intrinsic, depths[b], poses[b])[:Hc, :Hc]
        ok = (depths[b][:Hc, :Hc] > 0).float()
        cnt = ok.reshape(G, P, G, P).sum((1, 3))
        s = (world * ok[..., None]).reshape(G, P, G, P, 3).sum((1, 3))
        xyz[b] = (s / cnt.clamp_min(1)[..., None]).reshape(NT, 3)
        frac[b] = (cnt / (P * P)).reshape(NT)
    pix = imgs[:, :, :Hc, :Hc].float().reshape(V, 3, G, P, G, P)
    is_pad = (pix.amax(dim=(1, 3, 5)) - pix.amin(dim=(1, 3, 5)) < 1e-6).reshape(V, NT)
    valid = (frac >= 0.5) & ~is_pad & torch.isfinite(xyz).all(-1)
    xyz_f, valid_f = L.fill_holes(xyz, valid, ~is_pad)
    vidx = torch.where(valid_f.reshape(-1))[0]
    p = xyz_f.reshape(-1, 3)[vidx]
    Z, _ = em.joint_embedding(vt.reshape(-1, vt.shape[-1])[vidx], p, lam=1.0, rank=64)
    wcov = em.voxel_density_weights(p, voxel)
    return dict(vidx=vidx, Z=Z, wcov=wcov, p=p, batches=None, A=Z[:, 3:])


@torch.inference_mode()
def run_once(lab, scene_dir, question, K, mode="emq"):
    """One question end to end; K=None means no pruning (all tokens).
    mode: "emq" (scene prefill of all 28 layers + cached probe at layer 20, as in the accuracy runs),
          "l<L>" (no scene prefill: one-pass probe up to layer L, e.g. l20, l2, l0),
          "norel" (no relevance: coverage-prior weights only, no LLM pass before the answer),
          "sg" / "sgapp" (LLM-free relevance from SigLIP: patch-text cosine from LLaVA's own tower output + SigLIP's
                          last layer/head and text tower; "sgapp" adds appearance mass equalization, beta=1, k=16).
    Options appended with "+": "sal" (SigLIP pooling-probe saliency, w *= (s/mean s)^0.5), "anc" (anchored e-means,
    alpha=0.4), "v<edge>" (coverage voxel edge in m, default 0.1). E.g. "norel+sal+anc", "sgapp+v0.4"."""
    base, *opts = mode.split("+")
    voxel = next((float(o[1:]) for o in opts if o.startswith("v")), 0.1)
    mode = base
    t = {}
    sync(); t0 = time.perf_counter()
    imgs, depths, poses, intrinsic = load_inputs(lab, scene_dir)
    sync(); t["load"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    vt, proj = vision(lab, imgs)
    sync(); t["vision"] = time.perf_counter() - t0
    V = vt.shape[0]
    sc = dict(V=V, vt=vt, proj=proj)
    h0, h1 = lab.prompt_parts(question, V)
    if K is None:
        mask = torch.ones(V, L.NTOK, dtype=torch.bool, device=lab.dev)
    else:
        t0 = time.perf_counter()
        sp = geometry(lab, imgs, depths, poses, intrinsic, vt, voxel)
        sync(); t["geo"] = time.perf_counter() - t0
        if mode == "norel":
            w = sp["wcov"]
            t0 = time.perf_counter()
        elif mode in ("sg", "sgapp"):
            t0 = time.perf_counter()
            sg = lab.siglip()
            dense = sg.dense_from_llava(vt).reshape(-1, vt.shape[-1])
            r = sg.relevance(dense[sp["vidx"]], sg.text(question))
            sync(); t["probe"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            r = em.diffuse_3d(r, sp["p"], 0.5, 0.5)
            r = r / r.mean().clamp_min(1e-12)
            w = sp["wcov"] * (0.1 + r)
            if mode == "sgapp":
                dk = L.knn_mean_dist(sp["A"], 16)
                w = w * dk / dk.mean().clamp_min(1e-12)
        else:
            t0 = time.perf_counter()
            vis_full, gidx = lab.visual_blocks(sc, torch.ones(V, L.NTOK, dtype=torch.bool, device=lab.dev))
            pre = torch.cat([h0, vis_full], 0)
            if mode == "emq":
                cache = lab.prefill(pre)
                sync(); t["prefill"] = time.perf_counter() - t0
                t0 = time.perf_counter()
                att = lab.probe(cache, pre.shape[0], h1, [20], "all")
                del cache
            else:
                att = lab.probe_direct(torch.cat([pre, h1], 0), pre.shape[0], h1.shape[0], int(mode[1:]))
            vis_att = att[h0.shape[0]:]
            keep = gidx >= 0
            score = torch.zeros(V * L.NTOK, device=lab.dev)
            score[gidx[keep]] = vis_att[keep]
            sync(); t["probe"] = time.perf_counter() - t0
            t0 = time.perf_counter()
            r = em.diffuse_3d(score.float()[sp["vidx"]], sp["p"], 0.5, 0.5)
            r = r / r.mean().clamp_min(1e-12)
            w = sp["wcov"] * (0.1 + r)
        if "sal" in opts:
            s_ = lab.siglip().saliency_from_llava(vt).reshape(-1)[sp["vidx"]]
            w = w * (s_ / s_.mean().clamp_min(1e-12)).clamp_min(1e-6).pow(0.5)
        mask, _, _, _ = L.quantize(lab, sc, K, w, emit="medoid", space=sp, anchor=0.4 if "anc" in opts else 0.0)
        sync(); t["select"] = time.perf_counter() - t0
    t0 = time.perf_counter()
    vis, _ = lab.visual_blocks(sc, mask)
    ans, _, ntok = lab.answer_fresh(h0, vis, h1)
    sync(); t["answer"] = time.perf_counter() - t0
    t["total"] = sum(t.values())
    kept = int(mask.sum())
    del sc, vt, proj, imgs, depths
    torch.cuda.empty_cache()
    return t, ans, ntok, kept


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--qidx", type=int, default=0, help="index of the ScanQA val question")
    p.add_argument("--out", default="results/timing/bench_e2e.json")
    p.add_argument("--modes", default="emq", help="comma list of emq, l20, l2, l0, norel, sg, sgapp")
    p.add_argument("--budgets", default=",".join(map(str, BUDGETS)))
    p.add_argument("--no_ref", action="store_true", help="skip the all-token reference")
    a = p.parse_args()
    lab = L.Lab(lab_args())
    q = json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))[a.qidx]
    scene_dir = os.path.join("data/scannetv2/ScanQA_uniform12", q["scene_id"])
    print(f"question {q['question_id']}: {q['question']}  (GT {q['answers']})", flush=True)
    modes = a.modes.split(",")
    budgets = [int(x) for x in a.budgets.split(",")]
    for m in modes:
        run_once(lab, scene_dir, q["question"], 787, m)      # warm-up, not recorded
    out = dict(question_id=q["question_id"], question=q["question"], gpu=torch.cuda.get_device_name(0), rows=[])
    jobs = [(K, m) for m in modes for K in budgets] + ([] if a.no_ref else [(None, "all")])
    # repetitions are interleaved across jobs, so load from other GPU processes hits every job alike
    allruns = {j: [] for j in jobs}
    for _ in range(a.reps):
        for K, m in jobs:
            allruns[(K, m)].append(run_once(lab, scene_dir, q["question"], K, "emq" if m == "all" else m))
    for K, m in jobs:
        runs = allruns[(K, m)]
        stages = {k: 1000 * statistics.median(r[0][k] for r in runs) for k in runs[0][0]}
        row = dict(K=K, mode=m, kept=runs[0][3], answer=runs[0][1], out_tokens=runs[0][2], ms=stages)
        out["rows"].append(row)
        name = "all tokens" if K is None else f"{m} K={K}"
        print(f"{name:11s} " + " ".join(f"{k} {v:7.1f}" for k, v in stages.items()) +
              f" | {runs[0][2]} tok -> {runs[0][1]!r}", flush=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
