"""
Held-out, label-free choice of the SigLIP relevance signal for the focus set (no answers used; SQA3D *val* split,
disjoint from ScanQA val and SQA3D test questions). For each candidate (feature source x text mode), agreement with
the full-context LLM's question-specific attention (analysis instrument only, never used by the method):
Spearman, question-specific mass kept by the signal's top 2.25% (= the focus set size 0.25*K at K = 787 of 8748
tokens) and top 9%, and timing of the feature path. Pre-declared rule: among the sources that add no extra vision
pass (llava, clear), take the best mean Spearman; report pixels for reference. -> results/focus_signal_check.json
"""
import json
import os
import statistics as stt
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
import deep_dive_sel_helpers as H  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
NT = L.NTOK
val = json.load(open("data/SQA/SQA_val.json"))
by_scene = {}
for x in val:
    by_scene.setdefault(x["scene_id"], []).append(x)


def frames_dir(sid):
    for r in ("data/scannetv2/SQA_uniform12", "data/scannetv2/ScanQA_uniform12"):
        if os.path.exists(os.path.join(r, sid)):
            return os.path.join(r, sid)
    return None


scenes = [s for s in sorted(by_scene) if frames_dir(s)][::6][:10]
sg = lab.siglip()
SRC = {"pixels": lambda sc: sg.dense_from_pixels(sc["images"]), "llava": lambda sc: sg.dense_from_llava(sc["vt"]),
       "clear": lambda sc: sg.dense_from_llava_clear(sc["vt"])}
TXT = ("full", "question", "content")


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


res = {f"{s}|{t}": [] for s in SRC for t in TXT}
tim = {s: [] for s in SRC}
for sid in scenes:
    sc = lab.load_scene(frames_dir(sid))
    sp = lab.space(sc, 1, 1.0, a.voxel, geo=1, K=787)
    vidx = sp["vidx"]
    n = vidx.numel()
    vis, gidx = lab.visual_blocks(sc, torch.ones(sc["V"], NT, dtype=torch.bool, device=dev))
    keep = gidx >= 0
    dense = {}
    for s, f in SRC.items():
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        d = f(sc)
        torch.cuda.synchronize()
        tim[s].append(1e3 * (time.perf_counter() - t0))
        dense[s] = d.reshape(-1, d.shape[-1])[vidx]
    qs = by_scene[sid][:40]
    atts = []
    for x in qs:
        sit = (x.get("situation") or "").strip()
        question = (sit + a.sit_join + x["question"].strip()) if sit else x["question"].strip()
        t0_, t1_ = lab.prompt_parts(question, sc["V"])
        att = H.oracle_attention(lab, torch.cat([t0_, vis, t1_], 0), t0_.shape[0] + vis.shape[0], t1_.shape[0])
        av = torch.zeros(sc["V"] * NT, device=dev)
        av[gidx[keep]] = att[t0_.shape[0]:][keep]
        atts.append((x, question, av[vidx]))
    mean_att = torch.stack([v for *_, v in atts]).mean(0)
    for x, question, av in atts:
        qspec = (av - mean_att).clamp_min(0)
        top5 = qspec.topk(max(1, int(0.05 * n))).indices
        texts = {"full": sg.text(question), "question": sg.text(x["question"].strip()),
                 "content": sg.text(x["question"].strip(), "content")}
        for s in SRC:
            for t in TXT:
                r = dense[s] @ texts[t]
                e = dict(rho=spearman(r, qspec))
                for f in (0.0225, 0.09):
                    k = int(f * n)
                    tk = r.topk(k).indices
                    e[f"mass_{f}"] = float(qspec[tk].sum() / qspec.sum().clamp_min(1e-12))
                m = torch.zeros(n, dtype=torch.bool, device=dev)
                m[r.topk(int(0.09 * n)).indices] = True
                e["recall5"] = float(m[top5].float().mean())
                res[f"{s}|{t}"].append(e)
    print(sid, len(atts), flush=True)

summ = {k: {m: stt.mean(e[m] for e in v) for m in v[0]} for k, v in res.items()}
cheap = {k: v for k, v in summ.items() if not k.startswith("pixels")}
choice = max(cheap, key=lambda k: cheap[k]["rho"])
out = dict(split="SQA3D val", scenes=scenes, n_questions=len(res["llava|full"]), summary=summ,
           feature_ms={s: stt.median(v) for s, v in tim.items()}, choice=choice,
           rule="best mean Spearman among sources without an extra vision pass (llava, clear)")
json.dump(out, open("results/focus_signal_check.json", "w"), indent=1)
print("| source | text | Spearman | q-mass top 2.25% | q-mass top 9% | recall top-5% @9% |\n|---|---|---|---|---|---|")
for k, v in summ.items():
    s, t = k.split("|")
    print(f"| {s} | {t} | {v['rho']:+.3f} | {v['mass_0.0225']:.3f} | {v['mass_0.09']:.3f} | {v['recall5']:.3f} |")
print("feature ms:", out["feature_ms"], "| CHOICE:", choice)
