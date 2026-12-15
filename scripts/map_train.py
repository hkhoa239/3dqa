"""
[MAP-3D] Train the LLM-attention predictor (LLaVA-NeXT/llava/model/map_predictor.py) on results/map/data.

Target per question: the teacher's question-specific attention t = normalize(clip(a - mean_scene(a), 0)), a = frozen
LLaVA-OV-7B attention (layers 8/12/16/20) over the scene's visual tokens. Loss: cross-entropy -sum_i t_i log p_i
(= KL(t || p) up to a constant). No answers are used. One optimizer step per scene (all its questions).
Model selection: 5% of the training scenes held out (by scene). SQA3D val is reported as an untouched diagnostic.
Metrics: Spearman(p, t), share of t kept by p's top 9% / 2.25% tokens (uniform = 0.09 / 0.0225), oracle share.
-> results/map/predictor.pt, results/map/train_log.json
"""
import glob
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, os.path.join(ROOT, "LLaVA-NeXT"))
import torch  # noqa: E402
from llava.model.map_predictor import AttnPredictor  # noqa: E402

EPOCHS = int(sys.argv[sys.argv.index("--epochs") + 1]) if "--epochs" in sys.argv else 8
LIMIT = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else 0
OUTP = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "results/map/predictor.pt"
LR = float(sys.argv[sys.argv.index("--lr") + 1]) if "--lr" in sys.argv else 3e-4
ACCUM = int(sys.argv[sys.argv.index("--accum") + 1]) if "--accum" in sys.argv else 1
V2 = "--v2" in sys.argv
SMOOTH = float(sys.argv[sys.argv.index("--smooth") + 1]) if "--smooth" in sys.argv else 0.0
CFG = dict(d=512, heads=8, hd=64, ctx_text=2 if V2 else 0, conv_vis=V2, logit_scale=V2)
CHUNK = 12
torch.manual_seed(0)
random.seed(0)
dev = "cuda"
E = torch.load("results/map/embed_tokens.pt").to(dev)            # (vocab, 3584) fp16, LLM input embeddings
files = sorted(glob.glob("results/map/data/train/*.pt"))
if LIMIT:
    files = files[:LIMIT]
rng = random.Random(0)
held = set(rng.sample(files, max(1, len(files) // 20)))
train_f = [f for f in files if f not in held]
held_f = sorted(held)
val_f = sorted(glob.glob("results/map/data/sqaval/*.pt"))
if LIMIT:
    val_f = val_f[:3] if val_f else held_f
print(f"train scenes {len(train_f)}, held-out train scenes {len(held_f)}, SQA3D-val scenes {len(val_f)}", flush=True)
model = AttnPredictor(**CFG).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total = EPOCHS * len(train_f) // ACCUM
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.02 * total)) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))


def targets(att):
    a = att.float()
    qs = (a - a.mean(0, keepdim=True)).clamp_min(0)
    s = qs.sum(1, keepdim=True)
    ok = s[:, 0] > 1e-8
    return qs / s.clamp_min(1e-12), ok


def spearman(x, y):
    rx = torch.argsort(torch.argsort(x)).float()
    ry = torch.argsort(torch.argsort(y)).float()
    rx, ry = rx - rx.mean(), ry - ry.mean()
    return float((rx * ry).sum() / (rx.norm() * ry.norm()).clamp_min(1e-12))


STEP = [0]


def run_scene(f, train):
    d = torch.load(f)
    x = d["proj"].to(dev)
    t, ok = targets(d["att"].to(dev))
    idx = [i for i in range(len(d["suffix_ids"])) if ok[i]]
    if train:
        random.shuffle(idx)
    stats = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        k = model.visual(x)
        loss_total = 0.0
        for c0 in range(0, len(idx), CHUNK):
            preds = []
            for i in idx[c0:c0 + CHUNK]:
                e = E[d["suffix_ids"][i].to(dev)]
                preds.append(model.predict(k, model.queries(e)))
            P = torch.stack(preds)
            T = t[idx[c0:c0 + CHUNK]]
            Tl = (1 - SMOOTH) * T + SMOOTH / T.shape[1] if (train and SMOOTH > 0) else T   # curb overconfidence
            loss = -(Tl * (P + 1e-12).log()).sum(1).mean()
            if train:
                (loss * len(preds) / len(idx) / ACCUM).backward(retain_graph=c0 + CHUNK < len(idx))
            loss_total += float(loss) * len(preds)
            if not train:
                for p, tt in zip(P, T):
                    n = p.numel()
                    srt = tt.sort(descending=True).values
                    m9, m2 = int(0.09 * n), int(0.0225 * n)
                    stats.append(dict(rho=spearman(p.float(), tt), q9=float(tt[p.topk(m9).indices].sum()),
                                      q2=float(tt[p.topk(m2).indices].sum()), o9=float(srt[:m9].sum()), o2=float(srt[:m2].sum())))
    if train:
        STEP[0] += 1
        if STEP[0] % ACCUM == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
    return loss_total / max(len(idx), 1), stats


def evaluate(fs):
    model.eval()
    with torch.no_grad():
        allst, ls = [], []
        for f in fs:
            l_, st_ = run_scene(f, False)
            ls.append(l_)
            allst += st_
    model.train()
    agg = {k: sum(s[k] for s in allst) / len(allst) for k in allst[0]}
    agg["ce"] = sum(ls) / len(ls)
    agg["ce_uniform"] = math.log(8748)
    agg["n"] = len(allst)
    return agg


log, best = [], -1
t0 = time.time()
for ep in range(EPOCHS):
    random.shuffle(train_f)
    tl = [run_scene(f, True)[0] for f in train_f]
    h, v = evaluate(held_f), evaluate(val_f)
    rec = dict(epoch=ep + 1, train_ce=sum(tl) / len(tl), held=h, sqaval=v, t=time.time() - t0)
    log.append(rec)
    print(f"ep {ep + 1}: train ce {rec['train_ce']:.4f} (uniform {math.log(8748):.3f}) held ce {h['ce']:.3f} | held-out: rho {h['rho']:.3f} top9% {h['q9']:.3f} top2.25% {h['q2']:.3f} "
          f"(oracle {h['o9']:.3f}/{h['o2']:.3f}) | SQA3D-val: rho {v['rho']:.3f} top9% {v['q9']:.3f} top2.25% {v['q2']:.3f} "
          f"(oracle {v['o9']:.3f}/{v['o2']:.3f}) | {rec['t']:.0f}s", flush=True)
    if h["q9"] > best:
        best = h["q9"]
        torch.save(dict(state=model.state_dict(), epoch=ep + 1, held=h, sqaval=v, config=CFG),
                   OUTP)
json.dump(log, open(OUTP.replace(".pt", "_log.json"), "w"), indent=1)
print("best held-out top9%", best)
