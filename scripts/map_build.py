"""
[MAP-3D] Build distillation data for an LLM-attention predictor (offline; training data only).

Scenes: the 563 ScanQA-train / SQA3D-train scenes (none overlaps ScanQA val, SQA3D val or SQA3D test), 12 views
sampled uniformly from data/scannetv2/frames_square (320x240, same as the evaluation frames); plus the 65 SQA3D *val*
scenes from SQA_uniform12 (held-out diagnostics). Per scene, up to 24 ScanQA-train and 24 SQA3D-train questions
(SQA3D: situation + question, as in evaluation), or up to 60 SQA3D-val questions.

Teacher: the frozen LLaVA-OV-7B's attention from the question (suffix) tokens to the visual tokens, heads- and
query-averaged, mean of layers 8/12/16/20 (the deep-dive diagnostic). The visual prefix [header; 12 views] is
question-independent (causal attention), so it is prefilled once per scene and each question runs only its suffix
(Lab.probe); this reuse is offline data generation, not inference.

Saved per scene (results/map/data/<split>/<scene>.pt): proj (V,729,3584) fp16 = the LLM's visual input tokens,
att (Q, V*729) fp16 normalized over visual tokens, suffix token ids per question, question ids/texts, source.
Also saves the LLM input-embedding table once (results/map/embed_tokens.pt) so training needs no LLM.
usage: python scripts/map_build.py [--limit N] [--splits train,sqaval]
"""
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


LIMIT = int(arg("--limit", 0))
SPLITS = arg("--splits", "train,sqaval").split(",")
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, HERE)
os.chdir(ROOT)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import emq_lab as L  # noqa: E402

torch.set_grad_enabled(False)
a = L.parse()
lab = L.Lab(a)
dev = lab.dev
ev = lab.ev
NT = L.NTOK
LAYERS = (8, 12, 16, 20)
OUT = "results/map/data"
random.seed(0)
ld = lambda f: json.load(open(f))
qa_tr, qa_va = ld("data/ScanQA/ScanQA_v1.0_train.json"), ld("data/ScanQA/ScanQA_v1.0_val.json")
sq_tr, sq_va, sq_te = ld("data/SQA/SQA_train.json"), ld("data/SQA/SQA_val.json"), ld("data/SQA/SQA_test.json")
S = lambda d: {x["scene_id"] for x in d}
excl = S(qa_va) | S(sq_te) | S(sq_va)
train_scenes = sorted((S(qa_tr) | S(sq_tr)) - excl)
assert not (set(train_scenes) & excl)


def by_scene(d):
    out = {}
    for x in d:
        out.setdefault(x["scene_id"], []).append(x)
    return out


QA_TR, SQ_TR, SQ_VA = by_scene(qa_tr), by_scene(sq_tr), by_scene(sq_va)
if not os.path.exists("results/map/embed_tokens.pt"):
    os.makedirs("results/map", exist_ok=True)
    torch.save(lab.embed.weight.detach().half().cpu(), "results/map/embed_tokens.pt")


def frames_train(sid):
    fs = ev.list_first_n_frames(f"data/scannetv2/frames_square/{sid}/color")
    idx = np.linspace(0, len(fs) - 1, 12).round().astype(int)
    return [fs[i] for i in idx]


def frames_eval(sid):
    return ev.list_first_n_frames(f"data/scannetv2/SQA_uniform12/{sid}/color")


def suffix_ids(question, V):
    """the token ids after the image tokens, exactly as Lab.prompt_parts builds them"""
    q = L.DEFAULT_IMAGE_TOKEN * V + f"{question} \n\n"
    conv = L.copy.deepcopy(L.conv_templates["qwen_1_5"])
    conv.append_message(conv.roles[0], q)
    conv.append_message(conv.roles[1], None)
    ids = L.tokenizer_image_token(conv.get_prompt(), lab.tok, L.IMAGE_TOKEN_INDEX, return_tensors="pt")
    pos = torch.where(ids == L.IMAGE_TOKEN_INDEX)[0]
    return ids[int(pos[-1]) + 1:]


def qtext(x):
    sit = (x.get("situation") or "").strip()
    bare = x["question"].strip()
    return (sit + a.sit_join + bare) if sit else bare


def build(split, sid, frame_paths, qs):
    path = f"{OUT}/{split}/{sid}.pt"
    if os.path.exists(path):
        return 0
    imgs = torch.stack([ev.load_image(p).to(dtype=torch.float16, device=dev) for p in frame_paths])
    vt = lab.model.get_model().get_vision_tower()(imgs)
    proj = lab.model.get_model().mm_projector(vt)
    V = proj.shape[0]
    sc = dict(V=V, proj=proj)
    vis, gidx = lab.visual_blocks(sc, torch.ones(V, NT, dtype=torch.bool, device=dev))
    keep = gidx >= 0
    t0, _ = lab.prompt_parts(qtext(qs[0][1]), V)
    s = t0.shape[0] + vis.shape[0]
    cache = lab.prefill(torch.cat([t0, vis], 0))
    atts, sids, qids, texts, srcs = [], [], [], [], []
    for src, x in qs:
        q = qtext(x)
        ids = suffix_ids(q, V)
        t1 = lab.embed(ids.to(dev))
        att = lab.probe(cache, s, t1, LAYERS)
        av = torch.zeros(V * NT, device=dev)
        av[gidx[keep]] = att[t0.shape[0]:][keep]
        av = av / av.sum().clamp_min(1e-12)
        atts.append(av.half().cpu())
        sids.append(ids.cpu())
        qids.append(str(x["question_id"]))
        texts.append(q)
        srcs.append(src)
    os.makedirs(f"{OUT}/{split}", exist_ok=True)
    torch.save(dict(proj=proj.half().cpu(), att=torch.stack(atts), suffix_ids=sids, qids=qids, questions=texts,
                    source=srcs, frames=[os.path.basename(p) for p in frame_paths]), path)
    del cache
    return len(qs)


t_start, n_q = time.time(), 0
jobs = []
if "train" in SPLITS:
    for sid in train_scenes:
        qs = [("scanqa", x) for x in random.sample(QA_TR.get(sid, []), min(24, len(QA_TR.get(sid, []))))] + \
             [("sqa", x) for x in random.sample(SQ_TR.get(sid, []), min(24, len(SQ_TR.get(sid, []))))]
        if qs:
            jobs.append(("train", sid, frames_train, qs))
if "sqaval" in SPLITS:
    for sid in sorted(SQ_VA):
        if os.path.exists(f"data/scannetv2/SQA_uniform12/{sid}"):
            jobs.append(("sqaval", sid, frames_eval, [("sqa", x) for x in SQ_VA[sid][:60]]))
if LIMIT:
    jobs = jobs[:LIMIT]
for i, (split, sid, ff, qs) in enumerate(jobs):
    n_q += build(split, sid, ff(sid), qs)
    if i % 20 == 0:
        print(f"[{i + 1}/{len(jobs)}] {split} {sid} questions={n_q} t={time.time() - t_start:.0f}s", flush=True)
print(f"DONE {len(jobs)} scenes, {n_q} questions, {time.time() - t_start:.0f}s")
