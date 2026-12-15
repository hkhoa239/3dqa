"""
Pre-run check of the SigLIP focus set (foc=0.25, fsrc=llava, ftxt=full) on DIEM-exact + dynamic voxel, through the
accuracy-run code path (emq_lab main loop, --limit). Checks: exactly K tokens; every focus token is selected; the
selection depends on the question (distinct selections within a scene); identical on repeat; focus time.
-> results/focus_check.json (exit 1 on failure)
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
V = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:foc=0.25:fsrc=llava:ftxt=full"
out = {}
ok = True
for ds, args, K in (("scanqa", [], 787), ("sqa", ["--dataset", "sqa", "--json_path", "data/SQA/SQA_test.json"], 1487)):
    runs = []
    for rep in (0, 1):
        f = f"/tmp/claude-1002/-mnt-data1-cover/742f2271-dcc3-4d46-bc8a-0c766e1d286b/scratchpad/focus_check_{ds}_{rep}.jsonl"
        if os.path.exists(f):
            os.remove(f)
        subprocess.run([sys.executable, "scripts/emq_lab.py", *args, "--budgets", str(K), "--settle_s", "0", "--pca_seed", "0",
                        "--diag", "--limit", "24", "--out", f, "--variants", V], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        rows = [json.loads(l) for l in open(f)]
        runs.append({r["question_id"]: r["res"][f"{V}@{K}"] for r in rows if not r.get("_summary")})
    a, b = runs
    by_scene = {}
    for l in open(f):
        r = json.loads(l)
        if not r.get("_summary"):
            by_scene.setdefault(r["scene_id"], set()).add(r["res"][f"{V}@{K}"]["sel_hash"])
    e = dict(n=len(a), kept_ok=all(x["kept"] == K for x in a.values()),
             repeat_identical=all(a[q]["sel_hash"] == b[q]["sel_hash"] for q in a),
             distinct_selections_per_scene={s: len(h) for s, h in by_scene.items()},
             t_focus_ms=sorted(x.get("t_focus", -1) for x in a.values())[len(a) // 2],
             t_sel_ms=sorted(x["t_sel"] for x in a.values())[len(a) // 2],
             em=sum(x["ok"] for x in a.values()) / len(a))
    e["question_dependent"] = all(v > 1 for s, v in e["distinct_selections_per_scene"].items() if sum(1 for _ in a) > 1)
    ok &= e["kept_ok"] and e["repeat_identical"] and e["question_dependent"]
    out[ds] = e
    print(ds, e, flush=True)
# direct check: every focus token is in the selection (fixed centroids emit themselves as medoids)
sys.argv = ["emq_lab.py", "--settle_s", "0", "--pca_seed", "0"]
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import torch  # noqa: E402
import emq_lab as L  # noqa: E402
torch.set_grad_enabled(False)
lab = L.Lab(L.parse())
lab.diem_metric(1024)
sg = lab.siglip()
anns = json.load(open("data/ScanQA/ScanQA_v1.0_val.json"))
contained = []
for sid in sorted({x["scene_id"] for x in anns})[:4]:
    sc = lab.load_scene(os.path.join("data/scannetv2/ScanQA_uniform12", sid))
    qs = [x for x in anns if x["scene_id"] == sid][:3]
    for K in (787, 2012):
        nf = int(round(0.25 * K))
        sp = lab.space(sc, 1, 1.0, lab.args.voxel, geo=1, avox=0.4, K=K - nf)
        spd = lab.diem_space(sc, sp, 1024, 1.0)
        dense = sg.dense_from_llava(sc["vt"]).reshape(-1, 1152)[sp["vidx"]]
        for x in qs:
            fi = (dense @ sg.text(x["question"].strip())).topk(nf).indices
            r = torch.ones(sp["vidx"].numel(), device=lab.dev)
            r = L.em.diffuse_3d(r, sp["p"], lab.args.sigma, lab.args.eta)
            r = r / r.mean()
            m = L.quantize(lab, sc, K, sp["wcov"] * (lab.args.floor + r).pow(lab.args.gamma), emit="medoid", space=spd,
                           seed=0, revive_impl="nosync", anchor=1.0, anchor_kind="idx", anchor_idx=fi)[0].reshape(-1)
            contained.append((bool(m[sp["vidx"][fi]].all()), int(m.sum()) == K))
out["focus_tokens_all_selected"] = f"{sum(c for c, _ in contained)}/{len(contained)}"
out["exact_K_direct"] = all(k for _, k in contained)
ok &= all(c for c, _ in contained) and out["exact_K_direct"]
print("focus tokens all selected:", out["focus_tokens_all_selected"], "exact K:", out["exact_K_direct"])
json.dump(out, open("results/focus_check.json", "w"), indent=1)
sys.exit(0 if ok else 1)
