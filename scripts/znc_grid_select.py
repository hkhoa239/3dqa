"""ZnC dev grid selection (pre-declared before the grid ran, 2026-12-13): on ScanQA devL (3,596 questions, K = 394) and
SQA3D val (3,261, K = 350), seed 0. Choose the config with the highest ScanQA devL EM among those whose SQA3D val EM is
>= the base config's - 0.3; it replaces the base only if its ScanQA devL EM is >= base + 0.3 (else keep the base).
-> results/znc/grid_select.json"""
import json, math
BASE = "r0.5g2l16"
def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
S = {}
for ds, K in (("scanqa", 394), ("sqa", 350)):
    R = [json.loads(l) for l in open(f"results/znc/grid_{ds}.jsonl")]
    keys = sorted({k for r in R for k in r["res"]})
    n = len(R)
    S[ds] = {k: dict(em=100 * sum(r["res"][k]["ok"] for r in R) / n, chatty=100 * sum(r["res"][k]["chatty"] for r in R) / n) for k in keys}
    base = f"znc:{BASE}@{K}"
    for k in keys:
        b = sum(r["res"][k]["ok"] and not r["res"][base]["ok"] for r in R); c = sum(r["res"][base]["ok"] and not r["res"][k]["ok"] for r in R)
        S[ds][k].update(net_vs_base=b - c, p_vs_base=mc(b, c), n=n)
cfgs = [k.split(":")[1].split("@")[0] for k in S["scanqa"] if k.startswith("znc:")]
em = lambda ds, c, K: S[ds][f"znc:{c}@{K}"]["em"]
ok = [c for c in cfgs if em("sqa", c, 350) >= em("sqa", BASE, 350) - 0.3]
best = max(ok, key=lambda c: em("scanqa", c, 394))
chosen = best if em("scanqa", best, 394) >= em("scanqa", BASE, 394) + 0.3 else BASE
out = dict(scores=S, eligible=ok, best_scanqa=best, chosen=chosen)
json.dump(out, open("results/znc/grid_select.json", "w"), indent=1)
print(f"{'config':14s} {'ScanQA devL':>12s} {'SQA3D val':>10s}")
for c in cfgs + ["cut16"]:
    k1, k2 = (f"znc:{c}@394", f"znc:{c}@350") if c != "cut16" else ("cut16@394", "cut16@350")
    print(f"{c:14s} {S['scanqa'][k1]['em']:12.2f} {S['sqa'][k2]['em']:10.2f}   vs base: ScanQA {S['scanqa'][k1]['net_vs_base']:+d} (p {S['scanqa'][k1]['p_vs_base']:.2f}), SQA {S['sqa'][k2]['net_vs_base']:+d} (p {S['sqa'][k2]['p_vs_base']:.2f})")
print("chosen:", chosen)
