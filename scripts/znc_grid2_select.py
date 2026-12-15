"""ZnC dev grid, round 2 (pre-declared 2026-12-14, before the run): prefix share 0.7 and 0.8 (gamma 2, cut at 16)
against the current choice r0.65g2l16 (round 1, results/znc/grid_select.json), on the same questions: ScanQA devL
(3,596, K = 394) and SQA3D val (3,261, K = 350), seed 0. r0.65's answers come from round 1 (results/znc/grid_{ds}.jsonl).
Rule (same thresholds as round 1): among the candidates whose SQA3D val EM >= r0.65's - 0.3, take the highest ScanQA
devL EM; it replaces r0.65 only if that EM >= r0.65's + 0.3. Otherwise r0.65 stays.
Configurations tried on dev so far: 9 (7 in round 1, 2 here); the winner's dev margin is optimistic for that reason.
-> results/znc/grid2_select.json; prints the chosen config on the last line."""
import json
import math

CUR, CANDS = "r0.65g2l16", ["r0.7g2l16", "r0.8g2l16"]


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


S = {}
for ds, K in (("scanqa", 394), ("sqa", 350)):
    old = {json.loads(l)["question_id"]: json.loads(l)["res"] for l in open(f"results/znc/grid_{ds}.jsonl")}
    new = {json.loads(l)["question_id"]: json.loads(l)["res"] for l in open(f"results/znc/grid2_{ds}.jsonl")}
    qs = [q for q in new if q in old]
    n = len(qs)
    cur = [old[q][f"znc:{CUR}@{K}"]["ok"] for q in qs]
    S[ds] = {CUR: dict(em=100 * sum(cur) / n, n=n)}
    for c in CANDS:
        x = [new[q][f"znc:{c}@{K}"]["ok"] for q in qs]
        b = sum(a and not y for a, y in zip(x, cur))
        d = sum(y and not a for a, y in zip(x, cur))
        S[ds][c] = dict(em=100 * sum(x) / n, n=n, net_vs_cur=b - d, p_vs_cur=mc(b, d),
                        macs_ratio_max=max(new[q][f"znc:{c}@{K}"]["macs_ratio"] for q in qs))
ok = [c for c in CANDS if S["sqa"][c]["em"] >= S["sqa"][CUR]["em"] - 0.3]
best = max(ok, key=lambda c: S["scanqa"][c]["em"]) if ok else None
chosen = best if best and S["scanqa"][best]["em"] >= S["scanqa"][CUR]["em"] + 0.3 else CUR
json.dump(dict(scores=S, eligible=ok, best_scanqa=best, chosen=chosen,
               complete=S["scanqa"][CUR]["n"] == 3596 and S["sqa"][CUR]["n"] == 3261),
          open("results/znc/grid2_select.json", "w"), indent=1)
for c in [CUR] + CANDS:
    a, b = S["scanqa"][c], S["sqa"][c]
    extra = "" if c == CUR else (f"  vs {CUR}: ScanQA {a['net_vs_cur']:+d} (p {a['p_vs_cur']:.2f}), SQA {b['net_vs_cur']:+d} "
                                 f"(p {b['p_vs_cur']:.2f}); max compute ratio {max(a['macs_ratio_max'], b['macs_ratio_max']):.4f}")
    print(f"{c:12s} ScanQA devL {a['em']:.2f}  SQA3D val {b['em']:.2f}{extra}")
print("chosen:", chosen)
