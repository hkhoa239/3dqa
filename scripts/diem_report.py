"""
[DIEM] Paired SQA3D report: CoVeR vs original question-free EMQ vs DIEM, aligned by question id.

usage: python scripts/diem_report.py results/emq/diem/sqa_1225.jsonl results/emq/diem/sqa_3499.jsonl [--json out.json]
"""
import json
import math
import sys
from collections import defaultdict

R = "wem:pool=full:fill=1:rel=none"
NAMES = [("CoVeR", "cover"), ("Original EMQ", R), ("DIEM", R + ":diem=128")]
NTOT = 8748


def mcnemar(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(path):
    rows = {}
    for line in open(path):
        r = json.loads(line)
        if r.get("_summary"):
            continue
        q = r["question_id"]
        if q in rows:
            rows[q]["res"].update(r["res"])
        else:
            rows[q] = r
    return rows


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def report(path):
    rows = load(path)
    K = None
    for r in rows.values():
        for k in r["res"]:
            K = int(k.split("@")[1])
            break
        break
    keys = {n: f"{v}@{K}" for n, v in NAMES}
    qs = [q for q, r in rows.items() if all(k in r["res"] for k in keys.values())]
    out = {"budget": K, "pct": round(100 * K / NTOT), "n": len(qs), "n_scenes": len({rows[q]["scene_id"] for q in qs}),
           "methods": {}}
    ok = {n: [bool(rows[q]["res"][k]["ok"]) for q in qs] for n, k in keys.items()}
    for n, k in keys.items():
        res = [rows[q]["res"][k] for q in qs]
        d = {"em": 100 * sum(ok[n]) / len(qs), "kept": mean([x["kept"] for x in res]),
             "t_sel_ms": mean([x["t_sel"] for x in res]), "t_gen_ms": mean([x["t_gen"] for x in res]),
             "t_e2e_ms": mean([x["t_sel"] + x["t_gen"] for x in res]),
             "peak_gb": max([x.get("peak_gb", float("nan")) for x in res]),
             "kept_min": min(x["kept"] for x in res), "kept_max": max(x["kept"] for x in res)}
        for ref in ("CoVeR", "Original EMQ"):
            if ref == n:
                continue
            b = sum(1 for x, y in zip(ok[n], ok[ref]) if x and not y)
            c = sum(1 for x, y in zip(ok[n], ok[ref]) if y and not x)
            d[f"vs {ref}"] = {"delta_pp": d["em"] - 100 * sum(ok[ref]) / len(qs), "newly_correct": b,
                              "newly_incorrect": c, "net": b - c, "p": mcnemar(b, c)}
        if "diem" in k:
            first = defaultdict(list)
            for q in qs:
                x = rows[q]["res"][k]
                if x.get("t_diem") is not None:
                    first[rows[q]["scene_id"]].append(x["t_diem"])
            per_scene = [max(v) for v in first.values()]          # the scene's first question builds the cache
            d["t_diem_scene_ms"] = mean(per_scene)
            d["t_diem_scene_max_ms"] = max(per_scene) if per_scene else float("nan")
            hashes = defaultdict(set)
            for q in qs:
                h = rows[q]["res"][k].get("sel_hash")
                if h:
                    hashes[rows[q]["scene_id"]].add(h)
            d["scenes_with_one_selection"] = sum(1 for v in hashes.values() if len(v) == 1)
            d["scenes_hashed"] = len(hashes)
        out["methods"][n] = d
    return out


def table(reps):
    lines = ["| Method | Budget | EM (%) | Δ vs CoVeR (pp) | Δ vs EMQ (pp) | New correct / new wrong vs CoVeR | "
             "Net vs CoVeR | McNemar p vs CoVeR | Net vs EMQ | McNemar p vs EMQ | Selection (ms) | "
             "Sel. + generate (ms) | Peak GPU (GB) | Kept |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for rp in reps:
        for n, _ in NAMES:
            d = rp["methods"][n]
            vc, ve = d.get("vs CoVeR"), d.get("vs Original EMQ")
            dash = "–"
            c1 = dash if vc is None else "%+.2f" % vc["delta_pp"]
            c2 = dash if ve is None else "%+.2f" % ve["delta_pp"]
            c3 = dash if vc is None else "+%d / −%d" % (vc["newly_correct"], vc["newly_incorrect"])
            c4 = dash if vc is None else "%+d" % vc["net"]
            c5 = dash if vc is None else "%.3f" % vc["p"]
            c6 = dash if ve is None else "%+d" % ve["net"]
            c7 = dash if ve is None else "%.3f" % ve["p"]
            lines.append("| %s | %d%% (%d) | %.2f | %s | %s | %s | %s | %s | %s | %s | %.1f | %.0f | %.2f | %.0f |" % (
                n, rp["pct"], rp["budget"], d["em"], c1, c2, c3, c4, c5, c6, c7, d["t_sel_ms"], d["t_e2e_ms"],
                d["peak_gb"], d["kept"]))
    return "\n".join(lines)


if __name__ == "__main__":
    paths = [p for p in sys.argv[1:] if p.endswith(".jsonl")]
    reps = [report(p) for p in paths]
    for rp in reps:
        print(f"budget {rp['budget']}: {rp['n']} questions, {rp['n_scenes']} scenes")
    print(table(reps))
    if "--json" in sys.argv:
        json.dump(reps, open(sys.argv[sys.argv.index("--json") + 1], "w"), indent=1)
