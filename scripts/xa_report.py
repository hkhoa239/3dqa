"""
[DIEM-exact family] Seed-0 accuracy of DIEM-exact (fixed 0.1 m prior), DIEM-exact + voxel skeleton (anc=0.4) and,
when present, DIEM-exact + dynamic voxel (avox=0.4), each paired by question id with CoVeR (deterministic) at the
target budgets (ScanQA 9/14/23%, SQA3D 8/17/26%). Also: DIEM r128 3-seed mean from results/diem_final.json, the
published CoVeR Table 2 values, and a ScanQA per-question-type breakdown (EM and net vs CoVeR). -> results/xa_report.json
"""
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

D = "results/emq/diem/"
BASE = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns"
VARS = {"DIEM-exact": ("ex", BASE), "+skeleton": ("xa", BASE + ":anc=0.4"), "+dynvox": ("xd", BASE + ":avox=0.4")}
PUB = {("scanqa", 787): (27.1, 81.4, 41.5), ("scanqa", 1225): (27.9, 82.4, 42.2), ("scanqa", 2012): (28.5, 85.5, 43.2),
       ("sqa", 700): (48.6,), ("sqa", 1487): (51.2,), ("sqa", 2274): (51.7,)}
PCT = {787: "9%", 1225: "14%", 2012: "23%", 700: "8%", 1487: "17%", 2274: "26%"}
COVER = {("scanqa", 787): "scanqa_787", ("scanqa", 1225): "scanqa_1225", ("scanqa", 2012): "scanqa_2012",
         ("sqa", 700): "ns_sqa_700", ("sqa", 1487): "ns_sqa_1487", ("sqa", 2274): "ns_sqa_2274"}
r128 = json.load(open("results/diem_final.json"))["accuracy"]


def load(name):
    rows = {}
    if not os.path.exists(D + name + ".jsonl"):
        return rows
    for line in open(D + name + ".jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(r["question_id"], r)["res"].update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def qtype(q):
    q = q.lower().strip()
    w = q.split()
    if w[0] == "what":
        if any(p in q for p in (" on ", " next to ", " beside ", " under ", " above ", " behind ", " in front of ", " near ")):
            return "what (relation)"
        if "color" in q:
            return "what color"
        return "what (other)"
    return w[0] if w[0] in ("where", "how", "which", "is", "what") else "other"


out = {}
for (ds, K), cov in COVER.items():
    rows = load(cov)
    keys = {"CoVeR": f"cover@{K}"}
    for name, (pre, v) in VARS.items():
        extra = load(f"{pre}_{ds}_{K}")
        if len(extra) < 0.99 * len(rows):          # missing or still running: report only complete runs
            continue
        for q, r in extra.items():
            if q in rows:
                rows[q]["res"].update(r["res"])
        keys[name] = f"{v}@{K}"
    qs = [q for q, r in rows.items() if all(k in r["res"] for k in keys.values())]
    base = [rows[q]["res"][keys["CoVeR"]]["ok"] for q in qs]
    res = {"n": len(qs), "pub": PUB[(ds, K)], "methods": {}, "types": {}}
    for name, key in keys.items():
        ok = [rows[q]["res"][key]["ok"] for q in qs]
        d = {"em": 100 * sum(ok) / len(qs)}
        if ds == "scanqa":
            cands = [rows[q]["res"][key]["answer"] for q in qs]
            refs = [rows[q]["gts"] for q in qs]
            d.update(cider=100 * cider_d(cands, refs), rouge=100 * rouge_l(cands, refs),
                     words=sum(len(c.split()) for c in cands) / len(cands))
        if name != "CoVeR":
            b = sum(x and not y for x, y in zip(ok, base))
            c = sum(y and not x for x, y in zip(ok, base))
            d.update(net=b - c, p=mc(b, c),
                     same_answer=100 * sum(rows[q]["res"][key]["answer"] == rows[q]["res"][keys["CoVeR"]]["answer"] for q in qs) / len(qs))
        res["methods"][name] = d
        if ds == "scanqa":
            for t in sorted({qtype(rows[q]["question"]) for q in qs}):
                idx = [i for i, q in enumerate(qs) if qtype(rows[q]["question"]) == t]
                e = res["types"].setdefault(t, {"n": len(idx)})
                e[name] = dict(em=100 * sum(ok[i] for i in idx) / len(idx),
                               net=sum(ok[i] and not base[i] for i in idx) - sum(base[i] and not ok[i] for i in idx))
    a = r128.get(f"{ds}@{K}", {}).get("agg", {}).get("DIEM")
    res["r128_3seed"] = {f: a[f][:2] for f in ("em", "cider", "rouge") if a and f in a}
    # dynamic voxel, seeds 1 and 2 (results/emq/diem/xd_seeds_*.jsonl), paired with CoVeR on the same questions
    sd = load(f"xd_seeds_{ds}_{K}")
    skeys = {s: f"{VARS['+dynvox'][1]}:seed={s}@{K}" for s in (1, 2)}
    if "+dynvox" in res["methods"] and sd and all(q in sd and all(k in sd[q]["res"] for k in skeys.values()) for q in qs):
        per = {0: res["methods"]["+dynvox"]}
        for s, key in skeys.items():
            ok = [sd[q]["res"][key]["ok"] for q in qs]
            d = {"em": 100 * sum(ok) / len(qs)}
            if ds == "scanqa":
                cands = [sd[q]["res"][key]["answer"] for q in qs]
                d.update(cider=100 * cider_d(cands, [rows[q]["gts"] for q in qs]),
                         rouge=100 * rouge_l(cands, [rows[q]["gts"] for q in qs]))
            b = sum(x and not y for x, y in zip(ok, base))
            c = sum(y and not x for x, y in zip(ok, base))
            d.update(net=b - c, p=mc(b, c))
            per[s] = d
        import statistics as stt
        agg = {f: (stt.mean(per[s][f] for s in per), stt.pstdev([per[s][f] for s in per]))
               for f in ("em", "cider", "rouge") if per[0].get(f) is not None}
        res["dynvox_seeds"] = dict(per_seed=per, agg=agg)
    out[f"{ds}@{K}"] = res
json.dump(out, open("results/xa_report.json", "w"), indent=1)

f2 = lambda x: f"{x:.2f}"
for ds in ("scanqa", "sqa"):
    names = None
    print(f"\n### {ds} (seed 0; net vs CoVeR, McNemar p)\n")
    for key, r in out.items():
        if not key.startswith(ds + "@"):
            continue
        K = int(key.split("@")[1])
        if names is None:
            names = ["DIEM-exact", "+skeleton", "+dynvox"]
            hdr = ["Budget", "CoVeR published", "CoVeR (ours)", "DIEM r128 (3 seeds)"] + names
            print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        c = r["methods"]["CoVeR"]
        a = r["r128_3seed"]
        if ds == "scanqa":
            cells = [" / ".join(map(str, r["pub"])), f"{f2(c['em'])} / {f2(c['cider'])} / {f2(c['rouge'])}",
                     " / ".join(f"{a[f][0]:.2f}±{a[f][1]:.2f}" for f in ("em", "cider", "rouge"))]
            for n in names:
                m = r["methods"].get(n)
                cells.append("running" if m is None else f"{f2(m['em'])} / {f2(m['cider'])} / {f2(m['rouge'])} ({m['net']:+d}, p={m['p']:.3f})")
        else:
            cells = [str(r["pub"][0]), f2(c["em"]), f"{a['em'][0]:.2f}±{a['em'][1]:.2f}"]
            for n in names:
                m = r["methods"].get(n)
                cells.append("running" if m is None else f"{f2(m['em'])} ({m['net']:+d}, p={m['p']:.3f})")
        print(f"| {PCT[K]} ({K}) | " + " | ".join(cells) + " |")
for K in (787, 1225, 2012):
    r = out[f"scanqa@{K}"]
    names = list(r["methods"])
    print(f"\n### ScanQA {PCT[K]} by question type (EM; net vs CoVeR)\n")
    print("| type | n | " + " | ".join(names) + " |\n|" + "---|" * (len(names) + 2))
    for t, e in sorted(r["types"].items(), key=lambda kv: -kv[1]["n"]):
        cells = [f"{e[n]['em']:.1f}" + ("" if n == "CoVeR" else f" ({e[n]['net']:+d})") for n in names]
        print(f"| {t} | {e['n']} | " + " | ".join(cells) + " |")
    print("answer words: " + ", ".join(f"{n} {r['methods'][n]['words']:.2f}" for n in names) +
          "; same answer as CoVeR: " + ", ".join(f"{n} {r['methods'][n]['same_answer']:.0f}%" for n in names if n != "CoVeR"))
print("\nWROTE results/xa_report.json")

# ---- DIEM-exact + dynamic voxel over seeds 0, 1, 2 (when the seed runs are complete)
for ds in ("scanqa", "sqa"):
    rows_ = [(k, r) for k, r in out.items() if k.startswith(ds + "@") and "dynvox_seeds" in r]
    if not rows_:
        continue
    print(f"\n### {ds}: DIEM-exact + dynamic voxel, seeds 0/1/2 (mean ± std; net vs CoVeR per seed, McNemar p)\n")
    if ds == "scanqa":
        print("| Budget | CoVeR published | CoVeR (ours) | dynvox EM | dynvox CIDEr | dynvox ROUGE-L | net per seed (p) |\n|---|---|---|---|---|---|---|")
    else:
        print("| Budget | CoVeR published | CoVeR (ours) | dynvox EM | net per seed (p) |\n|---|---|---|---|---|")
    for k, r in rows_:
        K = int(k.split("@")[1])
        g, c = r["dynvox_seeds"]["agg"], r["methods"]["CoVeR"]
        per = r["dynvox_seeds"]["per_seed"]
        nets = ", ".join(f"{per[s]['net']:+d} ({per[s]['p']:.3f})" for s in sorted(per, key=int))
        pm = lambda f: f"{g[f][0]:.2f} ± {g[f][1]:.2f}"
        if ds == "scanqa":
            print(f"| {PCT[K]} ({K}) | {' / '.join(map(str, r['pub']))} | {c['em']:.2f} / {c['cider']:.2f} / {c['rouge']:.2f} | "
                  f"{pm('em')} | {pm('cider')} | {pm('rouge')} | {nets} |")
        else:
            print(f"| {PCT[K]} ({K}) | {r['pub'][0]} | {c['em']:.2f} | {pm('em')} | {nets} |")
