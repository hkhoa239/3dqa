"""
[DIEM] Final report for the sync-free (rv=ns) runs: accuracy at the target budgets (ScanQA 9/14/23%, SQA3D 8/17/26%),
three seeds for DIEM / DIEM-Q, each paired by question id with CoVeR (deterministic); published CoVeR Table 2 values;
and the no-reuse timing benchmark. Writes results/diem_final.json and prints markdown tables.
"""
import json
import math
import os
import statistics as stt
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

D = "results/emq/diem/"
RN = "wem:pool=full:fill=1:rel=none:diem=128:rv=ns"
QN = "wem:pool=full:fill=1:rel=l0:diem=128:rv=ns"
PUB = {("scanqa", 787): (27.1, 81.4, 41.5), ("scanqa", 1225): (27.9, 82.4, 42.2), ("scanqa", 2012): (28.5, 85.5, 43.2),
       ("sqa", 700): (48.6,), ("sqa", 1487): (51.2,), ("sqa", 2274): (51.7,)}
PCT = {787: "9%", 1225: "14%", 2012: "23%", 700: "8%", 1487: "17%", 2274: "26%"}
# where CoVeR lives for each run (deterministic, reused), and the seed-0 / seeds-1,2 files of our methods
COVER = {("scanqa", 787): "scanqa_787", ("scanqa", 1225): "scanqa_1225", ("scanqa", 2012): "scanqa_2012",
         ("sqa", 700): "ns_sqa_700", ("sqa", 1487): "ns_sqa_1487", ("sqa", 2274): "ns_sqa_2274"}


def load(name):
    rows = {}
    for line in open(D + name + ".jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(r["question_id"], r)["res"].update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def metrics(ds, rows, qs, key):
    ok = [rows[q]["res"][key]["ok"] for q in qs]
    em = 100 * sum(ok) / len(qs)
    if ds == "sqa":
        return em, None, None, ok
    cands = [rows[q]["res"][key]["answer"] for q in qs]
    refs = [rows[q]["gts"] for q in qs]
    return em, 100 * cider_d(cands, refs), 100 * rouge_l(cands, refs), ok


out = {"accuracy": {}, "timing": {}}
for (ds, K), cov in COVER.items():
    rows = load(cov)
    ours = load(f"ns_{'scanqa' if ds == 'scanqa' else 'sqa'}_{K}")
    seeds = load(f"ns_seeds_{'scanqa' if ds == 'scanqa' else 'sqa'}_{K}")
    for q, r in ours.items():
        rows[q]["res"].update(r["res"])
    for q, r in seeds.items():
        rows[q]["res"].update(r["res"])
    keys = {"CoVeR": f"cover@{K}"}
    for s in (0, 1, 2):
        suf = "" if s == 0 else f":seed={s}"
        keys[f"DIEM s{s}"] = f"{RN}{suf}@{K}"
        keys[f"DIEM-Q s{s}"] = f"{QN}{suf}@{K}"
    qs = [q for q, r in rows.items() if all(k in r["res"] for k in keys.values())]
    res = {"n": len(qs), "pub": PUB[(ds, K)], "methods": {}}
    base = None
    for name, key in keys.items():
        em, ci, ro, ok = metrics(ds, rows, qs, key)
        d = {"em": em, "cider": ci, "rouge": ro}
        if name == "CoVeR":
            base = ok
        else:
            b = sum(1 for x, y in zip(ok, base) if x and not y)
            c = sum(1 for x, y in zip(ok, base) if y and not x)
            d.update(net=b - c, p=mc(b, c))
        sel = [rows[q]["res"][key]["t_sel"] for q in qs]
        d["t_sel_ms"] = stt.mean(sel)
        res["methods"][name] = d
    for m in ("DIEM", "DIEM-Q"):
        for f in ("em", "cider", "rouge", "net"):
            v = [res["methods"][f"{m} s{s}"][f] for s in (0, 1, 2)]
            if v[0] is None:
                continue
            res.setdefault("agg", {}).setdefault(m, {})[f] = (stt.mean(v), stt.pstdev(v), min(v), max(v))
        res["agg"][m]["sig_seeds"] = sum(1 for s in (0, 1, 2) if res["methods"][f"{m} s{s}"]["p"] < 0.05
                                         and res["methods"][f"{m} s{s}"]["net"] > 0)
    out["accuracy"][f"{ds}@{K}"] = res

for ds in ("sqa", "scanqa"):
    p = f"results/timing/bench_diem_{ds}_summary.json"
    if os.path.exists(p):
        out["timing"][ds] = json.load(open(p))
json.dump(out, open("results/diem_final.json", "w"), indent=1)

# ---------------------------------------------------------------- tables
print("## Accuracy (mean ± std over seeds 0,1,2; net vs CoVeR per seed)\n")
for ds in ("scanqa", "sqa"):
    print(f"### {ds}\n")
    if ds == "scanqa":
        print("| Budget | CoVeR (ours) EM/CIDEr/ROUGE | CoVeR published | DIEM-Q EM | DIEM-Q CIDEr | DIEM-Q ROUGE | DIEM-Q net per seed (p) | DIEM EM | DIEM net per seed |")
        print("|---|---|---|---|---|---|---|---|---|")
    else:
        print("| Budget | CoVeR (ours) EM | CoVeR published | DIEM-Q EM | DIEM-Q net per seed (p) | DIEM EM | DIEM net per seed (p) |")
        print("|---|---|---|---|---|---|---|")
    for key, r in out["accuracy"].items():
        if not key.startswith(ds + "@"):
            continue
        K = int(key.split("@")[1])
        c = r["methods"]["CoVeR"]
        aq, ad = r["agg"]["DIEM-Q"], r["agg"]["DIEM"]
        nq = ", ".join(f"{r['methods'][f'DIEM-Q s{s}']['net']:+d} ({r['methods'][f'DIEM-Q s{s}']['p']:.3f})" for s in (0, 1, 2))
        nd = ", ".join(f"{r['methods'][f'DIEM s{s}']['net']:+d} ({r['methods'][f'DIEM s{s}']['p']:.3f})" for s in (0, 1, 2))
        f = lambda t: f"{t[0]:.2f} ± {t[1]:.2f}"
        if ds == "scanqa":
            print(f"| {PCT[K]} ({K}) | {c['em']:.2f} / {c['cider']:.2f} / {c['rouge']:.2f} | {' / '.join(map(str, r['pub']))} | "
                  f"{f(aq['em'])} | {f(aq['cider'])} | {f(aq['rouge'])} | {nq} | {f(ad['em'])} | {nd} |")
        else:
            print(f"| {PCT[K]} ({K}) | {c['em']:.2f} | {r['pub'][0]} | {f(aq['em'])} | {nq} | {f(ad['em'])} | {nd} |")
    print()
print("## Timing (no reuse; median ms)\n")
for ds, t in out["timing"].items():
    print(f"### {ds}: {t['n_questions']} questions, {t['n_scenes']} scenes; common: vision median "
          f"{t['common']['vision_ms']['median']:.0f} ms, disk {t['common']['disk_ms']['median']:.0f} ms\n")
    print("| Budget | CoVeR released sel | CoVeR-nosync sel | DIEM sel | DIEM-Q sel | CoVeR released total | CoVeR-nosync total | DIEM total | DIEM-Q total |")
    print("|---|---|---|---|---|---|---|---|---|")
    for K in t["budgets"]:
        g = lambda m, f: t["methods"][f"{m}@{K}"][f]["median"]
        print(f"| {K} | {g('CoVeR','select_ms'):.1f} | {g('CoVeR-nosync','select_ms'):.1f} | {g('DIEM','select_ms'):.1f} | "
              f"{g('DIEM-Q','select_ms'):.1f} | {g('CoVeR','vision_select_generate_ms'):.0f} | "
              f"{g('CoVeR-nosync','vision_select_generate_ms'):.0f} | {g('DIEM','vision_select_generate_ms'):.0f} | "
              f"{g('DIEM-Q','vision_select_generate_ms'):.0f} |")
    print()
