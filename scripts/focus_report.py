"""
[FOCUS] Report for DIEM-exact + dynamic voxel + SigLIP focus set (foc=0.25, fsrc=llava, ftxt=full), seeds 0/1/2,
vs the same method without the focus set (3 seeds) and CoVeR (published Table 2; our deterministic run, paired by
question id). Per budget: mean ± std of EM / CIDEr / ROUGE-L, net vs CoVeR per seed (McNemar p), net excluding
wording-only flips (seed 0), and per-question-group EM differences (3-seed means; groups from
results/deep_dive/pred.json). Only complete runs are reported. -> results/focus_report.json
"""
import json
import math
import os
import re
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
from emq_report import cider_d, rouge_l  # noqa: E402

D = "results/emq/diem/"
FO = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:foc=0.25:fsrc=llava:ftxt=full"
XD = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
PUB = {("scanqa", 787): (27.1, 81.4, 41.5), ("scanqa", 1225): (27.9, 82.4, 42.2), ("scanqa", 2012): (28.5, 85.5, 43.2),
       ("sqa", 700): (48.6,), ("sqa", 1487): (51.2,), ("sqa", 2274): (51.7,)}
PCT = {787: "9%", 1225: "14%", 2012: "23%", 700: "8%", 1487: "17%", 2274: "26%"}
COVER = {("scanqa", 787): "scanqa_787", ("scanqa", 1225): "scanqa_1225", ("scanqa", 2012): "scanqa_2012",
         ("sqa", 700): "ns_sqa_700", ("sqa", 1487): "ns_sqa_1487", ("sqa", 2274): "ns_sqa_2274"}
groups = json.load(open("results/deep_dive/pred.json"))
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
       "eight": "8", "nine": "9", "ten": "10"}
STOP = {"the", "a", "an", "is", "it", "to", "of", "me", "closer", "are", "there"}


def load(name):
    rows = {}
    if not os.path.exists(D + name + ".jsonl"):
        return rows
    for line in open(D + name + ".jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(str(r["question_id"]), r)["res"].update(r["res"])
    return rows


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def norm(s):
    w = [NUM.get(x, x) for x in re.findall(r"[a-z0-9']+", s.lower())]
    w = [re.sub(r"(ular|s)$", "", x) if len(x) > 4 else x for x in w]
    return [x for x in w if x not in STOP]


def wording_only(a, b):
    A, B = set(norm(a)), set(norm(b))
    return bool(A and B) and (A <= B or B <= A)


out = {}
for (ds, K), cov in COVER.items():
    rows = load(cov)
    fo = load(f"fo_{ds}_{K}")
    if len(fo) < 0.99 * len(rows):
        continue
    xd0, xds = load(f"xd_{ds}_{K}"), load(f"xd_seeds_{ds}_{K}")
    keys = {"CoVeR": (rows, f"cover@{K}")}
    for s in (0, 1, 2):
        suf = "" if s == 0 else f":seed={s}"
        keys[f"focus s{s}"] = (fo, f"{FO}{suf}@{K}")
        keys[f"dynvox s{s}"] = (xd0 if s == 0 else xds, f"{XD}{suf}@{K}")
    qs = [q for q in rows if all(q in src and k in src[q]["res"] for src, k in keys.values())]
    n = len(qs)
    ok = {m: [src[q]["res"][k]["ok"] for q in qs] for m, (src, k) in keys.items()}
    ans = {m: [src[q]["res"][k]["answer"] for q in qs] for m, (src, k) in keys.items()}
    res = {"n": n, "pub": PUB[(ds, K)], "methods": {}}
    for m in keys:
        d = {"em": 100 * sum(ok[m]) / n, "words": st.mean(len(a.split()) for a in ans[m])}
        if ds == "scanqa":
            refs = [rows[q]["gts"] for q in qs]
            d.update(cider=100 * cider_d(ans[m], refs), rouge=100 * rouge_l(ans[m], refs))
        if m != "CoVeR":
            b = sum(x and not y for x, y in zip(ok[m], ok["CoVeR"]))
            c = sum(y and not x for x, y in zip(ok[m], ok["CoVeR"]))
            d.update(net=b - c, p=mc(b, c))
        if m == "focus s0":
            wb = sum(1 for i in range(n) if ok[m][i] and not ok["CoVeR"][i] and wording_only(ans[m][i], ans["CoVeR"][i]))
            wl = sum(1 for i in range(n) if ok["CoVeR"][i] and not ok[m][i] and wording_only(ans[m][i], ans["CoVeR"][i]))
            d["net_excl_wording"] = d["net"] - (wb - wl)
        if m.startswith("focus"):
            t = [src[q]["res"][k].get("t_focus") for q in qs for src, k in [keys[m]] if src[q]["res"][k].get("t_focus") is not None]
            d["t_focus_ms_median"] = sorted(t)[len(t) // 2] if t else None
        res["methods"][m] = d
    for fam in ("focus", "dynvox"):
        ms = [f"{fam} s{s}" for s in (0, 1, 2)]
        res[fam] = {f: (st.mean(res["methods"][m][f] for m in ms), st.pstdev([res["methods"][m][f] for m in ms]))
                    for f in ("em", "cider", "rouge", "words") if f in res["methods"][ms[0]]}
        res[fam]["nets"] = [res["methods"][m]["net"] for m in ms]
        res[fam]["ps"] = [res["methods"][m]["p"] for m in ms]
    # per-group EM difference focus - dynvox (3-seed means) and focus - CoVeR
    pq = groups[f"{ds}@{K}"]["per_q"]
    gm = {}
    for i, q in enumerate(qs):
        g = pq.get(q, pq.get(str(q), {})).get("g", "?")
        gm.setdefault(g, []).append(i)
    res["groups"] = {}
    for g, idx in sorted(gm.items(), key=lambda kv: -len(kv[1])):
        f_ = st.mean(100 * sum(ok[f"focus s{s}"][i] for i in idx) / len(idx) for s in (0, 1, 2))
        d_ = st.mean(100 * sum(ok[f"dynvox s{s}"][i] for i in idx) / len(idx) for s in (0, 1, 2))
        c_ = 100 * sum(ok["CoVeR"][i] for i in idx) / len(idx)
        res["groups"][g] = dict(n=len(idx), cover=c_, dynvox=d_, focus=f_)
    out[f"{ds}@{K}"] = res
json.dump(out, open("results/focus_report.json", "w"), indent=1)

pm = lambda t: f"{t[0]:.2f}±{t[1]:.2f}"
for ds in ("scanqa", "sqa"):
    ks = [k for k in out if k.startswith(ds + "@")]
    if not ks:
        continue
    print(f"\n### {ds}: 3 seeds (mean ± std); net vs our CoVeR per seed (McNemar p)\n")
    if ds == "scanqa":
        print("| Budget | CoVeR published | CoVeR (ours) | dynvox (no focus) | **dynvox + focus** | focus nets (p) | focus s0 net excl. wording |\n|---|---|---|---|---|---|---|")
    else:
        print("| Budget | CoVeR published | CoVeR (ours) | dynvox (no focus) | **dynvox + focus** | focus nets (p) | focus s0 net excl. wording |\n|---|---|---|---|---|---|---|")
    for k in ks:
        r = out[k]
        K = int(k.split("@")[1])
        c = r["methods"]["CoVeR"]
        nets = ", ".join(f"{n_:+d} ({p_:.3f})" for n_, p_ in zip(r["focus"]["nets"], r["focus"]["ps"]))
        if ds == "scanqa":
            print(f"| {PCT[K]} | {' / '.join(map(str, r['pub']))} | {c['em']:.2f} / {c['cider']:.2f} / {c['rouge']:.2f} | "
                  f"{pm(r['dynvox']['em'])} / {pm(r['dynvox']['cider'])} / {pm(r['dynvox']['rouge'])} | "
                  f"{pm(r['focus']['em'])} / {pm(r['focus']['cider'])} / {pm(r['focus']['rouge'])} | {nets} | "
                  f"{r['methods']['focus s0']['net_excl_wording']:+d} |")
        else:
            print(f"| {PCT[K]} | {r['pub'][0]} | {c['em']:.2f} | {pm(r['dynvox']['em'])} | {pm(r['focus']['em'])} | {nets} | "
                  f"{r['methods']['focus s0']['net_excl_wording']:+d} |")
    for k in ks:
        r = out[k]
        print(f"\n{k} groups (EM: CoVeR / dynvox / focus, 3-seed means): " + "; ".join(
            f"{g} (n={e['n']}): {e['cover']:.1f} / {e['dynvox']:.1f} / {e['focus']:.1f}" for g, e in r["groups"].items() if e["n"] >= 50))
        print(f"   answer words: CoVeR {r['methods']['CoVeR']['words']:.2f}, dynvox {r['dynvox']['words'][0]:.2f}, focus {r['focus']['words'][0]:.2f}; "
              f"t_focus median {r['methods']['focus s0']['t_focus_ms_median']} ms")
