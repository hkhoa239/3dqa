"""
[Deep dive 2, part 1] Where does the SigLIP focus set (dynvox + focus, foc=0.25, fsrc=llava, ftxt=full) gain or lose
against the same method without it (dynvox), and against CoVeR? 3 seeds each, all 6 budgets. By question group
(results/deep_dive/pred.json), SQA3D egocentric wording, situation length, answer length, wording-only flips.
CPU only. -> results/deep_dive/focus_pred.json
"""
import json
import os
import re
import statistics as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
D = "results/emq/diem/"
FO = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4:foc=0.25:fsrc=llava:ftxt=full"
XD = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
COVER = {("scanqa", 787): "scanqa_787", ("scanqa", 1225): "scanqa_1225", ("scanqa", 2012): "scanqa_2012",
         ("sqa", 700): "ns_sqa_700", ("sqa", 1487): "ns_sqa_1487", ("sqa", 2274): "ns_sqa_2274"}
groups = json.load(open("results/deep_dive/pred.json"))
SQA = {str(x["question_id"]): x for x in json.load(open("data/SQA/SQA_test.json"))}
EGO = ("my left", "my right", "behind me", "in front of me", "my back", "facing", "o'clock", "left of me", "right of me")
NUM = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8",
       "nine": "9", "ten": "10"}


def load(name):
    rows = {}
    for line in open(D + name + ".jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(str(r["question_id"]), r)["res"].update(r["res"])
    return rows


def norm(s):
    w = [NUM.get(x, x) for x in re.findall(r"[a-z0-9']+", s.lower())]
    return {re.sub(r"(ular|s)$", "", x) if len(x) > 4 else x for x in w} - {"the", "a", "an", "is", "it", "to", "of", "me"}


out = {}
for (ds, K), cov in COVER.items():
    c, fo, x0, xs = load(cov), load(f"fo_{ds}_{K}"), load(f"xd_{ds}_{K}"), load(f"xd_seeds_{ds}_{K}")
    F = [(fo, f"{FO}{'' if s == 0 else f':seed={s}'}@{K}") for s in (0, 1, 2)]
    X = [(x0 if s == 0 else xs, f"{XD}{'' if s == 0 else f':seed={s}'}@{K}") for s in (0, 1, 2)]
    qs = [q for q in c if all(q in src and k in src[q]["res"] for src, k in F + X)]
    okc = [c[q]["res"][f"cover@{K}"]["ok"] for q in qs]
    okf = [[src[q]["res"][k]["ok"] for q in qs] for src, k in F]
    okx = [[src[q]["res"][k]["ok"] for q in qs] for src, k in X]
    af = [src[q]["res"][F[0][1]]["answer"] for q in qs for src in [F[0][0]]]
    ax = [X[0][0][q]["res"][X[0][1]]["answer"] for q in qs]
    pq = groups[f"{ds}@{K}"]["per_q"]
    cats = {}
    for i, q in enumerate(qs):
        g = pq.get(q, {}).get("g", "?")
        cats.setdefault(("group", g), []).append(i)
        if ds == "sqa":
            x = SQA[q]
            cats.setdefault(("ego", any(e in x["question"].lower() for e in EGO)), []).append(i)
            L = len((x.get("situation") or "").split())
            cats.setdefault(("situation words", "<=12" if L <= 12 else "13-20" if L <= 20 else ">20"), []).append(i)
    res = {"n": len(qs), "cats": {}}
    for key, idx in cats.items():
        n = len(idx)
        if n < 40:
            continue
        em = lambda oks: [100 * sum(o[i] for i in idx) / n for o in oks]
        net_fx = [sum(f[i] and not x[i] for i in idx) - sum(x[i] and not f[i] for i in idx) for f, x in zip(okf, okx)]
        res["cats"][f"{key[0]}={key[1]}"] = dict(n=n, cover=100 * sum(okc[i] for i in idx) / n,
                                                  dynvox=st.mean(em(okx)), focus=st.mean(em(okf)), net_focus_vs_dynvox=net_fx)
    # wording-only flips focus s0 vs dynvox s0
    wf = sum(1 for i in range(len(qs)) if okf[0][i] and not okx[0][i] and norm(af[i]) and norm(ax[i]) and (norm(af[i]) <= norm(ax[i]) or norm(ax[i]) <= norm(af[i])))
    wx = sum(1 for i in range(len(qs)) if okx[0][i] and not okf[0][i] and norm(af[i]) and norm(ax[i]) and (norm(af[i]) <= norm(ax[i]) or norm(ax[i]) <= norm(af[i])))
    nf = sum(1 for i in range(len(qs)) if okf[0][i] and not okx[0][i])
    nx = sum(1 for i in range(len(qs)) if okx[0][i] and not okf[0][i])
    res["s0_flips"] = dict(focus_only=nf, dynvox_only=nx, net=nf - nx, wording_focus=wf, wording_dynvox=wx,
                           net_excl_wording=(nf - wf) - (nx - wx), same_answer=100 * sum(a.lower() == b.lower() for a, b in zip(af, ax)) / len(qs))
    res["words"] = dict(focus=st.mean(len(a.split()) for a in af), dynvox=st.mean(len(a.split()) for a in ax),
                        cover=st.mean(len(c[q]["res"][f"cover@{K}"]["answer"].split()) for q in qs))
    res["sentence_style"] = {nm: 100 * st.mean(len(a.split()) >= 4 and (a.strip().endswith(".") or a.lower().startswith(("the ", "it ", "there ", "yes,", "no,"))) for a in A)
                             for nm, A in (("focus", af), ("dynvox", ax), ("cover", [c[q]["res"][f"cover@{K}"]["answer"] for q in qs]))}
    out[f"{ds}@{K}"] = res
json.dump(out, open("results/deep_dive/focus_pred.json", "w"), indent=1)
for k, r in out.items():
    print(f"\n## {k} (n={r['n']}): words focus/dynvox/CoVeR {r['words']['focus']:.2f}/{r['words']['dynvox']:.2f}/{r['words']['cover']:.2f}; "
          f"sentence-style {r['sentence_style']['focus']:.1f}/{r['sentence_style']['dynvox']:.1f}/{r['sentence_style']['cover']:.1f}%; "
          f"s0 flips focus-only {r['s0_flips']['focus_only']} dynvox-only {r['s0_flips']['dynvox_only']} net {r['s0_flips']['net']:+d} "
          f"excl. wording {r['s0_flips']['net_excl_wording']:+d}; same answer {r['s0_flips']['same_answer']:.0f}%")
    print("| category | n | CoVeR | dynvox | focus | net focus vs dynvox per seed |\n|---|---|---|---|---|---|")
    for cat, e in sorted(r["cats"].items(), key=lambda kv: (kv[0].split("=")[0], -kv[1]["n"])):
        cons = " *" if len({(v > 0) - (v < 0) for v in e["net_focus_vs_dynvox"]}) == 1 and any(e["net_focus_vs_dynvox"]) else ""
        print(f"| {cat} | {e['n']} | {e['cover']:.1f} | {e['dynvox']:.1f} | {e['focus']:.1f} | {e['net_focus_vs_dynvox']}{cons} |")
