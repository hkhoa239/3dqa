"""
Apply the pre-declared SQA3D focus-set selection rule on the *validation* split (logs/run_sqaval.sh):
highest val EM at 17% (1487 tokens), seed 0, among beta=0 (no focus), {question, content} x {0.10, 0.25} and
full/0.25 (sanity reference); ties -> smaller beta; if no focus config beats beta=0, SQA3D uses no focus set.
Also: net vs beta=0 per config (McNemar p), mean answer words. -> results/sqaval_decision.json
"""
import json
import math
import statistics as st

B = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
CFG = {"beta=0 (no focus)": B, "question, 0.10": B + ":foc=0.1:fsrc=llava:ftxt=question",
       "question, 0.25": B + ":foc=0.25:fsrc=llava:ftxt=question", "content, 0.10": B + ":foc=0.1:fsrc=llava:ftxt=content",
       "content, 0.25": B + ":foc=0.25:fsrc=llava:ftxt=content", "full, 0.25 (current)": B + ":foc=0.25:fsrc=llava:ftxt=full"}
BETA = {k: (0.0 if k.startswith("beta=0") else float(k.split(",")[1].split()[0])) for k in CFG}
rows = {}
for f in ("A", "B"):
    for line in open(f"results/emq/diem/sqaval_{f}_1487.jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(r["question_id"], r)["res"].update(r["res"])
qs = [q for q, r in rows.items() if all(f"{v}@1487" in r["res"] for v in CFG.values())]
ok = {k: [rows[q]["res"][f"{v}@1487"]["ok"] for q in qs] for k, v in CFG.items()}
words = {k: st.mean(len(rows[q]["res"][f"{v}@1487"]["answer"].split()) for q in qs) for k, v in CFG.items()}


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


tab = {}
for k in CFG:
    b = sum(x and not y for x, y in zip(ok[k], ok["beta=0 (no focus)"]))
    c = sum(y and not x for x, y in zip(ok[k], ok["beta=0 (no focus)"]))
    tab[k] = dict(em=100 * sum(ok[k]) / len(qs), net_vs_beta0=b - c, p=mc(b, c), words=words[k], beta=BETA[k])
cands = [k for k in CFG if k != "full, 0.25 (current)"]
best = max(cands, key=lambda k: (round(tab[k]["em"], 6), -tab[k]["beta"]))
choice = best if (best == "beta=0 (no focus)" or tab[best]["em"] > tab["beta=0 (no focus)"]["em"]) else "beta=0 (no focus)"
json.dump(dict(n=len(qs), table=tab, choice=choice, variant=CFG[choice]), open("results/sqaval_decision.json", "w"), indent=1)
print(f"SQA3D val, 17%, seed 0, n={len(qs)}\n")
print("| config | EM | net vs beta=0 (p) | answer words |\n|---|---|---|---|")
for k, e in sorted(tab.items(), key=lambda kv: -kv[1]["em"]):
    print(f"| {k} | {e['em']:.2f} | {e['net_vs_beta0']:+d} ({e['p']:.3f}) | {e['words']:.2f} |")
print("\nCHOICE:", choice, "->", CFG[choice])
