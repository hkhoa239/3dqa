"""
Pre-declared rule for the focus-set fixes on the SQA3D *validation* split (logs/run_sqaval2.sh):
  score(config) = mean over 8% (700) and 17% (1487) of EM(config) - EM(no focus), seed 0;
  choose the config with the highest score; adopt it only if score >= 0, otherwise the single method uses no focus;
  ties -> smaller beta, then no dedup.
Also reports the current main config (full text, beta 0.25, no dedup; 17% only, from logs/run_sqaval.sh), net vs no focus
(McNemar p), mean answer words and sentence-style answer rate. -> results/sqaval2_decision.json
"""
import json
import math
import statistics as st

B = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
C15, C25 = B + ":foc=0.15:fsrc=llava:ftxt=content", B + ":foc=0.25:fsrc=llava:ftxt=content"
CFG = {"no focus": B, "content, 0.15": C15, "content, 0.25": C25, "content, 0.15, dedup": C15 + ":fdd=0.1",
       "content, 0.25, dedup": C25 + ":fdd=0.1"}
ORDER = {"no focus": 0, "content, 0.15": 1, "content, 0.15, dedup": 2, "content, 0.25": 3, "content, 0.25, dedup": 4}
FILES = ["sqaval_A_1487", "sqaval_B_1487", "sqaval2_A_700", "sqaval2_B_700", "sqaval2_B_1487"]
rows = {}
for f in FILES:
    for line in open(f"results/emq/diem/{f}.jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(r["question_id"], r)["res"].update(r["res"])


def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def chatty(a):
    return len(a.split()) >= 4 and (a.strip().endswith(".") or a.lower().startswith(("the ", "it ", "there ", "yes,", "no,", "based")))


tab = {}
for K in (700, 1487):
    keys = {k: f"{v}@{K}" for k, v in CFG.items()}
    qs = [q for q, r in rows.items() if all(k in r["res"] for k in keys.values())]
    base = [rows[q]["res"][keys["no focus"]]["ok"] for q in qs]
    for name, key in keys.items():
        ok = [rows[q]["res"][key]["ok"] for q in qs]
        ans = [rows[q]["res"][key]["answer"] for q in qs]
        b = sum(x and not y for x, y in zip(ok, base))
        c = sum(y and not x for x, y in zip(ok, base))
        tab.setdefault(name, {})[K] = dict(n=len(qs), em=100 * sum(ok) / len(qs), d_em=100 * (sum(ok) - sum(base)) / len(qs),
                                            net=b - c, p=mc(b, c), words=st.mean(len(a.split()) for a in ans),
                                            chatty=100 * st.mean(chatty(a) for a in ans))
    if K == 1487:   # the current main config, for reference
        key = B + ":foc=0.25:fsrc=llava:ftxt=full@1487"
        qs2 = [q for q in qs if key in rows[q]["res"]]
        ok = [rows[q]["res"][key]["ok"] for q in qs2]
        tab.setdefault("full, 0.25 (current main)", {})[K] = dict(n=len(qs2), em=100 * sum(ok) / len(qs2),
                                                                  d_em=100 * (sum(ok) - sum(rows[q]["res"][keys["no focus"]]["ok"] for q in qs2)) / len(qs2))
score = {k: st.mean(tab[k][K]["d_em"] for K in (700, 1487)) for k in CFG}
best = max(score, key=lambda k: (round(score[k], 6), -ORDER[k]))
choice = best if (best != "no focus" and score[best] >= 0) else "no focus"
json.dump(dict(table=tab, score=score, best=best, choice=choice, variant=CFG[choice]), open("results/sqaval2_decision.json", "w"), indent=1)
print("SQA3D val, seed 0\n")
print("| config | 8% EM (Δ, net, p) | 17% EM (Δ, net, p) | score | words 8%/17% | chatty % 8%/17% |\n|---|---|---|---|---|---|")
for k in sorted(CFG, key=lambda k: -score[k]):
    a, b = tab[k][700], tab[k][1487]
    print(f"| {k} | {a['em']:.2f} ({a['d_em']:+.2f}, {a['net']:+d}, {a['p']:.2f}) | {b['em']:.2f} ({b['d_em']:+.2f}, {b['net']:+d}, {b['p']:.2f}) | "
          f"{score[k]:+.2f} | {a['words']:.2f}/{b['words']:.2f} | {a['chatty']:.1f}/{b['chatty']:.1f} |")
c = tab["full, 0.25 (current main)"][1487]
print(f"| full, 0.25 (current main; 17% only) | – | {c['em']:.2f} ({c['d_em']:+.2f}) | – | – | – |")
print("\nBEST:", best, f"(score {score[best]:+.2f}) -> CHOICE:", choice)
