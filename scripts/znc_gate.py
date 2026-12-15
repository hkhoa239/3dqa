"""ZnC dev gate (pre-declared in scripts/eval_znc.py): stop if znc is significantly worse than cut16 (McNemar p < 0.05)
on either dev set, or its chatty rate is more than 1 point higher. -> results/znc/dev_gate.json; exit 0 = pass."""
import json, math, sys
def mc(b, c):
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)
out, ok = {}, True
for ds, K in (("sqa", 350), ("scanqa", 394)):
    R = [json.loads(l) for l in open(f"results/znc/dev_{ds}.jsonl")]
    z = [r["res"][f"znc@{K}"] for r in R]; c = [r["res"][f"cut16@{K}"] for r in R]
    b = sum(x["ok"] and not y["ok"] for x, y in zip(z, c)); cc = sum(y["ok"] and not x["ok"] for x, y in zip(z, c))
    n = len(R)
    d = dict(n=n, em_znc=100 * sum(x["ok"] for x in z) / n, em_cut16=100 * sum(y["ok"] for y in c) / n, net=b - cc, p=mc(b, cc),
             chatty_znc=100 * sum(x["chatty"] for x in z) / n, chatty_cut16=100 * sum(y["chatty"] for y in c) / n,
             kept_from_zoom_mean=sum(x["kept_from_zoom"] for x in z) / n, macs_ratio_max=max(x["macs_ratio"] for x in z))
    d["fail"] = (d["net"] < 0 and d["p"] < 0.05) or d["chatty_znc"] > d["chatty_cut16"] + 1
    ok &= not d["fail"]
    out[ds] = d
out["passed"] = ok
json.dump(out, open("results/znc/dev_gate.json", "w"), indent=1)
print(json.dumps(out, indent=1))
sys.exit(0 if ok else 1)
