"""
[EMQ] paired report for emq_lab.py outputs.

  python scripts/emq_report.py results/emq/s1_k1225_scanqa.jsonl [--ref cover@1225] [--ext name=path ...]

For every variant: EM@1, CIDEr (CIDEr-D, coco-caption formulation), ROUGE-L,
wins / losses against the reference variant on the same questions, exact
two-sided McNemar p, and mean selector / probe / generate times.
--ext adds an external run in the official eval jsonl format (matched by
question_id), e.g. --ext p5s=results/content/p5s_full_1225.jsonl
"""
import argparse
import json
import math
import re
from collections import defaultdict


# ----------------------------------------------------------------------------
# text metrics (pure python re-implementations of coco-caption CIDEr-D and ROUGE-L)
# ----------------------------------------------------------------------------
_PUNCT = re.compile(r"[^\w\s]")


def tok(s):
    return _PUNCT.sub(" ", s.lower()).split()


def _ngrams(words, n):
    c = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            c[tuple(words[i:i + k])] += 1
    return c


def cider_d(cands, refs, n=4, sigma=6.0):
    """cands: list[str]; refs: list[list[str]]. Returns corpus CIDEr-D (x1, coco scale is x10 inside)."""
    crefs = [[_ngrams(tok(r), n) for r in rs] for rs in refs]
    ctest = [_ngrams(tok(c), n) for c in cands]
    df = defaultdict(float)
    for rs in crefs:
        for ng in set(g for r in rs for g in r):
            df[ng] += 1
    log_ref_len = math.log(float(len(crefs)))

    def vec(cnts):
        v = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for ng, tf in cnts.items():
            k = len(ng) - 1
            d = math.log(max(1.0, df[ng]))
            v[k][ng] = float(tf) * (log_ref_len - d)
            norm[k] += v[k][ng] ** 2
            if k == 1:
                length += tf
        return v, [math.sqrt(x) for x in norm], length

    def sim(vh, vr, nh, nr, lh, lr):
        delta = float(lh - lr)
        val = [0.0] * n
        for k in range(n):
            for ng, c in vh[k].items():
                val[k] += min(vh[k][ng], vr[k][ng]) * vr[k][ng]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= (nh[k] * nr[k])
            val[k] *= math.e ** (-(delta ** 2) / (2 * sigma ** 2))
        return val

    scores = []
    for t, rs in zip(ctest, crefs):
        vh, nh, lh = vec(t)
        sc = [0.0] * n
        for r in rs:
            vr, nr, lr = vec(r)
            s = sim(vh, vr, nh, nr, lh, lr)
            sc = [a + b for a, b in zip(sc, s)]
        val = sum(sc) / n / max(len(rs), 1) * 10.0
        scores.append(val)
    return sum(scores) / max(len(scores), 1)


def _lcs(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0] * (len(b) + 1)
        for j, y in enumerate(b):
            cur[j + 1] = prev[j] + 1 if x == y else max(prev[j + 1], cur[j])
        prev = cur
    return prev[-1]


def rouge_l(cands, refs, beta=1.2):
    out = []
    for c, rs in zip(cands, refs):
        ct = tok(c)
        precs, recs = [], []
        for r in rs:
            rt = tok(r)
            l = _lcs(ct, rt)
            precs.append(l / max(len(ct), 1))
            recs.append(l / max(len(rt), 1))
        p, r = max(precs), max(recs)
        out.append(((1 + beta ** 2) * p * r) / (r + beta ** 2 * p) if p > 0 and r > 0 else 0.0)
    return sum(out) / max(len(out), 1)


# ----------------------------------------------------------------------------
def mcnemar(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load_lab(path):
    rows = [json.loads(l) for l in open(path)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--ext", action="append", default=[])
    ap.add_argument("--no_text", action="store_true")
    ap.add_argument("--keys", default=None, help="regex: report only variant@budget keys that match (e.g. 'wem.*@437$')")
    a = ap.parse_args()
    rows = []
    for p in a.paths:
        rows += load_lab(p)
    # de-duplicate by question id (last wins), keep only questions present in every file's variants
    by_q = {}
    for r in rows:
        if r["question_id"] in by_q:
            by_q[r["question_id"]]["res"].update(r["res"])
        else:
            by_q[r["question_id"]] = r
    rows = list(by_q.values())
    keys = sorted({k for r in rows for k in r["res"]}, key=lambda k: (int(k.split("@")[1]), k))
    if a.keys:
        keys = [k for k in keys if re.search(a.keys, k)]
    for spec in a.ext:
        name, path = spec.split("=", 1)
        ext = {}
        for l in open(path):
            j = json.loads(l)
            if not j.get("_summary"):
                ext[j["question_id"]] = j["answer"]
        for r in rows:
            if r["question_id"] in ext:
                gts = r["gts"]
                ans = ext[r["question_id"]]
                r["res"][name] = {"answer": ans, "ok": any(ans.lower() == g.lower() for g in gts)}
        keys.append(name)
    rows = [r for r in rows if all(k in r["res"] for k in keys)]
    n = len(rows)
    print(f"{n} questions, {len(set(r['scene_id'] for r in rows))} scenes")
    ref = a.ref or next((k for k in keys if k.startswith("cover@")), keys[0])
    hdr = f"{'variant':34s} {'EM':>7s} {'CIDEr':>7s} {'ROUGE':>7s} {'win':>5s} {'loss':>5s} {'net':>5s} {'p':>7s} {'kept':>6s} {'sel':>6s} {'probe':>6s} {'gen':>6s}"
    print(f"reference: {ref}")
    print(hdr)
    for k in keys:
        ok = [r["res"][k]["ok"] for r in rows]
        base = [r["res"][ref]["ok"] for r in rows]
        w = sum(1 for x, y in zip(ok, base) if x and not y)
        l = sum(1 for x, y in zip(ok, base) if y and not x)
        if a.no_text:
            cid = rl = float("nan")
        else:
            cands = [r["res"][k]["answer"] for r in rows]
            refs = [r["gts"] for r in rows]
            cid = cider_d(cands, refs) * 100
            rl = rouge_l(cands, refs) * 100
        def avg(f):
            v = [r["res"][k].get(f) for r in rows[1:] if r["res"][k].get(f) is not None]
            return sum(v) / len(v) if v else float("nan")
        print(f"{k:34s} {100*sum(ok)/n:7.2f} {cid:7.2f} {rl:7.2f} {w:5d} {l:5d} {w-l:+5d} {mcnemar(w,l):7.3f} "
              f"{avg('kept'):6.0f} {avg('t_sel'):6.1f} {avg('t_probe'):6.1f} {avg('t_gen'):6.0f}")


if __name__ == "__main__":
    main()
