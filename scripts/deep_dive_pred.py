"""
[Deep dive, part 1: predictions] Where do DIEM-exact + dynamic voxel (3 seeds) and DIEM r128 (3 seeds) win or lose
against CoVeR, by question group, answer type and scene; how stable are the differences across seeds; where does
the CIDEr gap come from (exact per-question decomposition with the corpus document frequencies); how complementary
are the methods. CPU only (reads the accuracy-run jsonl files). -> results/deep_dive/pred.json, printed tables.
"""
import json
import math
import os
import re
import statistics as st
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
os.chdir(ROOT)
sys.path.insert(0, HERE)
from emq_report import _ngrams, tok, rouge_l  # noqa: E402

D = "results/emq/diem/"
XD = "wem:pool=full:fill=1:rel=none:diem=1024:rv=ns:avox=0.4"
RN = "wem:pool=full:fill=1:rel=none:diem=128:rv=ns"
BUD = {"scanqa": (787, 1225, 2012), "sqa": (700, 1487, 2274)}
PCT = {787: "9%", 1225: "14%", 2012: "23%", 700: "8%", 1487: "17%", 2274: "26%"}
COVER = {("scanqa", 787): "scanqa_787", ("scanqa", 1225): "scanqa_1225", ("scanqa", 2012): "scanqa_2012",
         ("sqa", 700): "ns_sqa_700", ("sqa", 1487): "ns_sqa_1487", ("sqa", 2274): "ns_sqa_2274"}
os.makedirs("results/deep_dive", exist_ok=True)


def load(name):
    rows = {}
    if not os.path.exists(D + name + ".jsonl"):
        return rows
    for line in open(D + name + ".jsonl"):
        r = json.loads(line)
        if not r.get("_summary"):
            rows.setdefault(r["question_id"], r)["res"].update(r["res"])
    return rows


def cider_per_sample(cands, refs, n=4, sigma=6.0):
    """emq_report.cider_d, returning the per-question scores (their mean is the corpus CIDEr-D)"""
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
            for ng in vh[k]:
                val[k] += min(vh[k][ng], vr[k][ng]) * vr[k][ng]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= (nh[k] * nr[k])
            val[k] *= math.e ** (-(delta ** 2) / (2 * sigma ** 2))
        return val

    out = []
    for t, rs in zip(ctest, crefs):
        vh, nh, lh = vec(t)
        sc = [0.0] * n
        for r in rs:
            vr, nr, lr = vec(r)
            sc = [a + b for a, b in zip(sc, sim(vh, vr, nh, nr, lh, lr))]
        out.append(sum(sc) / n / max(len(rs), 1) * 10.0)
    return out


REL = (" on ", " next to ", " beside ", " under ", " above ", " behind ", " in front of ", " near ", " between ",
       " below ", " across ", " left of ", " right of ", " top of ")
COLORS = set("white black brown gray grey blue red green yellow orange purple pink beige tan silver gold wooden wood "
             "dark light".split())


def qtype_scanqa(q):
    s = " " + q.lower().strip().rstrip("?") + " "
    w = s.split()
    if w[0] == "what":
        if "color" in s or "colour" in s:
            return "what color"
        if any(p in s for p in REL):
            return "what (spatial relation)"
        if " shape" in s or " type" in s or " kind" in s or " made of" in s or " material" in s:
            return "what (shape/type/material)"
        return "what (other)"
    if w[0] == "where":
        return "where"
    if w[0] == "how" and len(w) > 1 and w[1] == "many":
        return "how many"
    if w[0] == "how":
        return "how (other)"
    if w[0] in ("which",):
        return "which"
    if w[0] in ("is", "are", "does", "do", "can"):
        return "yes/no"
    return "other"


EGO = ("my left", "my right", "behind me", "in front of me", "my back", "i am facing", "facing", "my 12", "my 3",
       "my 6", "my 9", "o'clock", "left of me", "right of me", "i'm facing")


def qtype_sqa(x):
    q = x["question"].lower().strip()
    w = re.findall(r"[a-z']+", q)
    first = w[0] if w else ""
    if first == "how" and len(w) > 1 and w[1] == "many":
        t = "how many"
    elif first in ("what", "which", "where", "how", "can"):
        t = first
    elif first in ("is", "are", "does", "do", "am", "will", "would", "could", "should", "if"):
        t = "yes/no"
    else:
        t = "other"
    return t


def ego(x):
    q = x["question"].lower()
    return any(e in q for e in EGO)


def answer_kind(gts):
    a = gts[0].lower().strip()
    w = a.split()
    if a in ("yes", "no"):
        return "yes/no"
    if re.fullmatch(r"\d+|one|two|three|four|five|six|seven|eight|nine|ten|zero", a):
        return "number"
    if w and all(x in COLORS for x in w):
        return "color"
    if len(w) == 1:
        return "1 word"
    if len(w) <= 3:
        return "2-3 words"
    return "4+ words"


sqa_meta = {x["question_id"]: x for x in json.load(open("data/SQA/SQA_test.json"))}
OUT = {}
for ds in ("scanqa", "sqa"):
    for K in BUD[ds]:
        rows = load(COVER[(ds, K)])
        dsn = "scanqa" if ds == "scanqa" else "sqa"
        for extra in (f"xd_{dsn}_{K}", f"xd_seeds_{dsn}_{K}", f"ns_{dsn}_{K}", f"ns_seeds_{dsn}_{K}", f"xa_{dsn}_{K}"):
            for q, r in load(extra).items():
                if q in rows:
                    rows[q]["res"].update(r["res"])
        M = {"CoVeR": f"cover@{K}"}
        for s in (0, 1, 2):
            suf = "" if s == 0 else f":seed={s}"
            M[f"dynvox s{s}"] = f"{XD}{suf}@{K}"
            M[f"r128 s{s}"] = f"{RN}{suf}@{K}"
        M["skeleton s0"] = f"{XD.replace(':avox=0.4', ':anc=0.4')}@{K}"
        qs = [q for q, r in rows.items() if all(k in r["res"] for k in M.values())]
        n = len(qs)
        ok = {m: [rows[q]["res"][k]["ok"] for q in qs] for m, k in M.items()}
        ans = {m: [rows[q]["res"][k]["answer"].strip() for q in qs] for m, k in M.items()}
        gts = [rows[q]["gts"] for q in qs]
        if ds == "scanqa":
            groups = [qtype_scanqa(rows[q]["question"]) for q in qs]
        else:
            groups = [qtype_sqa(sqa_meta.get(q, sqa_meta.get(int(q)) if str(q).isdigit() else None) or {"question": rows[q]["question"]}) for q in qs]
        kinds = [answer_kind(g) for g in gts]
        res = dict(n=n, groups={}, kinds={}, flips={}, seeds={}, scenes={})
        cid = {}
        if ds == "scanqa":
            for m in M:
                cid[m] = cider_per_sample(ans[m], gts)
        dyn = [f"dynvox s{s}" for s in (0, 1, 2)]
        r128 = [f"r128 s{s}" for s in (0, 1, 2)]

        def block(sel_idx):
            e = {"n": len(sel_idx)}
            for m in M:
                e[m] = dict(em=100 * sum(ok[m][i] for i in sel_idx) / max(len(sel_idx), 1),
                            words=st.mean(len(ans[m][i].split()) for i in sel_idx) if sel_idx else 0)
                if ds == "scanqa":
                    e[m]["cider_contrib"] = 100 * sum(cid[m][i] for i in sel_idx) / n     # adds up to corpus CIDEr
                    e[m]["cider_mean"] = 100 * st.mean(cid[m][i] for i in sel_idx) if sel_idx else 0
                    e[m]["rouge"] = 100 * rouge_l([ans[m][i] for i in sel_idx], [gts[i] for i in sel_idx]) if sel_idx else 0
                if m != "CoVeR":
                    e[m]["net"] = sum(ok[m][i] and not ok["CoVeR"][i] for i in sel_idx) - sum(ok["CoVeR"][i] and not ok[m][i] for i in sel_idx)
            e["gt_words"] = st.mean(len(gts[i][0].split()) for i in sel_idx) if sel_idx else 0
            for fam, ms in (("dynvox", dyn), ("r128", r128)):
                e[fam] = dict(em=(st.mean(e[m]["em"] for m in ms), st.pstdev([e[m]["em"] for m in ms])),
                              nets=[e[m]["net"] for m in ms], consistent=len({(x > 0) - (x < 0) for x in [e[m]["net"] for m in ms]}) == 1)
                if ds == "scanqa":
                    e[fam]["cider_contrib"] = st.mean(e[m]["cider_contrib"] for m in ms)
                    e[fam]["cider_mean"] = st.mean(e[m]["cider_mean"] for m in ms)
                    e[fam]["rouge"] = st.mean(e[m]["rouge"] for m in ms)
                    e[fam]["words"] = st.mean(e[m]["words"] for m in ms)
            return e

        for g in sorted(set(groups)):
            res["groups"][g] = block([i for i in range(n) if groups[i] == g])
        for g in sorted(set(kinds)):
            res["kinds"][g] = block([i for i in range(n) if kinds[i] == g])
        if ds == "sqa":
            res["ego"] = {lab_: block([i for i in range(n) if ego(sqa_meta.get(qs[i], {"question": rows[qs[i]]["question"]})) == flag])
                          for lab_, flag in (("egocentric wording", True), ("no egocentric wording", False))}
        res["all"] = block(list(range(n)))
        # flips vs CoVeR and between seeds
        for m in ("dynvox s0", "r128 s0", "skeleton s0"):
            same = sum(ans[m][i].lower() == ans["CoVeR"][i].lower() for i in range(n))
            res["flips"][m] = dict(same_answer=100 * same / n,
                                   ours_only=sum(ok[m][i] and not ok["CoVeR"][i] for i in range(n)),
                                   cover_only=sum(ok["CoVeR"][i] and not ok[m][i] for i in range(n)),
                                   both_right=sum(ok[m][i] and ok["CoVeR"][i] for i in range(n)),
                                   union_em=100 * sum(ok[m][i] or ok["CoVeR"][i] for i in range(n)) / n)
        for fam, ms in (("dynvox", dyn), ("r128", r128)):
            pair_same = [100 * sum(ans[a][i].lower() == ans[b][i].lower() for i in range(n)) / n for a, b in ((ms[0], ms[1]), (ms[0], ms[2]), (ms[1], ms[2]))]
            pair_flip = [sum(ok[a][i] != ok[b][i] for i in range(n)) for a, b in ((ms[0], ms[1]), (ms[0], ms[2]), (ms[1], ms[2]))]
            res["seeds"][fam] = dict(pair_same_answer=pair_same, pair_ok_flips=pair_flip,
                                     union3_em=100 * sum(any(ok[m][i] for m in ms) for i in range(n)) / n,
                                     majority_em=100 * sum(sum(ok[m][i] for m in ms) >= 2 for i in range(n)) / n,
                                     all3_em=100 * sum(all(ok[m][i] for m in ms) for i in range(n)) / n,
                                     cover_em=100 * sum(ok["CoVeR"]) / n)
        # scenes
        by_scene = defaultdict(list)
        for i, q in enumerate(qs):
            by_scene[rows[q]["scene_id"]].append(i)
        for sid, idx in by_scene.items():
            res["scenes"][sid] = dict(n=len(idx), cover=sum(ok["CoVeR"][i] for i in idx),
                                      dynvox=st.mean(sum(ok[m][i] for i in idx) for m in dyn),
                                      r128=st.mean(sum(ok[m][i] for i in idx) for m in r128))
        # answer changes: most frequent (CoVeR answer -> dynvox s0 answer) when exactly one is right
        ch_w, ch_l = Counter(), Counter()
        for i in range(n):
            a, b = ans["CoVeR"][i].lower(), ans["dynvox s0"][i].lower()
            if a != b:
                if ok["dynvox s0"][i] and not ok["CoVeR"][i]:
                    ch_w[(groups[i], a, b)] += 1
                elif ok["CoVeR"][i] and not ok["dynvox s0"][i]:
                    ch_l[(groups[i], a, b)] += 1
        res["top_changes_won"] = [(g, a, b, c) for (g, a, b), c in ch_w.most_common(12)]
        res["top_changes_lost"] = [(g, a, b, c) for (g, a, b), c in ch_l.most_common(12)]
        # length: per predicted answer length bucket, CIDEr mean (ScanQA)
        if ds == "scanqa":
            lb = {}
            for m in ("CoVeR", "dynvox s0"):
                for i in range(n):
                    L_ = min(len(ans[m][i].split()), 4)
                    lb.setdefault(m, {}).setdefault(L_, []).append(cid[m][i])
            res["cider_by_pred_len"] = {m: {str(L_): (len(v), 100 * st.mean(v)) for L_, v in sorted(d.items())} for m, d in lb.items()}
            # per-question records for later joins (GPU part)
            res["per_q"] = {q: dict(g=groups[i], cover=ok["CoVeR"][i], dyn0=ok["dynvox s0"][i],
                                    dyn=[ok[m][i] for m in dyn], c_cover=cid["CoVeR"][i], c_dyn0=cid["dynvox s0"][i])
                            for i, q in enumerate(qs)}
        else:
            res["per_q"] = {str(q): dict(g=groups[i], cover=ok["CoVeR"][i], dyn0=ok["dynvox s0"][i], dyn=[ok[m][i] for m in dyn])
                            for i, q in enumerate(qs)}
        OUT[f"{ds}@{K}"] = res
        print(f"{ds}@{K} n={n} done", flush=True)
json.dump(OUT, open("results/deep_dive/pred.json", "w"), indent=1)

# ------------------------------------------------------------------ printed tables
for key, r in OUT.items():
    ds, K = key.split("@")
    K = int(K)
    print(f"\n## {ds} {PCT[K]} ({K}), n={r['n']}\n")
    hdr = "| group | n | CoVeR EM | dynvox EM (3 seeds) | nets per seed | r128 EM (3 seeds) | r128 nets |"
    if ds == "scanqa":
        hdr += " CoVeR CIDEr | dynvox CIDEr | CIDEr gap contrib | words CoVeR/dyn/GT |"
    print(hdr + "\n|" + "---|" * hdr.count("|")[:-1] if False else hdr)
    print("|" + "---|" * (hdr.count("|") - 1))
    for g, e in sorted(r["groups"].items(), key=lambda kv: -kv[1]["n"]) + [("ALL", r["all"])]:
        d, q = e["dynvox"], e["r128"]
        line = (f"| {g} | {e['n']} | {e['CoVeR']['em']:.1f} | {d['em'][0]:.1f}±{d['em'][1]:.1f} | {d['nets']}{' *' if d['consistent'] else ''} | "
                f"{q['em'][0]:.1f}±{q['em'][1]:.1f} | {q['nets']}{' *' if q['consistent'] else ''} |")
        if ds == "scanqa":
            line += (f" {e['CoVeR']['cider_mean']:.1f} | {d['cider_mean']:.1f} | {d['cider_contrib'] - e['CoVeR']['cider_contrib']:+.2f} | "
                     f"{e['CoVeR']['words']:.2f}/{d['words']:.2f}/{e['gt_words']:.2f} |")
        print(line)
    print("\n(* = same sign of net vs CoVeR in all three seeds; CIDEr gap contrib = group's share of the corpus CIDEr gap, "
          "dynvox 3-seed mean minus CoVeR, sums to the total gap)")
    print("answer kinds:", {g: (e["n"], round(e["CoVeR"]["em"], 1), round(e["dynvox"]["em"][0], 1), e["dynvox"]["nets"]) for g, e in r["kinds"].items()})
    if "ego" in r:
        print("egocentric:", {g: (e["n"], round(e["CoVeR"]["em"], 1), round(e["dynvox"]["em"][0], 1), e["dynvox"]["nets"]) for g, e in r["ego"].items()})
    print("flips:", r["flips"])
    print("seeds:", r["seeds"])
    print("top changes won:", r["top_changes_won"][:8])
    print("top changes lost:", r["top_changes_lost"][:8])
    if "cider_by_pred_len" in r:
        print("CIDEr by predicted length:", r["cider_by_pred_len"])
