"""
[EMQ] summarize scripts/bench_time.py output into per-stage and per-question cost tables.

  python scripts/bench_time_report.py results/timing/bench_time.jsonl

Per-question cost for a scene that serves q questions:
  CoVeR = (vision + geo_cover) / q              + sel_cover          + answer
  EMQ   = (vision + geo_emq + prefill) / q      + probe + sel_emq    + answer
q = 65.8 (ScanQA val), 52.5 (SQA3D test): the real questions per scene; q = 1: one question per scene.
answer = time-to-first-token on the K-token sequence (same length for both methods).
"""
import json
import statistics as st
import sys
from collections import defaultdict

QPS = {"scanqa": 65.8, "sqa": 52.5}
NAME = {"scanqa": "ScanQA", "sqa": "SQA3D"}


def med(xs):
    return st.median(xs) if xs else float("nan")


def main(path):
    rows = [json.loads(l) for l in open(path)]
    meta = rows[0]
    scenes = defaultdict(list)
    qs = defaultdict(list)
    for r in rows[1:]:
        (scenes if r["kind"] == "scene" else qs)[r["dataset"]].append(r)
    print(f"GPU: {meta['gpu']}; torch {meta['torch']}; args {meta['args']}\n")
    for ds in scenes:
        S, Q = scenes[ds], qs[ds]
        sc = {k: med([s[k] for s in S]) for k in ("vision", "geo_cover", "geo_emq", "prefill", "ttft_all", "n_valid")}
        probe = med([q["probe"] for q in Q])
        print(f"## {NAME[ds]}: {len(S)} scenes, {len(Q)} questions (medians, ms)")
        print(f"per scene: vision {sc['vision']:.0f} | geo CoVeR {sc['geo_cover']:.1f} | geo+embed EMQ {sc['geo_emq']:.1f} | "
              f"EMQ scene prefill {sc['prefill']:.0f} | unpruned TTFT {sc['ttft_all']:.0f} | n_valid {sc['n_valid']:.0f}")
        print(f"per question: EMQ probe {probe:.1f}\n")
        Ks = list(Q[0]["K"].keys())
        print("| K | sel CoVeR | sel CoVeR no-sync | sel EMQ | probe+sel EMQ | TTFT CoVeR | TTFT EMQ | gen CoVeR (tok) | gen EMQ (tok) | same set | answers match logs C/E |")
        print("|---|---|---|---|---|---|---|---|---|---|---|")
        summary = {}
        for K in Ks:
            g = lambda k: med([q["K"][K][k] for q in Q])
            mean_tok = lambda k: st.mean(q["K"][K][k] for q in Q)
            same = sum(q["K"][K]["nosync_same"] for q in Q)
            mc = [q["K"][K]["match_cover"] for q in Q if q["K"][K]["match_cover"] is not None]
            me = [q["K"][K]["match_emq"] for q in Q if q["K"][K]["match_emq"] is not None]
            summary[K] = dict(sc=g("sel_cover"), sn=g("sel_cover_nosync"), se=g("sel_emq"),
                              tc=g("ttft_cover"), te=g("ttft_emq"))
            print(f"| {K} | {g('sel_cover'):.0f} | {g('sel_cover_nosync'):.0f} | {g('sel_emq'):.0f} | {probe + g('sel_emq'):.0f} | "
                  f"{g('ttft_cover'):.0f} | {g('ttft_emq'):.0f} | {g('gen_cover'):.0f} ({mean_tok('ntok_cover'):.1f}) | "
                  f"{g('gen_emq'):.0f} ({mean_tok('ntok_emq'):.1f}) | {same}/{len(Q)} | {sum(mc)}/{len(mc)} {sum(me)}/{len(me)} |")
        print()
        for q_, label in ((QPS[ds], f"amortized over {QPS[ds]} questions/scene"), (1, "one question per scene")):
            print(f"Per-question total, {label} (ms):")
            print("| K | CoVeR | CoVeR no-sync | EMQ | EMQ / CoVeR | EMQ / CoVeR no-sync | break-even q vs CoVeR | vs no-sync |")
            print("|---|---|---|---|---|---|---|---|")
            for K in Ks:
                s = summary[K]
                ans = (s["tc"] + s["te"]) / 2      # same sequence length; average the two measurements
                c = (sc["vision"] + sc["geo_cover"]) / q_ + s["sc"] + ans
                cn = (sc["vision"] + sc["geo_cover"]) / q_ + s["sn"] + ans
                e = (sc["vision"] + sc["geo_emq"] + sc["prefill"]) / q_ + probe + s["se"] + ans
                extra = sc["geo_emq"] + sc["prefill"] - sc["geo_cover"]

                def be(sel_c):
                    gain = sel_c - s["se"] - probe
                    return f"{extra / gain:.1f}" if gain > 0 else "never"
                print(f"| {K} | {c:.0f} | {cn:.0f} | {e:.0f} | {e / c:.2f} | {e / cn:.2f} | {be(s['sc'])} | {be(s['sn'])} |")
            print()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/timing/bench_time.jsonl")
