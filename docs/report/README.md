# DIEM technical report (LaTeX)

Paper-style report on the current method, **DIEM** (decoder-induced e-means): coverage quantization of the visual tokens in
the joint space of 3D position and a metric derived exactly from the decoder's layer-0 weights, with a budget-matched voxel
prior and a weighted e-means (three seeds, mean +- std reported). No language-model layer runs before selection.

| File | Contents |
|---|---|
| `paper.tex` | the DIEM report: abstract, introduction, related work, method, experiments, analysis, limitations, appendix (proofs, hyperparameters, verification, negative results, reproducibility) |
| `paper_det.tex` | an earlier draft built around a deterministic e-means variant (superseded) |
| `paper_emq.tex` | the earlier EMQ report (scene prefill + LLM-attention probe), archived unchanged; it uses `generated/{tab_published,tab_subset,fig_curves_*}.tex` |
| `custom.bib` | bibliography |
| `generated/dv_*.tex` | DIEM tables, written by `scripts/paper_tables_dv.py`; do not edit by hand |
| `figure/qual_scanqa_{a,b}.png` | qualitative figure (kept tokens, CoVeR vs DIEM), written by `scripts/qual_vis.py` |
| `style.cls` | template class (unchanged) |

## Pending numbers

Cells shown as red "pending" (`\pend`) and paragraphs marked `[TODO]` depend on `logs/run_det_grid.sh` (dev search, then
one deterministic test run per budget). When it finishes:

```bash
python scripts/paper_tables_dv.py   # rewrites generated/dv_*.tex (+ results/paper_tables_dv.json)
grep -n "TODO" docs/report/paper.tex   # the prose to finish
```

## Compile

Overleaf (pdfLaTeX) compiles the folder as is. A local TeX Live needs `babel-latin`, `fontawesome5` and `inconsolata`
(the class and preamble load them).

```bash
cd docs/report
latexmk -pdf paper.tex
```

## Where the numbers come from

Baseline rows are the published results of CoVeR (Table 2, all five budgets, including OpenEQA), stored in `PUB` in
`scripts/paper_tables_dv.py`. Every DIEM number and our CoVeR run are recomputed from per-question files in
`results/emq/diem/` (final runs: `final_{scanqa,sqa}{,_hi}.jsonl`). Latency (CoVeR's released selector vs DIEM's final
configuration, idle GPU) comes from `results/timing/bench_det_{sqa,scanqa}_summary.json`; the deterministic-mode checks from
`results/det_check.json`; the OpenEQA HM3D construction statistics (macros in `generated/dv_hm3d.tex`) from
`data/openeqa/uniform12/*hm3d*/.done` and `results/hm3d_*.json`; the analysis numbers from `docs/deep_dive.md` and
`results/iwaq/phase0_summary.json`. DIEM's OpenEQA LLM-Match fills in once `results/openeqa/lmatch_summary.json` has all
1,636 questions scored (`logs/run_openeqa_lmatch_diem.sh`, needs OpenAI API credit).
