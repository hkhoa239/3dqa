# Log of test-split evaluations (selection honesty)

**Why this log exists.** Every evaluation on the ScanQA validation split (4,675 questions, our "test") and the SQA3D test split (3,519 questions) is listed here. Method choices are informed by earlier test results, so the best reported number is partly selected; this log lets readers judge that.

**Earlier runs.** Evaluations from before 2026-12-13 (DIEM variants, the two-level track, cut3d, mmc) are listed in their own docs and results folders.

| Date | Method / configuration | Splits and budgets | Seeds | Results file | Note |
|---|---|---|---|---|---|
| 2026-12-13 | PnZ (pnz0.5,2) | ScanQA 4.5%, 9% | 0 | results/emq/pnz/pnz_scanqa.jsonl | User-requested override of a failed dev gate (exploratory) |
| 2026-12-13 | ZnC (ρ 0.5, γ 2, CORA cut at 16) | ScanQA 4.5%, SQA3D 4% | 0 | results/emq/znc/znc_{scanqa,sqa}.jsonl | Passed the failure-catching dev gate |
| 2026-12-13 | ZnC (same configuration) | ScanQA 4.5%, SQA3D 4% | 1, 2 | results/emq/znc/znc_{scanqa,sqa}_s12.jsonl | Planned follow-up after seed 0 beat our pool + CORA's cut |
| 2026-12-14 | ZnC (ρ 0.65, γ 2, CORA cut at 16), chosen by the pre-declared dev-grid rule (results/znc/grid_select.json) | ScanQA 4.5%, SQA3D 4% | 0 | results/emq/znc/znc_final_{scanqa,sqa}.jsonl | One final test run of the grid choice; seed 0 only by user decision |
| 2026-12-14 | ZnC (ρ 0.65, γ 2, cut at 20) and our pool + CORA's cut, Qwen3-VL-4B; all-token reference | ScanQA 4.5%, 9%; SQA3D 4%, 8% | 0 | results/znc_qwen/{test,full}_{scanqa,sqa}.jsonl | New backbone; configuration fixed on LLaVA, not tuned on Qwen |
| 2026-12-14 | ZnC (ρ 0.65, γ 2, cut at 16), LLaVA-OV-7B | ScanQA 9%, SQA3D 8% | 0 | results/emq/znc/znc_mid_{scanqa,sqa}.jsonl | Larger-budget cells for the main table (configuration fixed at 4-4.5%) |
| 2026-12-14 | ZnC (ρ 0.65, γ 2), LLaVA-OV-7B (cut at 16) and Qwen3-VL-4B (cut at 20; plus our pool + CORA's cut) | ScanQA 14%, SQA3D 17% | 0 | results/emq/znc/znc_hi_{scanqa,sqa}.jsonl, results/znc_qwen/test_hi_{scanqa,sqa}.jsonl | Larger-budget cells for the main table (configuration fixed at 4-4.5%) |
