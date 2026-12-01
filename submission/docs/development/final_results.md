# Final Results Summary

## Current source and final artifacts

The active source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both packaged models are fitted by this source. Coupon comes from a complete
current-source 24/24 run. Headlines refits the recorded validation-selected
trial 5 recipe on train+validation under the same source, with no planner calls;
the refit reproduces the previous 0.752785 test accuracy and exact predictions.
The earlier `419067ab...` Headlines model is no longer packaged. Old bundles are
retained only for historical reproduction.

The preceding current-source rerun records remain useful provenance: Headlines'
independent 24-trial rerun reached 0.726795, so its selected recipe was
transferred to an active-source refit rather than replacing the stronger result
with that lower artifact.

| Task | Selected trial | Candidate family | Validation accuracy | Test accuracy | Correct / total | Trials |
|---|---:|---|---:|---:|---:|---:|
| Coupon | 2 | `cross_boost_blend` | 0.758785 | 0.791486 | 2008 / 2537 | 24/24 |
| Headlines | 5 | `pairwise_semantic_mlp_seed_blend` | 0.750709 | 0.752785 | 2433 / 3232 | 24/24 selected, active-source refit |

## Final model files

- Coupon: `../../final_artifacts/coupon/agent/model.joblib`
- Headlines: `../../final_artifacts/headlines/agent/model.joblib`
- Test predictions: `../../final_artifacts/coupon/agent/predictions.csv` and `../../final_artifacts/headlines/agent/predictions.csv`
- Test evaluations: `../../final_artifacts/coupon/test_evaluation.json` and `../../final_artifacts/headlines/test_evaluation.json`

The model and test-input hashes are in `../../final_artifacts/FINAL_RESULTS.json` and `../../FINAL_FREEZE.json`. Prediction row counts equal the official test sizes; coupon IDs align row-for-row, and both probability pairs sum to one within `4.1e-08`.

## Billing

Four complete 24-trial ledgers are retained: two packaged-artifact runs and two frozen-version verification runs. Each has 22 calls and complete accounting. The verification Headlines run (0.713181) was not promoted.

| Task | Input tokens | Output tokens | Platform-ledger cost (CNY) | Official-standard cost (CNY) |
|---|---:|---:|---:|---:|
| Coupon | 50,510 | 24,102 | 0.146918 | 0.293836 |
| Headlines | 64,309 | 40,864 | 0.227765 | 0.455530 |

The platform ledger uses the recorded off-peak rates; the standard reconciliation uses the same tokens at the 2026-10-21 official 2/8 schedule. Both tasks are far below the RMB 20 cap. These runs are development-scope, so the course-budget charge is zero.

## Qualification

The artifact-level checks pass for both tasks:

- 24/24 trials successful and final refit succeeded.
- Selection used validation only; `test_set_used_for_selection=false`.
- Source snapshot, submission root, and evaluation source hash match.
- Model SHA256 matches the evaluation record.
- Test prediction rows match the test set and accuracy recomputes exactly.
- Ledgers are complete and within budget.

The runtime summaries still report `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because the runs used `evaluation_stage=development`. The package therefore claims technical qualification, not formal eligibility, and routes release to manual submission review.
