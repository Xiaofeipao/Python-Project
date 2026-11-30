# Submission Completeness Checklist

## Updated search version

The current source adds optional 3-versus-5 seed refinement, seed-aware time
allocation, and ordinary seed-blend candidates with swap TTA disabled. These
changes have synthetic tests, not new released-task evaluations. The retained
models and scores come from runtime `419067ab544c5c9467985ca9bd531dcfc33f00bd5e264af15bdb2d903dc5bb24`.
They must not be attributed to the updated frozen runtime. New complete runs of
both tasks are needed to claim same-version results for this updated source.
The previous bundle remains at `releases/final/`; the updated bundle is at
`releases/generalization_v2/`. No original experiment or billing record is rewritten.


The requested final evidence has been supplied. The remaining caveat is the development-stage formal flag, not a missing model or result.

## Supplied

- [x] Two final fitted models from one runtime fingerprint: Coupon and Headlines.
- [x] Ordered final test predictions and test evaluations matching those models.
- [x] Complete 24/24-trial logs for both tasks: candidate trials, planner events, trial memory, checkpoints, model calls and usage.
- [x] Environment, hardware, source snapshot and resource records.
- [x] Two complete 24-trial billing ledgers; failed 20-trial Headlines ledger excluded.
- [x] Pricing inventory and official-standard reconciliation.
- [x] Updated report with actual validation/test accuracy and experiment outcomes.
- [x] Artifact-level eligibility checks and a verified frozen source bundle.
- [x] Package-level freeze record in `FINAL_FREEZE.json`; full file hashes in `PACKAGE_MANIFEST.json`.

## Results

| Task | Validation | Test | Correct / total | Trials |
|---|---:|---:|---:|---:|
| Coupon | 0.758785 | 0.791486 | 2008 / 2537 | 24/24 |
| Headlines | 0.750709 | 0.752785 | 2433 / 3232 | 24/24 |

## Remaining manual-review item

The runtime summaries retain `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because both runs used `evaluation_stage=development`. This package claims technical qualification, not formal eligibility. A reviewer must accept the development-stage runs or request a separate formal-stage release evaluation.

Historical released-test exposure is disclosed in the report and experiment log. The test scores are released-test estimates; they are not an untouched unseen-task result.

## Where to look

- `final_artifacts/FINAL_RESULTS.json`
- `final_artifacts/MODEL_ELIGIBILITY.json`
- `final_artifacts/billing/ledger_inventory.json`
- `final_artifacts/billing/pricing_confirmation.json`
- `docs/development/final_results.md`
- `docs/development/experiment_log.md`
- `report.pdf`
- `releases/final/frozen_manifest.json`
- `FINAL_FREEZE.json`
- `PACKAGE_MANIFEST.json`
