# Final Artifacts — Coupon and Headlines

Both tasks were run to completion (24/24 successful trials) from the same runtime fingerprint:

`419067ab544c5c9467985ca9bd531dcfc33f00bd5e264af15bdb2d903dc5bb24`

| Task | Validation | Test | Correct / total | Selected trial | Family |
|---|---:|---:|---:|---:|---|
| Coupon | 0.758785 | 0.791486 | 2008 / 2537 | 2 | `cross_boost_blend` |
| Headlines | 0.750709 | 0.752785 | 2433 / 3232 | 5 | `pairwise_semantic_mlp_seed_blend` |

## Layout

- `coupon/agent/model.joblib` — final refitted Coupon model.
- `coupon/agent/predictions.csv` — final test predictions (2537 rows; ID-aligned).
- `coupon/agent/{trials,events,model_calls,usage}.jsonl`, `trial_memory.json`, `planner_checkpoint.json`, `environment.json`, `manifest.json`, `source_snapshot/` — search, decision and audit records.
- `coupon/test_evaluation.json`, `coupon/task.json`, `coupon/*.console.log` — evaluation metadata and run console output.
- `headlines/` — the same structure for Headlines (3232 prediction rows).
- `billing/coupon_24trial_ledger.json` and `billing/headlines_24trial_ledger.json` — the only retained billing ledgers; each is tied to a complete 24/24 run.
- `billing/ledger_inventory.json` — retention rule, hashes and totals; the failed 20-trial Headlines ledger is explicitly excluded.
- `billing/pricing_confirmation.json` — platform off-peak ledger and official-standard 2/8 reconciliation, both from recorded token counts.
- `DECISION_RECORD.md` — human-readable selection and exclusion summary; raw decisions remain in the JSONL logs.
- `FINAL_RESULTS.json` — machine-readable results, hashes, checks and accuracy recomputation, including the frozen-bundle record.
- `MODEL_ELIGIBILITY.json` — technical qualification checks and the development-stage eligibility flags.
- `evidence/assemble_evidence.py` — the script that generated `FINAL_RESULTS.json`, `MODEL_ELIGIBILITY.json`, the ledger inventory and pricing confirmation.
- `evidence/seal_package.py` — verifies the frozen bundle, writes `../FINAL_FREEZE.json` and the full `../PACKAGE_MANIFEST.json`.

## Qualification status

Artifact checks pass: 24/24 trials, final refit, validation-only selection, matching source/model hashes, matching prediction rows, exact recomputed accuracy, normalized probabilities and complete ledgers.

The runtime still reports `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because both runs used `evaluation_stage=development`. This folder therefore supports technical qualification and manual submission review; it does not claim formal eligibility.

## Billing summary

| Task | Calls | Input tokens | Output tokens | Platform-ledger CNY | Official-standard CNY |
|---|---:|---:|---:|---:|---:|
| Coupon | 22 | 50,510 | 24,102 | 0.146918 | 0.293836 |
| Headlines | 22 | 64,309 | 40,864 | 0.227765 | 0.455530 |

The platform ledger uses the recorded off-peak rates. The standard reconciliation applies the same tokens at the 2026-10-21 official 2/8 schedule and remains far below the RMB 20 cap. These runs are development-scope, so the course-budget charge is zero.
