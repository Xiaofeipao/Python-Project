# Accounting Records

This directory describes the four retained billing ledgers: the packaged Coupon and Headlines runs plus their frozen-version verification reruns. It is an index, not a replacement ledger. The call-level JSON files in `../../final_artifacts/billing/` remain the source of truth.

## Read in this order

1. `../../final_artifacts/billing/ledger_inventory.json`: retention rule, two ledger hashes, token totals and costs. The failed 20-trial Headlines ledger is explicitly excluded.
2. `../../final_artifacts/billing/pricing_confirmation.json`: official-standard and platform-ledger rate reconciliation.
3. `../development/current_results.json`: final model pointers, scores and qualification flags.
4. `../development/experiment_log.md`: final experiment narrative and the partial-run exclusion.
5. `../guides/api_usage.md`: credential setup, usage accounting and operational safeguards.

## Source of truth

The retained files are `coupon_24trial_ledger.json` and `headlines_24trial_ledger.json`. Each contains 22 recorded calls and is bound to a completed 24/24 trial run. Run snapshots and `model_calls/` are supporting evidence; they are not additional charges.

## Pricing basis

The platform ledger uses the user-requested fixed off-peak schedule for DeepSeek-V4.1-Flash: CNY 1 per million input tokens and CNY 4 per million output tokens, all input at the cache-miss rate. No cache discount, promotion or free credit is applied. This recorded cost is CNY 0.146918 for Coupon and CNY 0.227765 for Headlines.

For the assignment's official-standard check, `pricing_confirmation.json` also reconciles the identical token counts at CNY 2 input / CNY 8 output per million: CNY 0.293836 and CNY 0.455530, or CNY 0.749366 combined. Both tasks remain below the RMB 20 per-task cap. The reconciliation does not alter the original ledger bytes.

These are development-scope records. Under the 26 November clarification, development cost does not consume the final-task budget; the course-budget field is zero. Provider invoices and platform quotas remain separate.

## Retention rule

Only billing ledgers belonging to complete 24/24 trial runs of the two final tasks are retained. The Headlines attempt that stopped at 20/24 after `[Errno 28] No space left on device` is excluded, and its partial ledger was removed. No partial or failed run is presented as a final-task ledger.

Accounting code remains in `superagent/governance/usage_ledger.py`; inspection is through `scripts/api/reconcile_usage.py`. Ledger files are not edited to reorganize the repository, because recovery records may contain bound paths.
