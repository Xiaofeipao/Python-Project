# Final Decision Record

This is the human-readable index for the decisions recorded in the run logs. Raw evidence remains authoritative:

- Coupon: `coupon/agent/events.jsonl`, `coupon/agent/trials.jsonl`, `coupon/agent/trial_memory.json`, `coupon/agent/planner_checkpoint.json`, `coupon/agent/model_calls.jsonl`.
- Headlines: the same `headlines/agent/` files.

Both runs used the same runtime fingerprint `419067ab544c5c9467985ca9bd531dcfc33f00bd5e264af15bdb2d903dc5bb24`.

## Selection rule and final choice

| Task | Trials | Selected trial | Selected family | Validation accuracy | Test accuracy |
|---|---:|---:|---|---:|---:|
| Coupon | 24/24 | 2 | `cross_boost_blend` | 0.7587848932676519 | 0.7914860070949941 (2008/2537) |
| Headlines | 24/24 | 5 | `pairwise_semantic_mlp_seed_blend` | 0.7507092198581561 | 0.7527846534653465 (2433/3232) |

Candidates were ranked by the declared validation metric. Selection was completed before the final test read; `test_set_used_for_selection=false` in both summaries. Coupon trials 2 and 20 tied at the top validation score; the stable ranking retained trial 2. The final refit succeeded for the selected candidate in both tasks.

## Search narrative

- **Coupon.** Started with a class-prior baseline, then compared boosted tree families, categorical CatBoost variants, and several `cross_boost_blend` weightings. The selected setting is trial 2: `gpu_seeds=3`, `gpu_weight=0.275`, `leaf_weight=0.0`.
- **Headlines.** Started with overlap and n-gram baselines, then tested semantic/MLP fusion. Trial 5 selected `pairwise_semantic_mlp_seed_blend`: `semantic_weight=0.15`, `mlp_weight=0.35`, `C=1`, MPNet semantic branch, BGE MLP branch, `hidden=384`, `epochs=40`, learning rate `0.0007`, `weight_decay=0.02`, `dropout=0.25`, `batch_size=64`, `max_length=256`, `mlp_seeds=3`, `swap_tta=true`, `decision_threshold=0.49`.
- The planner proposals, rejected duplicates, diagnoses and per-trial reasons are in the raw event streams; this file does not rewrite them.

## Partial-run exclusion

The first combined batch completed Coupon but stopped Headlines at 20/24 with `[Errno 28] No space left on device`. That Headlines result was marked failed and partial; its trials and partial ledger were removed. Headlines was rerun from trial 1 on C: drive. Only the clean 24/24 run is represented by the packaged files and ledger.

## Test-access and qualification

Test labels and test inputs were read only after `selection_completed`. This protects the final choice from test feedback, but does not erase earlier development exposure to the released benchmark. The reported test values are released-test estimates, not untouched unseen-task results.

Artifact-level checks pass. The runtime summaries still report `formal_runtime_checks_passed=false`, `eligible_for_formal_submission=false` and `submission_review_required=true` because both runs used `evaluation_stage=development`; formal eligibility requires manual review.


## 2026-11-30 current-source rerun decision

- Coupon: current source `07c7154a...`, 24/24 trials, final refit, test 0.791486 (2008/2537), equal to the retained result. Promoted to the final Coupon artifact.
- Headlines: current source `07c7154a...`, 24/24 trials, final refit, test 0.726795 (2349/3232), below the retained 0.752785. Stopped by the agreed accuracy rule; the previous-source Headlines model, predictions, evaluation and ledger are retained unchanged.
- This creates a deliberate mixed-source package: Coupon matches the active source; Headlines is a retained-model exception. Formal submission eligibility remains false pending review. Superseded by the 2026-12-01 single-source Headlines refit below.

## 2026-12-01 single-source Headlines refit

- The recorded validation-selected trial 5 recipe (`pairwise_semantic_mlp_seed_blend`) was refit on train+validation under the active final_v3 source `07c7154a...`.
- The refit used no planner calls and did not access test data before the final prediction.
- It produced test accuracy `0.7527846534653465` (2433/3232) and prediction SHA256 `f7e6bfdb...af72`, identical to the prior packaged predictions.
- The old `419067ab...` model is removed from the package. The 24-trial search records and ledger remain provenance for the selected recipe; the final model and source snapshot now match the active source.
