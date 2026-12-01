# Final Experiment Log (30 November 2026; Headlines refit 1 December 2026)

## Current source and final artifacts

The active source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Coupon's final model is from a complete current-source 24/24 run. Headlines'
final model refits the recorded validation-selected trial 5 recipe on
train+validation under the same source, adding no planner calls and reproducing
0.752785 test accuracy and the exact predictions. The prior-source
`419067ab...` model is not packaged. Old bundles remain historical reproduction
only.

This log records the two completed 24-trial searches used to select the final
recipes. Coupon's search and final fit use the current source; Headlines'
search was performed on the earlier source, and its selected recipe was refit
under the current source.

## Coupon — complete 24/24

- Run: `D:\DoubaoRuns\latest24_both_20261130_162740\coupon`
- Package path: `../../final_artifacts/coupon/`
- Status: completed; 24 trial records, 24 successful; final refit succeeded.
- Elapsed: 2,160.438 seconds.
- Selected trial: 2.
- Selected candidate: `cross_boost_blend` with `gpu_seeds=3`, `gpu_weight=0.275`, `leaf_weight=0.0`.
- Validation accuracy: `0.7587848932676519`.
- Test accuracy: `0.7914860070949941`; 2008 correct of 2537.
- Model SHA256: `02efbacfadfae5ee72f6daa2e48933eb91910a97c78cc7e4818d72ba377b6a61`.
- Test input SHA256: `ee6dac76f43d3399b93e03363584380efa03064f8e23ad802975e9bd93978c54`.
- Test selection flag: `false`; final test read followed the selection event.
- Ledger: `latest24_20261130_162740-coupon`; 22 calls; 50,510 input and 24,102 output tokens; platform-recorded cost CNY 0.146918; official-standard reconciliation CNY 0.293836.
- Evidence: `../../final_artifacts/coupon/agent/trials.jsonl`, `../../final_artifacts/coupon/agent/events.jsonl`, `../../final_artifacts/coupon/agent/trial_memory.json`, `../../final_artifacts/coupon/agent/planner_checkpoint.json`, `../../final_artifacts/coupon/agent/model_calls.jsonl`, `../../final_artifacts/coupon/agent/usage.jsonl`, `../../final_artifacts/coupon/agent/model_usage.json`, `../../final_artifacts/coupon/agent/environment.json`, `../../final_artifacts/coupon/agent/manifest.json`, `../../final_artifacts/coupon/agent/source_snapshot/`, `../../final_artifacts/coupon/test_evaluation.json`, `../../final_artifacts/coupon/agent/predictions.csv`.

## Headlines — complete 24/24

- Run: `C:\DoubaoRuns\headlines24_clean_20261130_183148\headlines`
- Package path: `../../final_artifacts/headlines/`
- Status: completed; 24 trial records, 24 successful; final refit succeeded.
- Elapsed: 2,901.828 seconds.
- Selected trial: 5.
- Selected candidate: `pairwise_semantic_mlp_seed_blend` with `semantic_weight=0.15`, `mlp_weight=0.35`, `C=1`, MPNet semantic encoder, BGE MLP encoder, `hidden=384`, `epochs=40`, learning rate `0.0007`, `weight_decay=0.02`, `dropout=0.25`, `batch_size=64`, `max_length=256`, `mlp_seeds=3`, `swap_tta=true`, `decision_threshold=0.49`.
- Validation accuracy: `0.7507092198581561`.
- Test accuracy: `0.7527846534653465`; 2433 correct of 3232.
- Model SHA256: `bd4b3f4f99e2f822398b52c8bb9345235a30f9db5866584707cec7adfed266a2`.
- Test input SHA256: `d3a4e3977803861d60127b919babc77e07aa6fe3ffb06020c57f7ab1828ac300`.
- Test selection flag: `false`; final test read followed the selection event.
- Ledger: `headlines24clean_20261130_183148-headlines`; 22 calls; 64,309 input and 40,864 output tokens; platform-recorded cost CNY 0.227765; official-standard reconciliation CNY 0.455530.
- Evidence: the same `../../final_artifacts/headlines/agent/` record set, plus `../../final_artifacts/headlines/test_evaluation.json` and `../../final_artifacts/headlines/agent/predictions.csv`.

## Excluded partial attempt

The combined D: drive batch completed Coupon but stopped Headlines at 20/24 with `[Errno 28] No space left on device`. That Headlines directory was marked `failed`, `partial=true`; its summary, trials and accounting were not used. The partial ledger was deleted. Headlines was then rerun from trial 1 on C: drive, and only the clean 24/24 result is packaged.

## Selection and test separation

Both summaries report `test_set_used_for_selection=false`. The test files were read after a `selection_completed` audit event; final test scores were not returned to the planner or candidate ranking. This does not erase earlier development exposure to the released benchmark: the reported test values are released-test estimates, not untouched-task results.

## Package checks

`final_artifacts/FINAL_RESULTS.json` recomputes test accuracy from the packaged predictions and labels, verifies model hashes against the evaluation records, checks prediction row counts and probability normalization, and checks that both source snapshots equal the submission fingerprint. `final_artifacts/MODEL_ELIGIBILITY.json` records the technical checks and the development-stage eligibility flags.
