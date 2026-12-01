> The active generalization extensions are frozen at `releases/final_v3/` and were run on both tasks.
> Coupon is promoted from the current-source rerun; Headlines refits the recorded recipe under the same source.
> See ../development/generalization_extensions.md for the new mechanisms and limits.

# Requirements and Submission Status

## Current source and final results

The active source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both final models are fitted by this source. Coupon's current-source rerun tied
0.791486 test accuracy and its new model is packaged. Headlines refits the
recorded validation-selected trial 5 recipe on train+validation under the same
source; the refit uses no planner calls and reproduces 0.752785 test accuracy
(2433/3232) with the exact packaged predictions. The old `419067ab...` model is
not packaged. The old bundles `releases/final/` and
`releases/generalization_v2/` are retained only for historical reproduction.



The preceding evaluation checkout was frozen at `releases/final/` and includes final artifacts for
Coupon and Headlines. This document maps the local assignment requirements to
implementation and supplied evidence. Technical artifact checks pass; formal
submission eligibility still requires manual review of the development-stage
runtime flags.

## One general SuperAgent

main.py is the unified entry point. One AutonomousPlanner owns each run, with
llm_agent_id fixed to planner. Fit workers execute candidates and do not inherit
the planner API credential. They are not additional decision-making agents.
Batch tasks run serially using the same source and algorithm policy. Input
schema and task IDs are supplied for loading and accounting, not model dispatch.
Ensemble members, repeated seeds and nested validation are estimators and
evaluation procedures inside the one agent.

## Autonomous search and held-out evaluation

The agent analyzes train/validation data, proposes candidates, records diagnosis
and outcomes, checks proposal bounds and duplicates, and selects by the specified
validation metric. Feature transformers fit only the appropriate training fold.
Final refitting can combine train and validation. If refits fail, verified trial
models can provide a partial solution. Selection uses no test statistic.

The designated test path stays guarded in both controller and workers throughout
search and refitting. File aliases are checked at Python open calls. Even with
progressive_output enabled, checkpoints do not predict test inputs. The final
selection event precedes test reads. Explicit predict/evaluate commands are for
the final evaluation phase only. The guards do not undo historical test reuse or
stop an operator from manually conducting prohibited post-hoc comparisons.

## Resource limits and reproducibility

The registry restricts language-model families and declared release/pricing
metadata. Actual token usage, reservations and per-task costs are accounted for
without inventing missing usage. Formal runs require a persistent shared ledger.
Unknown-usage timeouts are not replayed; documented failed requests without usage are excluded from the final course budget. The short format-repair request has a
single allowance and consumes a separate reservation. Local fallback is logged.

All runtime calls belong to the one planner. The ledger supports historical
records from other identifiers for auditing; this does not launch other agents.
Current requests use the planner identifier only.

Dependencies, observed versions, source snapshots, data hashes, seeds and device
reports support reproduction. Exact pretrained image weights and their source
URL/hash are recorded. device=auto selects CUDA when available, otherwise CPU.
Environment instructions are in reproducible_environment.md. Search/refit worker
timeouts and checkpoint recovery protect unattended runs. The official unseen
window remains supported, but no unseen evaluation has been performed here.

## Supplied evidence

- Coupon and Headlines each completed 24/24 trials and a successful final refit
  from the same runtime fingerprint `419067ab544c5c9467985ca9bd531dcfc33f00bd5e264af15bdb2d903dc5bb24`.
- Coupon: validation 0.758785, test 0.791486 (2008/2537), selected trial 2.
- Headlines: validation 0.750709, test 0.752785 (2433/3232), selected trial 5.
- Models, ordered predictions, test evaluations, trial/decision logs, environment
  records and per-run source snapshots are in `../../final_artifacts/`.
- Only complete 24-trial ledgers are retained: the two packaged runs and the two frozen-version verification runs. The failed 20/24 Headlines
  ledger was removed. The platform ledger and official-standard reconciliation are
  in `../accounting/pricing_confirmation.json`.
- The report has been rebuilt from the actual results.
- The preceding evaluation bundle is retained under `../../releases/final/`; package hashes are in
  `../../FINAL_FREEZE.json`.
- The AI tool usage statement is in `../../AI_USAGE.md`.

## Remaining release review

Runtime summaries still report `formal_runtime_checks_passed=false`,
`eligible_for_formal_submission=false` and `submission_review_required=true`
because these complete runs used `evaluation_stage=development`. The package does
not claim formal eligibility. A reviewer must accept the development-stage runs
or request a separate formal-stage evaluation.

Released tests were reused during development. The reported test scores are
released-test estimates, not results on an untouched unseen task. This disclosure
is repeated in the report and experiment log.

## Local verification policy

Use offline tests and synthetic HTTP responses. Do not run connectivity probes,
real model requests, ledger reconciliation or released-task searches merely to
verify code organization. Synthetic ledger fixtures use temporary test folders,
not the official .model_usage directory. New models and scores must not overwrite
the retained development artifacts. No code cleanup can guarantee unchanged
accuracy after a new stochastic search.

## Accounting clarification supplied on 26 November 2026

The newer course clarification supersedes earlier conservative unknown-cost holds: failed requests without usage do not consume the final-task budget and need no upper-bound reconciliation. Development costs are excluded from the course cap. See ../accounting/policy.md. All historical source records remain unchanged.

## Final source and run review on 30 November 2026

The final models were produced after the source review, using the same binary
ordered-text semantic fusion and the same one-planner architecture described
above. The Headlines preset threshold of 0.49 is compared on validation only.
Coupon and Headlines use input characteristics and the declared objective, not
dataset identity, to expose candidate families.

The two experiment source snapshots and both test evaluations resolve
to the preceding evaluation fingerprint. The updated submission root differs. The packaged models and predictions match their
evaluation hashes and row counts. No partial run is used as a final result.

Verification: the full offline synthetic suite previously ran 106 tests, with 105
passing and one cache assertion failing under a long Windows temporary path; a
focused rerun of that cache test and three planning tests passed with a short
project-local `TEMP/TMP` directory. That result remains code-verification
evidence. The final task scores come separately from the complete 24-trial runs.
