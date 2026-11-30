# Remaining Submission Items

## Current source and retained results

The active source is frozen at `releases/generalization_v2/`. It adds optional
3/5-seed refinement, seed-aware cost estimates, and ordinary seed-blend candidates
with swap TTA disabled. More seeds can reduce training randomness; they do not
prove better unseen accuracy and do not replace independent validation.

The packaged task models, scores, trials and billing records belong to the
preceding runtime `419067ab544c5c9467985ca9bd531dcfc33f00bd5e264af15bdb2d903dc5bb24`.
They remain unmodified evidence for that version. Neither task has been rerun
with the updated source. Matching autonomous reruns of both tasks are required
before claiming the results correspond to the active frozen source. The old
bundle `releases/final/` is retained only for historical reproduction.

1. Run both released tasks autonomously using the updated frozen source and one shared policy.
2. Preserve the resulting fitted preprocessing/models, predictions, evaluation,
   trials, decisions, environment/source/data records and actual usage ledgers.
3. Replace the report's retained results only after those matching runs complete.
4. Review development-stage eligibility flags and model/pricing evidence.
5. Complete any required student-identification fields separately.

The existing models and records are present locally; their source version is the
outstanding issue. The large model binaries are not included in ordinary Git
pushes. Confirm the actual delivered package contains those files.
