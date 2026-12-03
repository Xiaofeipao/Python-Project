# Final Task Artifacts

- `coupon/` and `headlines/`: task configuration, original 24-trial search and
  decision logs, environment snapshots, fitted solution, predictions and evaluation.
- `billing/`: the two corresponding original ledgers and a deduplicated inventory.
- `FINAL_RESULTS.json`: results and selection/refit source identities.
- `evidence/headlines_current_source_refit.json`: Headlines refit provenance.
- `evidence/report_audit.json`: verified planner counts, winner origins, timings,
  ledger hashes and the scope of the recorded Headlines refit verification.
- `RECOVERY_07C7.json` and `headlines/SOURCE_LINEAGE.md`: concise provenance notes.

Both solutions use the final frozen implementation for prediction. Headlines
retains its earlier search record and was refitted with that implementation.
This is shared architecture and model lineage, rather than an identical search revision.
Original JSONL logs, calls and ledger bytes have not been reassigned or rewritten.
The evaluation results are development observations after historical test exposure.

Agent `source_snapshot/` directories are identical-runtime copies needed by the
recorded-recipe refit script. The immutable `releases/final/` bundle is the
only retained release. Large fitted weights are optional when using the supplied
refit script; preprocessing and prediction code are included.
