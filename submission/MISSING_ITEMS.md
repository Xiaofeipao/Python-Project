> Active-source update: the current source is frozen at `releases/final_v3/`.
> Coupon was rerun on this source and promoted; Headlines refits the recorded
> selected recipe under the same current source and reproduces 0.752785 test accuracy.
> See [extension details](docs/development/generalization_extensions.md).

# Remaining Submission Items

## Current source and final results

The active source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both final models are fitted by this source.

Coupon's current-source rerun tied 0.791486 test accuracy and its new model is
packaged. Headlines refits the recorded validation-selected trial 5 recipe on
train+validation under the same source; the refit uses no planner calls and
reproduces 0.752785 test accuracy (2433/3232) with the exact packaged
predictions. The old `419067ab...` model is not packaged.

1. Review development-stage eligibility flags and model/pricing evidence.
2. Large model weights are optional under the instructor clarification. Include
   the recorded recipes/source snapshots and the tested refit script instead.
3. Confirm the Headlines refit provenance: the 24-trial search records come from
   the prior-source development run, while the final model and source snapshot
   match the active source.
All four student IDs are included in the report.
