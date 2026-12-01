> Active-source update: the current source is frozen at `releases/final_v3/`.
> Coupon was rerun on this source and promoted; Headlines retains the stronger
> previous-source model because the current-source rerun scored lower.
> See [extension details](docs/development/generalization_extensions.md).

# Remaining Submission Items

## Current source and final results

The active source is frozen at `releases/final_v3/` with runtime fingerprint
`07c7154aaba30eec7e331a95336d92162a5b343f288a18d377f7df252d79f45e`.
Both tasks completed 24/24 trials on it.

Coupon's current-source rerun tied the retained 0.791486 test accuracy and its
new model is packaged. Headlines' current-source rerun reached 0.726795, below
the retained 0.752785, so the stronger previous-source Headlines model
(`419067ab...`) remains. This is an explicit mixed-source exception, not a
same-source claim.

1. Review development-stage eligibility flags and model/pricing evidence.
2. Confirm the delivered package includes the large local model binaries; they
   are intentionally absent from ordinary Git pushes.
All four student IDs are included in the report.
