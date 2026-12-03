# Headlines Search and Refit

Both solutions share the same system architecture; Headlines retains its earlier
search record and was refitted with the final frozen implementation.
The search uses fingerprint `419067ab...`; the refit and packaged prediction
snapshot use `07c7154a...`. Complete fingerprints are in `../FINAL_RESULTS.json`.
Original search logs and API ledgers retain their recorded source identities.

## Verified prediction result

The existing refit verification reports identical predictions for all 3,232 rows
and the same accuracy, 0.7527846534653465 (2,433 correct), with zero additional
planner calls. The packaged predictions match the recorded SHA256:
`f7e6bfdb5d06ecb7706fd2e491c1365383a11a1c946d113d1551006cbce2af72`.
See `../evidence/headlines_current_source_refit.json` and
`../evidence/report_audit.json` for the verification record and artifact check.

This verifies the retained prediction result. The earlier autonomous search and
the final-implementation refit remain separately identified; the course's
same-final-version search requirement remains subject to review. The reported
scores are development observations after historical released-test exposure.
