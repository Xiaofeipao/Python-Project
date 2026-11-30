# Generalization Search Extensions

The active source now extends the earlier seed-refinement search. These are
implemented options, not measured accuracy improvements. No released-task run
or paid planner call was performed to build these extensions.

## Candidates and controls

- Tree blends retain their original defaults and expose CatBoost depth/L2 and
  XGBoost depth/L2 as independently refinable parameters.
- Successful blend families can compare fixed averaging, training-only OOF
  nonnegative normalized weights, and strong-regularization linear stacking.
  All preprocessing is cloned and refitted inside each OOF fold; external
  validation and designated test rows do not train the fusion model.
- Text seed blends can compare 3/5 seeds, smaller MLP heads, stronger regularization
  and disabling an existing swap option. Ordinary candidates never enable swap
  TTA automatically: label inversion is a task-semantic assumption.
- Numeric/tabular alternatives include bounded histogram gradient boosting and
  distance-weighted KNN for small numeric tables. Images can compare frozen
  ResNet features with an Extra Trees head against the existing logistic head.
  Text still retains sparse/linear, frozen encoder, small neural and optional
  fine-tuning alternatives. All methods are selected by modality, properties and
  observed validation feedback, never a dataset name.
- Resource estimates include seed count and OOF refits; isolated worker timeouts
  remain hard limits. Expensive options can reduce the number of completed trials.

## Diagnostics

With `nested_cv_folds` set to 2 or 3, bounded grouped diagnostics run inside the
training partition. Tabular groups use identical feature rows; text groups use
normalized token bags. This detects only lexical/duplicate grouping, not general
near-duplicate semantics, article identity, topics or chronological shifts.
Diagnostics report scores/variance separately to the planner and never replace
the announced validation metric. Invalid group support is recorded as skipped.
The existing seed-repeat statistics measure randomness on the same split, not
unseen-domain uncertainty. Do not infer an accuracy gain from a small seed mean
increase alone.

## Version boundary

The active source differs from `releases/generalization_v2/`, which remains an
immutable historical bundle. The retained models and numerical results remain
bound to their original experiment source. This development update has not been
re-frozen or run on released tasks. It requires a new explicit freeze and full
matching autonomous runs before replacing final evaluation claims.
