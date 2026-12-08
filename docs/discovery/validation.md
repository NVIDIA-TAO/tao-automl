# Validation and scientific confirmation

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for validation and scientific confirmation.

## Validation and frozen-test boundary

Repeated research decisions can overfit a validation set. `ValidationPolicy`
therefore declares one or more exploration-validation splits (including
operator-materialized validation folds) and keeps confirmation views separate.
More than one screening split requires an explicit `exploration_aggregation`:
`arithmetic_mean` gives every split equal weight, while `worst_case` uses each
metric's declared direction. No sample-size weighting or missing-metric
imputation is inferred. Each trial trains once, evaluates the same selected
checkpoint on every declared split, and becomes a faithful completed observation
only when every evaluation succeeds. Per-split metrics remain in the ledger;
baseline verification, micro-HPO and full HPO use the same aggregate contract.
Each split gets a separate parser feasibility gate and isolated evaluation
command, with a reserved job slot and a shared trial deadline. Authenticated
per-split receipts let resume reuse completed evaluations after a later split
is interrupted. Training-time evaluator parity still uses the adapter's first
declared exploration split; it is not an assertion about an aggregate training
metric. These evaluation folds do not imply cross-validation retraining on
different training complements.

Confirmation may use explicitly declared splits or deterministic generated
folds from the exploration splits; finalist seeds and bootstrap intervals remain
separate from screening aggregation and require their own confirmation policy.
`FinalTestPolicy` keeps test evaluation frozen until recipe, checkpoint, seed,
and fold selection has been sealed.

An explicitly disabled final policy is also retained in compiled recipe hashes
and exports. Persistence screens this exact schema-validated access-control
declaration separately from measurement content; `disabled: true` is not a test
result. Extra policy fields, actual test measurements elsewhere in the bundle,
and credentials still fail admission. This does not disable leakage checks.

Confirmation and final evaluation are explicit opt-ins and default to
`false`. Enable them in the trusted loop configuration when the run must prove
a target improvement and perform the one-way frozen final evaluation:

```yaml
automl:
  discovery:
    confirmation_enabled: true
    final_evaluation_enabled: true
```

`target_improvement_confirmed` requires confirmation evidence; enabling final
evaluation never exposes the final split before the durable selection seal.

For a new improvement-claiming campaign, configure the prospective
[`validation_policy.confirmation_decision_policy`](validation.md#scientific-confirmation-decisions):
fixed matched seeds, a minimum primary gain, explicit secondary guardrails and
a single decision after all fits. It distinguishes improved, regressed,
inconclusive and incomplete execution. Only improved recipes can proceed to
successful export or final evaluation under that opt-in. The comparison-only
legacy behavior below remains for existing identities and resume.

Distinguish a goal from an admission constraint. `ProblemSpec.target_improvement`
controls whether termination can report that the improvement goal was reached;
it does not itself reject a recipe below that goal. Confirmation admission uses
the declared metric thresholds, objective/resource constraints, and a positive
`minimum_improvement` when configured. A completed confirmation protocol or a
`confirmed` recipe is therefore not, by itself, evidence of improvement. Report
the paired measured improvement and target-attainment flag separately. A zero
target requests matched baseline measurements and tests a non-regression goal;
it does not guarantee that any candidate achieves it. With no target and zero
minimum improvement, matched baseline confirmation is omitted rather than
invented. Screening promotion also does not guarantee a qualifying full-HPO
winner: retain every optimizer trial and exact later rejection.

When confirmation produces multiple seed/fold observations, the problem
contract must declare an aggregation rule; no implicit average is invented.
Target and minimum-improvement decisions compare a candidate with a baseline
measured under the same confirmation split, seed, fold, and aggregation
protocol. Independent confirmation fitting sees only declared training
splits; it cannot silently reuse exploration labels. Generated folds instead
mount a trusted complementary training partition and held confirmation
partition to their respective commands.

An approved `max_concurrent_recipes` policy also applies to independent
confirmation fits: the matched baseline and finalist recipes share the same
bounded recipe wave. Seeds/folds remain serial within each recipe, and all
existing per-job resource limits and global budget reservations still apply.
Scientific comparison waits for the matched baseline and that candidate's
complete observations; finishing first does not confer promotion. Without an
explicit parallel policy, the original baseline-then-recipes order is retained.
Existing phase identities and completed observations are reused on resume.
Reconciliation also authenticates already-settled historical evaluation repairs
against their original approved revision, exact continuation and terminal job
receipt. Historical approval is not permission to retry: an unsettled, missing
or changed record remains an error, and no old cost is charged twice.

Test-labelled data, metrics, curves, checkpoints, and derived artifacts are
rejected or redacted from problem diagnosis, evidence prompts, proposals,
critique, screening, promotion, composition, HPO, and checkpoint selection.
They are not merely hidden from reports. The final evaluator gets a separate
post-selection evidence view and a bounded invocation count. A test value
injected into a pre-final record is a hard negative test case.

Research-provider request metadata is part of the same outbound trust
boundary as prompt context: nested holdout measurements are rejected before
transport, and nested credential keys, inline assignments, authorization
headers, credential-bearing URLs, private keys, and known token forms are
redacted before provider delivery or cache identity. Provider responses and
durable diagnostics apply the corresponding inbound/persistence firewall.


## Reviewed and autonomous policies

Reviewed policy pauses after independent critique and before compiling any
newly accepted proposal until its proposal ID is explicitly approved.
Autonomous policy applies the same typed constraints, deterministic gates,
budget rules, and audit log without those internal pauses. It does not widen
the configured maturity level, relax external launch authorization, expose
credentials, or make frozen test data available.


## Explicitly disabled final evaluation

Research and confirmation need not invent a final-test dataset. Operators may
declare `FinalTestPolicy(split_names=(), max_evaluations=0, disabled=True)` and
set `DiscoveryLoopConfig.final_evaluation_enabled=False`. This is an immutable
no-final policy, not an empty holdout grant. An absent policy still blocks
execution; ordinary enabled policies still require real test-labelled splits
and a positive evaluation cap. Disabled policies reject every test-labelled
dataset split, and all train/exploration/confirmation/baseline checks remain.

The compiler carries this explicit declaration in the content-hashed bundle.
Execution with that bundle requires the matching authoritative ProblemSpec;
the dataset-only fallback does not infer permission from an empty test list.
All dataset bytes remain excluded from compiled source and only the existing
phase-specific input projections are mounted. No final evaluator, checkpoint
read, selection-capability mint or test result is authorized by this policy.

Enabling final evaluation requires a new admitted policy and real split
contract; it changes the immutable problem and controller identities and
cannot be smuggled into an existing resume. It is not an automatic extension
of the old run. Default final policies and legacy recipe bundles omit the new
opt-in fields and retain their original serialization/content hashes.

## Matched baseline confirmation without an uplift target

For new improvement-claiming campaigns, also configure the prospective
[scientific decision policy](validation.md#scientific-confirmation-decisions). The legacy
comparison-only behavior below does not establish improvement.

The optional compiler field changes the automatically derived research-schema
fingerprint. Earlier cached research responses are not silently reused under
the new schema. This option was introduced under research protocol 16; default
problem serialization and ordinary HPO behavior remain unchanged.

`ValidationPolicy.matched_baseline_confirmation=true` independently requests
the controller's existing baseline fits and evaluations on the identical
confirmation split/seed/fold protocol used for finalists. It does not set a
numeric `target_improvement`, change `minimum_improvement`, or assert that a
target has been achieved. A lower-scoring candidate is still judged by the
separately declared objective/metric constraints, not an invented zero uplift.

The default is false and is omitted from canonical serialization, preserving
existing policy, problem, and recipe identities. Opting in changes the problem
and run identity; it is not a compatible continuation of an old campaign.

The normal dry-run envelope reserves one complete matched baseline protocol,
including all train/evaluate jobs, seed/fold expansion, and hard execution
bounds. Actual confirmation uses the existing baseline compiler, protected
phase evaluator, durable budget and cached result paths. With the option on,
missing, failed, mismatched, duplicated, or resource-invalid baseline
observations cannot constitute confirmed paired evidence. Numeric target and
minimum-improvement behavior is otherwise unchanged. No final-test permission
or data access is added. This option measures comparison evidence; it neither
makes a diagnostic training subset faithful nor increases an operator budget.

## Scientific confirmation decisions

Execution completion is not evidence of improvement. New campaigns can opt into
`validation_policy.confirmation_decision_policy`. This is a prospective contract,
not a resume-time reinterpretation of earlier measurements. Conventional HPO and
omitted-policy Discovery identities retain their existing behavior.

```yaml
validation_policy:
  exploration_split_names: [exploration]
  confirmation_split_names: [confirmation]
  finalist_seeds: [3, 7, 11, 17, 23]
  confirmation_aggregation: arithmetic_mean
  matched_baseline_confirmation: true
  confirmation_decision_policy:
    minimum_primary_improvement: 0.01
    secondary_max_regression: {balanced_accuracy: 0.0}
    minimum_seeds: 5
    confidence_level: 0.95
    bootstrap_samples: 10000
    comparison_family_size: 3
    minimum_positive_seed_fraction: 0.8
    inconclusive_action: stop
```

These metric names and numbers are illustrative, not generic defaults. Declare
thresholds in the actual metric's units and a tolerance for every secondary
metric; an empty map is valid only when there are no secondary metrics. The
family size must cover `automl.discovery.max_portfolio_size`. Enable confirmation
execution. The usual dry run budgets every baseline and finalist seed fit.

The deterministic decision compares candidate and unchanged baseline on exactly
the same declared split/seed/fold keys. Missing, duplicated, mixed-recipe or failed
observations cannot pass. Exploration or final observations are rejected. Folds
and splits are averaged within seed, then paired seed differences are resampled;
extra evaluator rows are not independent training replications. Direction-aware
positive differences always mean improvement, including minimize objectives.

The percentile bootstrap uses a fixed deterministic random stream, with
Bonferroni-adjusted tails across the declared recipe family and all metrics.
At least ten bootstrap draws per adjusted tail are required. These are approximate
seed-variation intervals on a fixed dataset, not exact statistical coverage or
population generalization guarantees; five seeds can still be inconclusive.

- `improved`: primary lower bound strictly exceeds the declared minimum (and
  the screening minimum when greater), enough paired seeds improve, every
  secondary lower bound clears its allowed regression, and existing metric,
  objective and measured-resource admission passes.
- `regressed`: primary upper bound is below zero, or a secondary upper bound is
  below its allowed regression. Preserve all measurements and costs.
- `inconclusive`: neither improvement nor regression is established, including
  mixed seed signs or insufficient precision. A negative mean remains visible.
- `execution_failed`: the fixed comparison protocol was not completed.

There is one look after the complete frozen seed set. Inconclusive means stop,
not add seeds until a result passes. No adaptive seed extension is implemented;
another scientific comparison needs a new prospectively approved campaign and
appropriate untouched data. `target_improvement` remains a termination goal,
not an implicit confirmation threshold.

Every outcome is retained as a `confirmation_decision` artifact, surfaced in
status and the terminal summary. Only improved recipes enter confirmed selection
and can reach final evaluation or normal successful export. Export recomputes
the scientific decision against stored matched observations. The explicit
diagnostic `--allow-unsuccessful` override retains the negative outcome and is
not a successful recipe export. Legacy exports say `not_assessed` scientifically;
old completed campaigns are never rewritten.
