# Recipes, feasibility and HPO

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for recipes, feasibility and hpo.

## Progressive widening and recipe isolation

`maximum_maturity_level` controls how far implementation may widen:

| Level | Allowed implementation |
|---:|---|
| 0 | Parameters already declared by the trainer |
| 1 | Existing trainer capability not exposed in the external AutoML schema |
| 2 | Registered experimental recipe plugin |
| 3 | Isolated generated source patch |
| 4 | Optional pinned external implementation with license review |

Research and critique prompts require preference for the lowest sufficient
level. The deterministic compiler derives a non-negotiable minimum from the
actual plan: public bound config only is level 0, any unexposed bound config is
at least level 1, a registered plugin is at least level 2, any source/new/test
operation is at least level 3, and any dependency change is level 4. A
composition inherits the maximum authenticated maturity of its parents and
operations. Contradictory implementation kinds and under-labelled maturity are
rejected in the proposal, plan, compiler, and feasibility gate. Missing public
schema support is not by itself a reason to discard a scientifically relevant
candidate.

Proposal and plan surface labels are explanatory, not authoritative. The
adapter resolves every config mutation and search parameter through its
operator-authored `config_field_bindings`. Literal patterns cover descendants,
`*` matches one path component, and terminal `**` matches a remainder. The
compiler unions all trusted surfaces and uses the most conservative trusted
checkpoint-shape effect; an absent/ambiguous binding, understated surface or
shape effect, or false public-schema claim fails closed. The immutable binding
receipt is re-derived at the feasibility gate.

A Level-2 binding that touches the `plugin` surface must additionally carry a
typed `registered_recipe_plugin` with a portable `plugin_id` and an exact
repository-relative `relative_path`. The adapter must enable
`capabilities.plugin_extensions` and separately list that path in
`plugin_locations`. Compilation resolves the path beneath the authenticated
trainer revision, rejects aliases and missing or empty implementations, hashes
the file or package content, and persists a gate-reverified plugin binding
receipt. Merely adding `plugin` to a proposal or config-surface label cannot
activate Level 2.

An implementation-planning role emits a typed `ExperimentPlan`: config
mutations, bounded source patch operations, new files, pinned dependency
changes, tests, train/evaluate intentions, search parameters, and expected
resource changes. The plan declares a `checkpoint_shape_effect` of
`preserves`, `changes`, or `unknown`; each search parameter carries the same
typed field and defaults to `unknown`. `RecipeCompiler` validates and
deterministically translates the plan into a content-addressed, immutable
`RecipeBundle`.

Trusted checkpoint-shape bindings are lower bounds, not required literal
annotations: `preserves < changes < unknown`. Every searched parameter and the
aggregate proposal/plan must cover the applicable bound and fixed operations.
`unknown` may conservatively cover known shape-preserving changes; it is not
by itself an unsupported implementation claim. Understatements still fail, and
unknown effects retain conservative checkpoint-sharing restrictions. This does
not relax exact operator-owned surface or public-exposure metadata.

Code-changing recipes receive independent source trees derived from the pinned
base revision. Patch paths must remain inside that tree, dependencies retain
identity/revision/license, and output and HPO state roots are recipe-local. Two
code-changing candidates never edit the same mutable checkout. Bundle hashes
cover source/plugin changes, dependencies, resolved config, commands,
dataset/evaluator contracts, checkpoint policy, compatibility, and resources.
Any model or checkpoint-semantics change receives a new deterministic
`resulting_model_fingerprint`, even when tensor shapes are preserved. The
compiler injects it only through the adapter-declared config path. Missing or
mismatched fingerprint plumbing fails closed instead of treating a base-model
checkpoint as compatible.

An installed trainer may live in a group-writable shared checkout. The compiler
secures only its newly copied private projection before applying recipe edits;
it never changes the original checkout's permissions. Executable file bits are
preserved, and symlink and descriptor-anchored destination checks still apply.

Proposal cost estimates are commitments, not permission to understate a run.
The planner must show that the adapter's trusted base profile plus its typed
resource delta conservatively covers the proposal's total training and
inference estimates. The compiler binds that floor into the bundle and the
gate independently re-derives it. Combined throughput uses the slowest
declared rate; adding a recipe cannot make a conservative profile look faster.

### Evidence-driven inherited search refinement

A child normally retains every parent parameter unchanged. To narrow an
inherited numeric range or categorical choices, include
`search_parameter_overrides` in both its proposal and its experiment plan.
Each record names the parameter, copies **every owning parent's parameter
SHA-256** from authenticated parent context, specifies the complete replacement
parameter, cites evidence, and explains the refinement. The replacement must
also appear exactly once in the child's final search space.

The compiler accepts a non-degenerate narrowing inside every owning parent's
range or choice set. Missing/stale parent hashes, dropped parameters, changed
types/conditions/checkpoint effects, and unexplained no-op overrides fail.
Overlapping parent ranges can be reconciled through an explicitly reviewed
common narrowing; disjoint ranges cannot. Config/source/deployment inheritance
is unaffected. The override and parent proofs are retained in recipe lineage,
cache identity, and export. Proposals without overrides retain their existing
serialization/content identity.


## Feasibility gates

Meaningful training budget is available only after all applicable gates pass:

- typed proposal and evidence provenance validation;
- solution, deployment, immutable split/metric, and maturity constraints;
- patch application, dependency resolution, license and secret checks;
- formatting, static analysis, focused tests, imports, and config resolution;
- model and data-loader construction;
- one-batch forward pass, finite loss, backward pass, and optimizer step;
- structured metric parsing and evaluator parity. Parity requires a typed
  training-side observation naming the primary metric, exact exploration
  split, finite value, `metric_best` role, normalized relative checkpoint path,
  and canonical file-or-directory checkpoint SHA-256. Standalone evaluation
  must reproduce that value against the same unchanged content; a legacy
  boolean parity assertion is rejected;
- checkpoint save/reload and full-state resume of model, optimizer, scheduler,
  epoch, and global step;
- scheduler horizon versus effective fidelity;
- model/checkpoint shape compatibility, resource preflight, and output-path
  isolation.

Full-state resume observations must report all four before/after epoch and
global-step counters as nonnegative JSON integers. Booleans, numeric strings,
fractional values and missing counters are rejected, not coerced. Restored-state
field names must be unique nonempty strings; every adapter-required state must
be present. Epoch cannot regress, and global step must increase. Gate contract
identity version 2 binds these stricter checks: an older completed gate report
cannot be silently adopted or re-executed under the new identity. Preserve the
old campaign and use a separately approved fresh workspace when upgrading.

A required gate cannot be treated as passed merely because it did not run.
Failures remain in the evidence store with their exact reason and consumed
resources. Non-sensitive diagnostics are retained exactly; a diagnostic that
contains a pre-final test measurement or high-confidence credential is
replaced by its safe error class, policy reason, and content digest in SQLite,
gate reports, trial receipts, and controller mirrors. Raw sensitive text is
never retained as a negative-result shortcut. Metric-best checkpoints are
selection artifacts; latest-progress
checkpoints are resume artifacts. Promotion pins the former while recovery
uses the latter, preventing stale-best resume loops and accidental deletion.
Both roles carry a path, byte count, and canonical content SHA-256 attestation
for either a single file or a sharded/directory checkpoint. Discovery
re-hashes that content after evaluation, when HPO state is committed or loaded,
before confirmation, at selection sealing, before frozen final evaluation,
and during export. A path that still exists but was replaced is rejected.

Gate tools are operator policy, not research-model output. Configure them under
`automl.feasibility_gates`, or place the same object in a separate file and pass
`--gate-config`:

Evaluator parity keeps checkpoint content, split and evaluator identities exact,
but floating-point scores may need a declared numerical tolerance. Set
`evaluator_parity_absolute_tolerance` and `evaluator_parity_relative_tolerance`
from the evaluator's numerical contract **before execution**, not by fitting a
tolerance to an observed score. A difference passes only when it is no larger
than `max(absolute_tolerance, relative_tolerance * max(abs(reference), abs(value)))`.
Both tolerances must be finite nonnegative numbers; zero requires exact equality
for that component. Existing configurations retain the strict `1e-12` defaults
and their original policy fingerprints. Nondefault values are fingerprinted and
recorded in parity results. Changing a frozen policy requires a fresh workspace;
never edit a completed failed report into a pass or bypass checkpoint identity.

```yaml
feasibility_gates:
  policy:
    run_runtime: true
    run_evaluation_parser: true
    command_timeout_seconds: 120
    # Stored diagnostic tails are truncated to this many characters.
    max_output_chars: 8000
    # stdout and stderr each have this hard streaming byte ceiling.
    max_capture_bytes: 1048576
    formatting_commands:
      - [python, -m, ruff, format, --check, .]
    static_analysis_commands:
      - [python, -m, ruff, check, .]
    focused_test_commands:
      - [python, -m, pytest, -q, tests/test_recipe_extension.py]
  dependency_check:
    argv:
      - /opt/tao/bin/check-recipe-dependencies
      - --source
      - "{isolated_source}"
      - --recipe
      - "{recipe}"
      - --dependencies
      - "{dependency_manifest}"
      - --output
      - "{output}"
```

Every configured command is an argv array executed with `shell=False`; command
strings and shell `-c`/`--command` forms are rejected. Formatting, static, and
focused-test commands run with the isolated trainer source as their working
directory. `max_output_chars` controls only the persisted diagnostic tail.
For training-based focused checks, opt into `policy.focused_recipe_context: true`
and configure an operator-owned command. It receives
`TAO_DISCOVERY_FOCUSED_CONTEXT`, pointing to a read-only version-1 JSON record
with the recipe identity, isolated `source_root`, authenticated
`configuration_path` and `configuration_sha256`, dedicated `output_root`, and
the exact typed `experiment_plan`. Only declared training inputs are mounted;
exploration, confirmation, final inputs and evaluation reference galleries are
not granted. The command can exercise recipe-specific parameter contrasts,
actual gradients and changed code paths without generating shell commands or
turning the runtime smoke into a mechanism check. Its success still does not
establish metric improvement, checkpoint continuation or evaluator parity;
the remaining gates and micro-HPO remain required. Keep this check code outside
candidate-mutable source, using the pinned operator runtime or explicit trusted
input contract. The context/config bytes are rechecked after execution.
This opt-in changes gate identity and needs a fresh execution contract. Omitted
or false preserves existing identities and source-only focused-check behavior.
`max_capture_bytes` is an independent per-stream ceiling: crossing it
terminates the local process group and fails the gate. It must be at least the
tail length and no greater than the 16 MiB core safety ceiling. Compatible
remote executors receive the bound before launch, and every returned result is
checked again before parsing or persistence. The optional dependency checker
additionally supports only four
placeholders, each as a complete argv token: `{isolated_source}` is the recipe's
source tree, `{recipe}` is its immutable `recipe_bundle.json`,
`{dependency_manifest}` is its compiler-written `dependency_changes.json`, and
`{output}` is a dedicated recipe-local checker output directory. Its exit code
is authoritative and its bounded stdout/stderr are retained in the gate report.
The dependency manifest placeholder is mandatory.

The gate configuration parser rejects unknown keys and wrong scalar/array
types. If no trusted dependency checker is configured, every plan that adds,
updates, or removes a dependency fails the dependency gate. Disabling runtime
or evaluator checks does not waive them: required checks are recorded as
skipped and the recipe remains ineligible.

Gate execution is dependency-aware. Safe in-process structural checks still
produce a complete diagnostic record, but a failed prerequisite prevents
dependency resolution, configured source commands, and runtime work from
launching. Those downstream checks receive explicit causal `skipped` records.
Configured commands stop at their first failure, and runtime validation stops
after a failed smoke, checkpoint, or resource prerequisite.


## Micro-HPO, promotion, and composition

Every feasible recipe receives a bounded micro-HPO over the parameters most
important to that recipe. Discovery does not assume baseline hyperparameters
are appropriate for a changed mechanism. Screening allocations are normalized
by expected compute rather than raw trial count and record GPU-hours, wall
time, peak GPU/CPU memory, throughput, checkpoint size, and relevant inference
cost.

Requested `micro_hpo_trials` is a ceiling, not a guarantee. Dry-run
`candidate_budget_allocation.micro_hpo_capacity` reports the normalized
base-profile cost per attempt and the maximum count admitted by
`micro_hpo_gpu_hours_per_recipe`. It uses the same trusted bound as execution,
including backend deadlines and every train/evaluate command; CPU-only trainers
use CPU-hours, and otherwise the fallback is wall-hours. Unknown costs remain
unresolved. Generated recipe costs, remaining global/category budgets and
optimizer termination can reduce the count further.

For example, a three-hour recipe allowance with a trusted 1.667-hour attempt
bound permits only one attempt, even when two trials were requested. Dry-run
coverage warnings expose this shortfall. One faithful screening run is not
evidence of multiple-configuration tuning. Size the approved allowance before
starting the campaign; this diagnostic neither changes frozen run inputs nor
increases any reservation or global limit.

Dry-run also reports `composition_capacity` using the same conservative
two-parent resource aggregation as execution, alongside the hardware,
deployment and per-run training wall-time limits. Resource-contract and
training-wall-time admission are reported separately: adequate storage and
memory alone do not establish that the combined time estimate fits the run
limit. If that base-profile combination exceeds a limit or cannot
verify a required resource, a coverage warning identifies the risk before
research and training. This is a scenario, not proof that future parents will
be eligible: configuration-dependent estimates and recipe deltas are still
unknown. It neither removes compatibility checks nor treats two independently
successful recipes as a tested composition. Correct estimates from trusted
evidence or provision an explicitly approved new contract; never silently
raise frozen limits to make a combination pass.

Recipe search semantics are preserved across the typed plan and the existing
AutoML schema. A `log_scale` numeric parameter is optimized in a natural-log
latent domain and decoded only when the trainer configuration is materialized;
the recorded recommendation therefore remains reproducible.

A prospective recipe's search interval may exclude its frozen base value.
For optimizer initialization only, Discovery projects an out-of-domain numeric
value to the nearest declared endpoint, or an excluded categorical value to
the first declared choice. This applies equally to linear/logarithmic numeric
domains and scalar/structured categories. It does not rewrite the bundle's
resolved config, widen the search, change observations, or substitute a metric.
The generated search schema records each projection under
`discovery_optimizer_default_adjustments`, and its identity is bound to HPO
state. Already-in-domain schemas retain their previous representation. Missing
paths, invalid numeric/boolean types, nonfinite defaults and malformed category
domains still fail closed. Static proposal validation translates this same HPO
schema before dependency tools or runtime/GPU checks and records its hash and
initializer adjustments. A passing trainer smoke alone is not HPO admission.

Conditional parameters use a strict parent-first numeric relation (`greater_than_parent`,
`greater_or_equal_parent`, `less_than_parent`, or
`less_or_equal_parent`). Unknown keys, categorical activation conditions,
mixed numeric types, cycles, and ranges that cannot satisfy the relation fail
closed. The bridge verifies the relation again before any trainer launch.

Categorical search over an existing trainer field can include JSON arrays,
objects or null. The bridge represents the whole value as one string category
using `canonical_json_category_v1`, then restores only an exact advertised
choice before trainer-config materialization. For example, a coefficient pair
or an entire configuration object is not split into unrelated scalar searches.
Research proposals still specify actual JSON values, not encoded tokens.
The encoded schema is bound into HPO state identity; actual configurations and
best configurations retain their structured values. Unknown tokens, duplicate
JSON choices, defaults outside the declared domain and overlapping search paths
are rejected. Existing scalar-only domains keep their previous representation.
This does not relax immutable fields, config-path bindings, checkpoint-shape
rules, numeric relational conditions or the scalar-only generated-extension
contract. It adds no sampler or trainer-specific parameter cases.

Multi-fidelity screening is enabled only when a fidelity is meaningful and
every recipe search parameter explicitly declares `checkpoint_shape_effect:
preserves`. `unknown` is fail-closed. Both automatic selection and explicitly
requested promotion engines reject unsafe parameters, so an explicit ASHA,
BOHB, DEHB, Hyperband, PBT, or Hyperband-ES choice cannot bypass this rule.
For integer fidelities, the bridge deterministically chooses a reduction
factor that divides the configured horizon and fits the physical-trial cap; it
does not apply a factor of two to an incompatible three-step horizon.
Single-fidelity Bayesian, BFBO, LLM Brain, Hybrid, and AutoResearch runs keep
the adapter-declared training horizon fixed; a recipe that attempts to search
that field is rejected before a trial is issued. This prevents a cheaper short
run from being mislabeled as faithful merely because it scored well.
Shape-changing or unknown parameters still work with single-fidelity engines:
each concrete trial receives a fingerprint derived from the recipe identity
and that trial's typed parameter values. A recipe is not rejected solely by
an arbitrarily short run, and it needs at least one configured faithful run
before full-HPO eligibility.

Portfolio promotion is deterministic for identical evidence and seeds. It can
retain a primary-metric leader, constrained or lexicographic leader,
cost-adjusted candidate, Pareto candidates, mechanistically diverse
near-leaders, and bounded challengers (one by default). The configured minimum improvement
and hard constraints are applied to measured values; an LLM can explain but
cannot supply missing metrics.

The diversity score is the minimum Jaccard distance from already selected
recipes over their changed surfaces and mechanism categories. Compatibility
tags are excluded: alternate wording of deployment/coexistence properties is
not evidence of a different mechanism. Those tags remain available to the
compatibility graph. Metric scores and deterministic recipe IDs break diversity
ties. Both the immutable run identity and promotion policy hash record
`surface-mechanism-jaccard-v2`. An older campaign cannot silently resume with
the new rule: retain its pinned implementation, or start a fresh workspace.
Older persisted decisions remain historical evidence and are not rewritten.

`max_portfolio_size` is a cap, not a request to fill every slot. The optional
typed `automl.discovery.portfolio_selection` object exposes the existing role
quotas and cost dimension without changing eligibility or compatibility:

```yaml
automl:
  discovery:
    max_portfolio_size: 4
    portfolio_selection:
      max_pareto_candidates: 2
      max_diverse_near_leaders: 2
      exploration_challengers: 2
      near_leader_fraction: 0.05
      cost_dimension: cpu_hours
```

The defaults are 2 Pareto candidates, 2 diverse near-leaders, 1 challenger,
tolerance 0.05, and cost dimension `gpu_hours`. Quotas are non-negative integers;
the tolerance is finite and in [0, 1]; cost dimensions name numeric
`ResourceProfile` fields. The near-leader gap is the tolerance multiplied by
`max(abs(best_primary_value), 1)`, not a statistical significance threshold.
Zero or unavailable cost never becomes infinite efficiency. Larger quotas do
not admit test-derived, unfaithful, resource-ineligible or below-threshold
results, force a particular mechanism, or guarantee a compatible composition.
Planning and execution resolve the same controls. Omitted, null, empty and
explicit-default objects preserve legacy serialized config/run identities;
nondefault controls are part of immutable run identity and cannot be changed
by resuming an old campaign. These controls preserve the default role quotas;
the diversity score follows the versioned method described above.

The compatibility graph records changed trainer surfaces, tags, dependency
sets, checkpoint shape, processor/backbone identity, memory, and deployment
impact. It detects competing code-path replacements, incompatible adaptation
modes, processors, checkpoints or dependencies, contradictory data changes,
combined resource overflow, and prohibited inference changes.

Shared recipe-local HPO parameters are not automatically competing code-path
replacements. The controller can authorize a narrowly scoped composition
candidate when compiler-authenticated operation footprints show that an
overlapping surface is search-only on both parents and the parameter contracts
have a nondegenerate common domain. Source/configuration behavior changes,
unverified footprints, incompatible parameter semantics, and all other graph
conflicts remain blocking. The graph does not invent `composable` tags or
rewrite a parent's search space. Differing parent ranges still require an
explicit, evidence-backed `SearchParameterOverride` bound to every owning
parent's current parameter hash; its replacement must remain inside all parent
domains. Eligibility to propose a composition is not approval to run it.
This changed composition authority is versioned independently of old frozen
research state; completed campaigns must retain their original protocol.

Strong complementary nodes may produce a bounded set of composition
proposals. A composition is a new proposal and recipe: it is independently
critiqued, compiled, gated, resource-checked, micro-tuned, and measured. Good
individual results never imply a good combination.


## Full-HPO handoff

Each surviving `RecipeBundle` owns a resolved recipe config, an external
AutoML schema for only that recipe, and an isolated AutoML state directory.
The bridge invokes existing TAO AutoML recommendation, trial-reporting, search
state, and optimizer implementations; it does not copy those algorithms.
The built-in command evaluator launches local argv processes. The built-in
`slurm` provider uses TAO SDK with digest-pinned images, same-path shared mounts,
workspace-owned SDK state, an authenticated request ledger, bounded redacted
logs, and scheduler reconciliation that adopts a durable job without duplicate
submission. Other schedulers can supply the same trusted evaluator interface.

The inner optimizer can be explicit, automatically selected, or entered into
a small configured optimizer race. Automatic selection considers dimension
count, numeric/categorical/conditional structure, checkpoint compatibility,
useful fidelities, metric noise, and parallelism. Incompatible model families
remain separate recipes instead of becoming one large conditional space.

### Carrying a screening configuration into full HPO

Set `full_hpo_seed_from_screening: true` under `automl.discovery` to enable
this policy, as the supplied examples do. The default remains false to preserve
existing run identities and behavior. For Bayesian and BFBO, the first
full-HPO recommendation is the objective-policy
leader among the same recipe's successful, sufficiently faithful micro-HPO
trials. The controller requires the completed micro-HPO stage and authenticated
engine result, checks that the measured configuration matches the exact recipe
search parameters, and records source-result/trial hashes in
`full_hpo_screening_handoff`. Only exploration evidence is eligible.

This is a **new, fully budgeted training/evaluation trial**, not an imported
score, an extra unbudgeted trial, or a reused training checkpoint. It occupies
one of `full_hpo_trials`; remaining recommendations still come from the
existing optimizer. The optimizer receives the exact scalar/log-domain/encoded
categorical point and retains its GP coordinates. A point the sampler would
not reproduce by its own decoding (a value on a bound of its range, which the
samplers never issue) is still trained exactly as measured, at the coordinate
of each value in its range; see "Measuring an experiment as it was designed"
in [exploration](exploration.md). A point with no place in the search domain
is rejected rather than silently sampled somewhere else. Initializer identity
is bound to the full-HPO stage, signed trial journal, result cache and native
optimizer state; changing it on resume is rejected.

Other optimizers currently retain their existing initialization behavior; their
searches are not reported as screening-initialized. Omitted or explicit
`full_hpo_seed_from_screening: false` retains the former fresh-search policy
and omits the disabled field from the serialized loop contract, preserving
its legacy fingerprint and round-trip behavior. Leave it disabled when resuming
an older Discovery run whose contract predates this feature; do not change
an in-flight run's scientific policy. Conventional HPO
keeps its default behavior. Its optional
`automl_initial_recommendation` setting is accepted only for Bayesian/BFBO and
must contain exactly the optimizer-domain searchable parameters.

A repeat at the same seed is not independent confirmation. This handoff keeps
the measured configuration from being lost, but does not guarantee that its new
measurement equals or improves on its screening score. Earlier observations
remain in the ledger with their original phase and provenance.


## Authenticated configuration/search unions (research protocol22)

The compiler-authenticated compatibility graph admits independent scalar SET
and tuning fields within the same coarse surface. Every parent retains its
complete immutable operation footprint. Shared assignments must have identical
full mutation hashes, including expected-value preconditions. Disjoint fields
are retained as a union; a container and any dotted descendant are not disjoint.

Common search paths still require the existing compatible-domain proof and,
when they differ, an explicit child narrowing with every current parent hash.
Independent parameters remain separately bound in the compatibility evidence.
New unions refuse conditional or non-preserving search fields. Existing exact
search-only inheritance retains its prior conditional behavior. Scalar/mixed
unions require complete parents that preserve checkpoint shape; non-scalar,
duplicate, merge/delete, source-overlap, plugin, dependency and changed
operational-contract exclusions are unchanged.

This is prospective graph eligibility, not an automatic merge. The compiler
still rejects dropped parent mutations/search parameters or stale narrowing
authority. Source, checkpoint, processor, deployment, resource, measured-parent
promotion and complementary-surface selection remain independent guards. Two
optimizer-only parents can be compatible without qualifying as complementary
composition candidates. Nothing promises an improvement or successful HPO.

Protocol22 changes campaign/cache identity; do not relabel or silently resume
protocol21 campaigns. The public footprint schema and existing identical-pair
proofs stay unchanged; union decisions add independent parameter and parent
mutation provenance to their existing overlap evidence. No technique catalog,
trainer-specific proposal, model access or external runtime is introduced.

## Authenticated scalar configuration overlap (protocol21)

The compatibility graph can recognize exact idempotent scalar `SET` operations
on a shared surface. This is a compiler-authenticated, in-process exception to
the coarse surface conflict, not a provider-authored tag or authority token.

Each parent footprint includes every affected mutation's path and full canonical
hash (kind, value and expected-value hash included), plus its complete affected
search-path set. Protocol21 required exact agreement on those sets; the
[protocol22 union](recipes.md#authenticated-configurationsearch-unions-research-protocol22) also admits independently bound
disjoint paths without changing shared assignments. A scalar is a
boolean, integer, finite number or string; mappings, sequences, null, merge,
delete and duplicate-path operations are not admitted. Trusted field bindings
and each complete parent must preserve checkpoint shape. Source overlaps,
plugins, dependency changes and changed operational contracts remain excluded.

Any searched domains must satisfy the existing common-domain proof. This narrow
exception refuses conditional domains; it does not infer a joint conditional
proof. Different domain/description hashes still require the child's explicit,
materially narrower common override with all current parent hashes. Existing
compiler parent-operation inheritance and all resource, checkpoint, processor,
deployment, lineage and constraint guards remain authoritative.

The decision and stored compatibility edge retain `config_overlap_evidence`
separately from search-only evidence. A compatible pair is only a prospective
composition: it does not establish promotion, complementarity, available budget,
scientific improvement or successful child execution. No technique catalog or
named method is introduced.

Research protocol21 creates a fresh campaign/cache identity. Do not replay an
old campaign as though it had used the new graph policy, alter old edges, or
silently resume protocol20 work. Source-display protocol20 remains unchanged.

## Contained parent routing (protocol 28)

Before the existing composition proposal cap, the controller omits a compatible
ancestor/descendant pair only when the authenticating compiler proves that one
parent already contains the other's exact implementation and search records.
The five operation lists and recipe search space are compared as ordered
subsequences, preserving record multiplicity; effective operational contracts
must also match. Lineage is traversed only through compiler-authenticated
footprints. Missing proof does not suppress a candidate; tampered compiler
records still fail authentication.

This is not semantic equivalence, range containment, or independent-parent
deduplication. Non-contained operation or search records remain eligible.
Adding operations to a child does not make a union with its fully contained
ancestor novel. Compatibility, strong measured-parent selection,
resource limits, abstention history, proposal caps, provider choice and all
compiler/critic gates remain unchanged. An alternative pair is not guaranteed
to produce a justified composition or a successful experiment.

The changed deterministic routing uses research protocol 28. Historical runs
and cached calls retain their original identity; use a fresh campaign rather
than reinterpreting a completed result.

The compatibility graph includes the complete required ancestor closure of
strong recipes, even if an ancestor is not currently promoted. Every ancestor
is compiler-authenticated; missing records or cycles remain errors. Candidate
enumeration and resource calculations still use only the original strong
recipe IDs, so including a weak ancestor grants it no proposal eligibility.

## Evidence-backed composition outcomes

Protocol 25 distinguishes a proposed composition from an explicit decision not
to propose one. Compatibility grants a permitted parent combination; it does
not establish scientific novelty or require fabricating a new mechanism.

For a composition-category next-generation call, a synthesizer may return zero
proposals with `composition_abstention`: the complete exposed set of
`candidate_content_hashes`, a nonempty `reason`, and visible prior packet or
analysis `evidence_references`. Other roles/categories and mixed
proposal/abstention responses refuse this field. Credential, test-data,
visibility, and provenance guards apply unchanged. Bare empty responses retain
the bounded, metered protocol-24 semantic retry and durable exhaustion rules.

The exact typed response and prompt audit remain immutable. The generation
stores `composition_abstentions`, each joining its `request_id`,
`parsed_response_sha256`, and typed abstention. Existing generation inspection
exposes these records. They are valid research outcomes, not recipes,
experiments, successful compositions, or evidence that a combination was
measured. Existing viable winners may continue through ordinary full HPO,
matched confirmation, frozen final evaluation, and zero-work resume.

Candidate routing still requires independently measured strong parents and
the same compiler-authenticated compatibility graph. Before its final cap it
prioritizes parent sets not previously proposed. Previously tried sets may
fill remaining slots, but a proposal using them must supply an explicit
`evidence_driven_difference` and genuinely new visible evidence against each
prior proposal for that parent set. Existing novelty, independent critic,
parent-preservation, and compilation checks remain mandatory.

Only prior generations affect this routing: persisting the current wave
cannot revoke its own candidate authority. A prior validated abstention
suppresses only its exact unchanged candidate content hashes, authenticated
against the original response/audit/context. A changed candidate or immutable
parent identity can become eligible; a generic claim of new evidence alone
does not override an exact abstention. Neither mechanism erases negative
history or silently falls back after a provider/schema/security failure.

Legacy outputs omit the absent optional field byte-for-byte, but the durable
protocol and response-schema identities change. Old campaigns/caches are not
upgraded or reinterpreted. Recorded CPU controller proofs establish these
execution and restart paths; they do not establish a successful live
composition or authorize a native workload.

## Recipe patch materialization integrity

Compiler version 15 applies each source patch independently of enclosing Git
repositories and inherited Git configuration. Git's `apply --no-index` alone is
not sufficient isolation: an extended-header patch in a repository subdirectory
can return success without applying its target.

Only patch application receives a minimal Git environment: the existing tool
search path, a fixed locale, disabled system/global configuration, and a discovery
ceiling at the canonical private projection's parent. Inherited repository,
worktree, index, config and helper overrides are not forwarded. Source snapshot
and authentication Git commands retain their existing behavior. The tool search
path is still operator-owned; this is not authentication of an arbitrary Git
executable.

Before and after each application, the compiler compares its complete
behavior-bearing source manifests. Exactly the declared destination must change.
A successful exit with no material change, or a change to another source entry,
refuses compilation before publication. Hash preconditions, path safety, strict
patch context, output/time ceilings, source control hashes, and compiler HMAC
authentication remain required. No patch is repaired or silently rewritten.

Version-14 receipts are not reused, admitted as compatibility footprints, or
accepted as parent lineage by version 15. An existing publication is retained
and fails closed; callers must use a fresh workspace to compile current recipes.
Research protocol 28 and the research/provider API are unchanged.

Regression coverage uses ordinary repositories and linked worktrees, real Git,
both header formats, descriptor-backed staging, hostile inherited Git variables,
no-op/other-target successes, two generic task fixtures, and a genuinely compiled
two-parent union. These tests establish materialization and identity behavior,
not scientific effectiveness or a new live outcome.
