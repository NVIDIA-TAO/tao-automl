# Problem and trainer contracts

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for problem and trainer contracts.

## Required inputs

A Discovery run is defined by four versioned inputs:

1. A `ProblemSpec` in `problem.yaml`. It records the natural-language task,
   modality, model/trainer and pinned repository revision, base configuration,
   primary and secondary metric semantics and directions, target improvement,
   baseline evidence, dataset identities and immutable split purposes,
   evaluator semantics, allowed and prohibited solution classes, training and
   deployment constraints, hardware limits, validation/confirmation policy,
   frozen-test policy, and unresolved facts.
2. A `TrainerAdapterSpec` in `trainer_adapter.yaml`. It tells Discovery how to
   inspect and invoke the trainer without constraining which techniques may be
   discovered.
3. The resolved base training configuration. The adapter identifies its path;
   `--base-config` can select an explicit input when the CLI needs one.
4. A finite `BudgetEnvelope` in `budget.yaml`, including global limits, job and
   concurrency caps, and an exploration reserve.

Execution also requires an operator-authored `automl.trial_timeout_seconds`.
This is a hard logical-attempt envelope, not a timeout independently granted
to every subprocess. Training receives the current remainder and standalone
evaluation receives only the time left after training. If `gpu_hours` or
`cpu_hours` is tracked, `hardware.accelerator_count` or `hardware.cpu_count`,
respectively, must also be explicit so the controller can reserve the
worst-case occupancy implied by that deadline. Dry-run may render the legacy
default for inspection, but execute rejects an omitted bound.

Metric direction, evaluator meaning, data split purpose, and comparison
protocol are execution-critical. The problem compiler may turn natural
language into a draft `ProblemSpec`, but it records ambiguous facts in
`unresolved_facts`; it never infers those values from metric or file names.
Dry-run can inspect an incomplete draft. Execute remains blocked while any
required fact is unresolved.

### Declared input origins

Split isolation and matching file hashes do not establish how a dataset or
checkpoint was originally constructed. `ProblemSpec.input_provenance` is an
optional, operator-authored graph of `InputArtifactProvenance` records:
`artifact_id`, SHA-256 `fingerprint`, `usage`, `subject`, `parent_ids`,
`source_split_names`, and `source_split_purposes`. It admits at most 1,024
nodes, with unique artifact IDs and fingerprints. References must resolve and
ancestry must be acyclic. A repeated byte identity must use one shared node,
not conflicting clean and contaminated aliases.

`usage` is `upstream`, `training`, `preprocessing`, `initializer`, or
`evaluation`. Training, preprocessing (including vocabularies and scalers),
and evaluation subjects must name a current dataset split. Initializers use
an explicit operator-declared identity/path; Discovery does not guess their
identity from arbitrary configuration keys. A supplied baseline checkpoint
can additionally bind `known_baseline.initializer_artifact_id` to an
`initializer` node whose subject equals its exact checkpoint path. Fingerprints
are declarations bound into the contract, not a substitute for the existing
adapter's independent byte/shape checks.

Any declared test/final-test origin propagates through every parent edge and
blocks training, preprocessing, and initializer consumers before baseline,
gates, or research. Protected evaluation-only inputs remain legal and private;
linking one into a training consumer does not remove its taint. Ordinary
non-final evaluation cannot inherit final-test ancestry either. Exact matches
to declared final split identities, locations, and SHA-256 fingerprints also
carry taint even when a node omits its source-purpose fields. No substring or
filesystem normalization is used to infer such identities. Ordinary
exploration-validation-guided research is unchanged. Known or ambiguous
test-derived construction stated in the dataset label contract, baseline
source, or explicit construction instructions is also blocked. Simple complete
prospective exclusions remain legal; unclear statements require clarification,
not a forged clean graph. The bounded prose check is not general language
understanding and cannot discover undisclosed history.

Absent or empty provenance preserves legacy canonical ProblemSpec bytes and
means **unspecified**, never verified clean. Dry-run/export do not certify
cleanliness: supplied graphs remain in the immutable operator contract and are
removed from research prompts. The problem compiler cannot author provenance;
operator declarations are validated before transport and restored exactly.
Changed ancestry changes contract identity and cannot silently resume an old
workspace. Research protocol 30 intentionally changes research/cache identity;
protocol-29 campaign evidence remains historical, not evidence for this guard.

The generic command adapter declares structured argument arrays for training,
evaluation, and one-batch smoke execution. It also declares:

- source root and revision, base config format, schema/dataclass locations,
  and source files covering model, loss, data, optimizer, scheduler,
  evaluation, and checkpointing;
- metric file or stream format and explicit structured paths for primary and
  secondary metrics, optional slice/class/difficulty mappings, strictly
  ordered learning-curve records, and measured resource fields;
- distinct metric-best and latest-progress checkpoint patterns, required
  resume state, and model/checkpoint fingerprints. Trainers that permit
  model-changing recipes also declare
  `checkpoint_policy.model_fingerprint_config_path`; the base config value at
  that path must exactly equal the adapter's `model_fingerprint`, and every
  emitted checkpoint metadata record must copy the resolved value;
- immutable config fields and dataset-fingerprint inputs;
- operator-authored `config_field_bindings` for every mutable/searchable
  configuration family, recording its generic changed surfaces, checkpoint-
  shape effect, and whether it is exposed by the trainer's public HPO schema;
- an operator-authored conservative per-run resource profile and optional
  registered extension locations. A typed plan's resource delta can only
  increase this trusted reservation floor; a phase override cannot lower it.
  Estimates are never relabelled as observed usage.

Every declared source-surface pattern must resolve to at least one regular
file at adapter construction time. A typo, stale glob, or directory-only match
therefore blocks inspection and compilation instead of silently presenting an
incomplete repository view to research roles.

Executable Discovery (including dry-run, resume and replay preflight) requires
nonempty `config_field_bindings`. An empty list is unresolved configuration-
mutation/search authority, not permission to infer fields from source or schema.
The CLI reports that blocker before provider construction or metered natural-
language problem compilation; natural input remains explicitly uncompiled.
Conservative operator-authored family bindings are supported, but each eventual
recipe/search path still passes the existing compiler checks. Source edits do
not create this authority. Research-only `ResearchEngine` APIs may still diagnose
an incomplete contract, and ordinary HPO mode is unaffected.

`public_hpo_exposed: false` limits the `config_only` implementation kind; it
does not forbid recipe-local HPO. Verified unexposed capabilities and properly
typed higher-maturity recipes may expose those bound parameters in their own
search spaces. They still need the correct maturity, unchanged operator
bindings, and source evidence proving every non-public behavioral surface.
Proposals must combine the surfaces of all fixed changes, search parameters,
and source operations. Citing a patched file alone does not cover an additional
unexposed optimizer, scheduler, or other configuration capability. Match visible
source attestations to the adapter's source-surface map; never invent citations.
Public Level 0 fields continue to use their public-schema authority.

Generated source patches must use ordinary Git-compatible unified diffs against
the exact inspected base: consistent hunk counts, exact lines and indentation,
and unchanged leading/trailing context where available. Real file boundaries do
not authorize invented context. The compiler does not use `--unidiff-zero`,
recount malformed hunks, or fix generated patches; the planner likewise cannot
rewrite the proposal's accepted operations. These prompt clarifications use
durable research protocol 8, leaving structural response schemas and existing
compiler/evidence gates unchanged. Older protocol identities cannot be silently
resumed or used to reopen a completed negative campaign.

Commands are templates rendered by the adapter, not shell strings written by
an LLM. A trainer can consequently be integrated without model-specific code
in `tao_automl.discovery`.

All investigating roles receive the adapter's `default_resource_profile` and
the same cost semantics as the independent critic and planner. Proposal
`estimated_training_cost` and `estimated_inference_cost` are total recipe
estimates; a plan's `expected_resource_changes` is a nonnegative delta combined
with the effective recipe base. Root recipes use the adapter baseline; refinements
and compositions use the same conservative combination of authoritative parent
profiles as the compiler. The critic and planner receive exact per-proposal
resource bases, and plan validation and partial-response recovery use those same
bases. Do not count inherited parent costs again in the delta. A parent base
already exceeding a constraint stays infeasible; estimates and active budgets
are not reduced or expanded to force admission. Numeric zero
is a cost claim, not a missing-value marker; only nullable fields accept unknown
values. Supported zero GPU use for CPU-only work remains valid. Adapter defaults
are planning estimates, not measured usage or proof of a modified recipe's cost.
If evidence cannot support conservative totals, return a non-executable typed
`ResearchHypothesis` with explicit resource requirements instead of fabricating
an executable proposal. No estimate grants budget or forces
critic acceptance. Changed prompt bytes change the durable research identity;
earlier negative campaigns and their charges remain unchanged.

Every proposing role also receives the explicit primary and secondary metrics,
directions, immutable evaluator contract, target, comparison protocol and
validation policy. Role-specific source filtering must not hide the objective
from a data or systems researcher. These projections are hashed into the durable
research identity; changing them requires a new campaign or an eligible explicit
protocol upgrade, not silent replay of prior role responses.

Baseline verification publishes a separate, provenance-bearing resource-scope
record without changing an existing baseline record. Supplied-checkpoint
verification covers evaluation only, not the fitting that produced the supplied
bytes. A reproduced baseline may instead contain combined fitting/evaluation
costs; those totals cannot be arbitrarily divided into phases. Unknown resource
fields are omitted from this supplemental observation, not filled with zero.
Evaluation-workload costs do not establish deployment latency. For a training-only
change with source-supported unchanged inference behavior, an explicitly scoped
unchanged inference estimate is permissible; measuring an unimplemented candidate
is not a prerequisite for proposing it. Actual candidate gates, resource preflight,
independent critique and budget admission remain mandatory. Supply separate
phase profiling records through the existing evidence inputs when available.

Command-based execution now retains the fitting and evaluation resource receipts
alongside their hashes. Research receives only fields actually observed for each
command. Local execution measures command elapsed time; it does not infer CPU/GPU
utilization or memory. A resumed command is explicitly scoped to that segment,
not the full training trajectory. A separate immutable baseline accounting record
retains prior authenticated attempt observations and conservative budget charges
without reclassifying charges as measurements, refunding them, or rewriting the
baseline. Legacy digest-only outcomes do not acquire invented phase values.

An adapter may additionally declare `resource_planning_estimates.training` and
`.evaluation`, each containing `resource_profile`, `workload`, and `basis`. These
are separately scoped operator planning estimates, not measurements, hard limits,
or execution permission. Evaluation workload cost is not per-request deployment
latency. Omit unavailable estimates; the empty mapping preserves existing adapter
serialization and fingerprints. Source-supported estimates allow a falsifiable
candidate to reach compilation and gates; already-completed candidate gradient,
reload and continuation results are not prerequisites for proposing it. Those
checks still must pass before meaningful training. New resource context and
prompt semantics change the durable research protocol; never hot-patch an active
campaign or relabel its cached research as a run of the upgraded protocol.
All proposing roles receive typed `hardware_profile` evidence, not only the
systems researcher. Invocation schemas derive allowed change surfaces from both
existing bindings and declared recipe-extension points; the transport schema
must not make an operator-authorized extension impossible to express. This does
not grant any source or configuration authority absent from the adapter.

### Sequential resource requirements and observed costs

The independent critic receives `candidate_resource_requirements`, computed by
the existing phase-combination rules from each proposal's declared costs. These
are estimates, not observations or new execution authority. Compare their total,
not each phase in isolation, against the resource contract. Hardware failures
report the declared value and limit and distinguish missing declarations from
excess requirements, so later generations need not guess the failure's meaning.

Training and standalone evaluation run sequentially within the same logical
trial deadline. When combining a proposal's total training and inference
estimates, `cpu_count` and `accelerator_count` use the maximum phase capacity,
not their sum: two successive one-CPU phases require one CPU, while a phase
requiring two CPUs still requires two. An unknown count in either phase stays
unknown; it is not replaced by zero or by the other phase's known count.
Conflicting accelerator identities are rejected.

Cumulative CPU-hours, GPU-hours and elapsed work add across the phases; peak
memory uses the maximum. Distinct retained disk requirements add because their
artifacts may coexist. This sequential proposal aggregation does **not** change
`ResourceProfile.plus`: the compiler combines the effective recipe base with
the plan's declared changes using that existing contract. Root recipes use the
adapter estimate; derived recipes use the conservative combined parent profiles
described above. In particular,
additional CPU/accelerator capacity and time costs are additive there; peak
memory and checkpoint bytes use maxima. Do not substitute proposal totals for
incremental implementation changes or count the baseline twice.

Keep `default_resource_profile` separate from hard limits. It is a conservative
baseline planning estimate, preferably supported by current source-bound
measurements and explicit margins. It is not the maximum time or memory a
command is allowed to consume. For example, a ten-second baseline estimate
plus a positive implementation time delta necessarily exceeds a ten-second
per-run constraint, even if the unchanged baseline actually takes much less
time. Replacing the estimate with a justified measured-baseline-plus-margin
profile leaves room for honest positive deltas; it does not relax the hard
limit, authorize extra work or guarantee that a new recipe will fit. Keep
operational ceilings in the problem, budget and execution controls, and
document any profiling assumptions instead of inventing a scaling law for
arbitrary configuration changes.

Resource evidence must state what was actually observed:

- Separate a completed training invocation from selected-epoch or inner-loop
  counters. For resume, distinguish the current invocation from accumulated
  prior work. Missing completion telemetry is not a successful zero-cost run.
- Separate standalone evaluator cost from loaded-model prediction cost.
  A measured mean prediction latency that excludes loading and metric
  computation is not an end-to-end latency guarantee. State whether memory
  is process-lifetime high-water RSS, model-only memory or an allocation limit.
- Distinguish the selected deployment checkpoint from all retained training
  checkpoints, metadata and transient atomic-write files. A per-file size
  limit does not bound file-count growth or total directory usage.
- Do not equate process CPU time, allocated CPU capacity multiplied by elapsed
  time, and a conservative reservation. Direct-child `wait4` CPU/RSS values
  need not cover nested descendants or reapers; retain an unknown whole-tree
  total when the collection boundary does not establish it. Controller and
  supervisor overhead also require their own declared accounting scope.

Preserve the raw observations and their source, configuration, dataset and
phase provenance. Derived estimates and corrected scope descriptions should
retain those originals rather than relabel them as new measurements. Changes
to an evaluator or its protected telemetry helpers require the corresponding
new source/evaluator identity; they must not silently alter an existing run.
The normal compiler, critic, feasibility and budget checks still apply.

The command bridge measures `ResourceProfile.checkpoint_bytes` from the exact
selected checkpoint path used for evaluation/export, including metadata if that
path is a directory. A retained latest-progress checkpoint is not added to the
deployment-size cap. `execution_evidence.controller_checkpoint_size_scope`
separately records the sum of distinct reported checkpoint-role path sizes;
that logical sum is not whole-output or physical disk usage. The runner's
authenticated `disk_bytes` observation remains independent. Missing selection
does not establish a zero-size deployable checkpoint. Existing immutable
outcomes from older source revisions keep their original measurements and are
not rewritten or silently relabelled with the new scope marker.

### Atomic latest-checkpoint selection

An operator may supply a known baseline checkpoint without already knowing its
metric values. Keep `known_baseline.metrics` empty in that case: Discovery must
run the declared baseline evaluator and obtain the required metrics before
research or selection. It does not invent an initial score. A metrics-only
baseline still requires the primary metric; all split, evaluator, compatibility
and input-provenance requirements remain unchanged.

For SLURM, a supplied checkpoint outside scoped workspace artifacts must also
be explicitly authorized by the operator in `shared_filesystem_paths`. Prefer
the exact checkpoint file or directory, not a broad project root. A read-only
container mount alone is not authorization for a worker projection. Provider
construction (including dry-run) rejects a missing declaration before any GPU
feasibility job is submitted; checkpoint bytes are checked at execution time.

By default each checkpoint role must resolve to at most one artifact. Retained
history must not be treated as several equally authoritative latest checkpoints.
A command adapter can opt into `checkpoint_policy.latest_pointer_filename`, a
literal output-relative JSON filename. Publish a complete immutable checkpoint
generation first, then atomically replace this regular file with an object such
as `{"relative_path": ".progress/step-000000320"}`. The target must match a
declared `latest_patterns` entry. Only that target is returned as latest progress;
other matching generations remain retained but are not selected. This works for
files or checkpoint directories without relying on timestamps or framework names.

An absent pointer is allowed only before any matching progress artifact exists.
Malformed, changed, oversized, aliased, escaping or dangling pointers fail
closed. Other pointer fields do not attest checkpoint contents; normal content
hashing, model compatibility and full-state resume checks still apply. Existing
adapters without this option retain the strict multiple-match rejection.

### Optional selected-training metadata for fresh confirmation

An operator can declare `checkpoint_policy.selected_training_metadata_fields`,
for example `["global_step"]`, together with `metadata_filename` and directory
patterns for **both** metric-best and latest-progress checkpoints. The named JSON
file must be inside each recursively content-authenticated checkpoint directory.
The controller reads only an authenticated completed full-HPO winner, or the
successfully observed baseline checkpoint pair, before confirmation. It verifies
the exact stored result, completed-stage hash, recipe/config/problem identity,
and both checkpoint identities. Missing baseline metadata is unresolved; the
controller never estimates update counts from epochs or neighboring files.
This opt-in currently requires checkpoint directories inside the corresponding
controller baseline/HPO output workspace, not loose external checkpoint sidecars.

The training command template consumes `--selected-training-context={selected_training_context}`
(or an equivalent inline option). Outside opted-in confirmation the placeholder
is empty; the inline form avoids an invalid empty argv token. Confirmation gets
the path to a minimal read-only JSON manifest containing origin-record hashes,
recipe/config/problem bindings, distinct best/latest content hashes, and only
the declared finite scalar metadata. Private checkpoint paths, model bytes,
store contents, and control-plane keys are not mounted through this channel.
Test/held-out measurements, credentials, paths, and authority-like fields are
rejected, including tainted unselected metadata. The manifest fingerprint is in
the phase/cache identity before dispatch; its exact bytes and read-only state
are checked on replay and after runner calls. A completed receipt cannot repair
a missing or changed manifest.

An opted-in confirmation evaluation command may consume the same placeholder.
Its sandbox mounts that same manifest read-only alongside its own confirmation
checkpoint, never the prior baseline/full-HPO checkpoint paths. Training must
still declare the placeholder. This optional evaluation consumption does not
enable the channel for final evaluation, where the placeholder remains empty.

This is data passed by the existing protected controller, **not** an execution
grant or resumable input checkpoint: fresh confirmation still requires
`checkpoint=None` and uses the ordinary sandbox, budget and phase boundaries.
A consumer must validate its own counter semantics (for example, a positive
integer optimizer-update count), selected-versus-progress policy, and explicitly
approved split/seed/fold contract. A metadata value is not proof of native tensor
state, actual update count, or full-state resume. No native runtime integration,
fold policy, or permission token is supplied by this generic handoff.

An operator may additionally declare `checkpoint_policy.confirmation_selected_patterns`
for **terminal fixed-duration confirmation only**. These patterns must be
distinct from best/latest, and the selected metadata whitelist must include
`global_step`. Exploration, baseline verification and HPO still require the
original metric-best/latest pair. Confirmation instead requires exactly one
directory with role `confirmation_selected`, selection method
`fixed_selected_update`, the original selected context/configuration hashes,
the exact selected positive update count, and the current confirmation seed.
It must report validation disabled, completed selected-duration training,
`metric_best_score: null`, and `full_state_resume_proven: false`. Other declared
selected metadata (apart from the reseeded training seed) must remain identical.
There is no metric-best fallback or adoption/resume of a partial terminal save.
Completed authenticated confirmation can replay without work; its signed receipt
contains only the terminal role and no fabricated latest-progress artifact.

By default final evaluation/export continues to use the full-HPO metric-best
checkpoint. The optional `checkpoint_policy.confirmation_final_seed` changes
this prospectively: it must be an exact member of `ValidationPolicy.finalist_seeds`
and currently requires one explicit confirmation split (not generated folds).
Confirmation must be enabled. The controller selects that seed's successful,
authenticated terminal artifact without searching for a best seed; a missing,
failed or changed result is an error, not a fallback. The seal and recipe export
bind its role, seed, originating selected context, confirmation result, complete
directory identity and recipe. The existing `checkpoint_best` outcome field is
the selected-artifact transport slot; its name does not relabel this terminal
artifact metric-best. Final authority remains the unchanged post-seal controller
capability. These generic controls are not a native tensor, parity or resume proof.

The empty default is omitted from nested canonical serialization, and neither
new kwargs nor context identity fields are added for opt-out callbacks. Existing
default recipe/cache identities remain unchanged by this metadata opt-in;
an opted-in operator adapter has a different immutable adapter/run identity and
requires a context-capable phase evaluator. An LLM proposal cannot enable it.

Research protocol 11 separately distinguishes generated response fields from
normalized input records. New proposal/file output hashes remain empty in the
response contract; the trusted decoder verifies or computes the hashes present
in the critic's candidate inputs and the planner's accepted inputs. An input
hash is not a scientific claim or model self-approval. The critic must assess
science, provenance, operations and constraints independently, without rejecting
a record merely for having its authenticated identity. No critic decision is
rewritten or automatically accepted. This prompt change has a new durable
research identity; old completed campaigns and their rejections stay unchanged.
For a bounded initial wave, deterministically valid, deduplicated candidates are
first arranged in fair role-round-robin order. Scarce critique slots retain the
first candidate and then prefer a candidate introducing an unrepresented
top-level declared surface, with stable fair-order ties. Extra surface tags do
not earn extra priority. This breadth heuristic is not evidence of support or
acceptance: every selected candidate still needs independent critique, source
authority, compilation, feasibility gates and budget. Overflow candidates remain
explicitly rejected in the ledger. Later evidence-driven allocation is unchanged.
Since research protocol 64 a candidate of a declared kind that no selected
candidate has is preferred before an unrepresented surface; see
[exploration.md](exploration.md).

Research protocol 12 clarifies integer search bounds and independent user limits.
Finite whole-number bounds such as `12` and `12.0` are both integral; booleans,
fractions and non-finite values are invalid. The schema rejects fractional
integer bounds before downstream HPO can truncate them. The training-limit gate
converts an authenticated whole-number upper bound only for comparison: a valid
integer range can still exceed the user's epoch or step cap. Existing numeric
serialization, structural response schemas and valid proposal hashes are not
normalized or rewritten. Prompt guidance changes the durable research identity;
old completed gates/campaigns remain immutable and cross-protocol resume still
requires the existing explicit upgrade policy.
The same prompt distinguishes fixed full-horizon configuration changes from
searching an adapter-declared fidelity path. Single-fidelity optimizers keep
that path fixed; a fidelity search requires established compatible promotion
and checkpoint-resume support. Integer validity and a satisfied user cap do not
grant optimizer admission or prove that a run is sufficiently faithful. The
existing HPO admission and fidelity policies are unchanged.

Research protocol 13 also exposes a typed, controller-derived
`optimization_policy` in every scoped research request. It records the configured
micro/full optimizer policy, full-only optimizer race, exact evaluator-declared
fidelity path, training-budget paths and per-phase trial caps. Automatic choices
remain explicitly recipe-dependent and unresolved. Every proposing role sees
the adapter's training-budget path map, not merely a generic fidelity warning.

Checkpoint declarations are distinguished from the baseline's authenticated
completed checkpoint-gate contract. The latter is reported as verified only
when save/reload and full resume are declared and its exact stage/report agree;
it proves neither a modified recipe's checkpoint compatibility nor promotion
admission. Missing facts establish no support. This context is an internal
trusted projection, not a standalone capability or provider-authored permission.
Existing HPO admission, resource accounting and faithful-run gates remain
authoritative; a full-HPO race does not authorize micro-HPO fidelity search.

The projection is bound into the canonical research-stage identity and exact
provider prompt/cache fingerprint. Scoped policy is cleared on every exit,
including exceptions. Protocol 13 changes research context semantics, not the
response schemas; ordinary resume refuses prior protocol identities rather than
silently upgrading their cached outputs or rewriting earlier campaign outcomes.

Research protocol 14 additionally compares critic-accepted, pure-configuration
proposals by their typed behavior before implementation planning. Rewording the
hypothesis or choosing a contained range/logarithmic sampling prior does not
make a distinct mechanism when all changed parameter paths and operational
effects are identical. A later-generation refinement remains admissible when it
explicitly explains the difference and cites new evidence. Every deterministic
rejection remains in the hypothesis ledger, separate from the critic's verdict.

This conservative check does not claim general semantic equivalence: source or
dependency changes, compositions, conditional parameters, structured mutations,
different surfaces/contracts, partial range overlap and unproved supports still
require scientific critique. It runs after critique so a rejected broad proposal
cannot suppress a valid narrower variant. Ordinary resume rejects earlier
research-protocol identities; existing cached generations are never rewritten.

With baseline verification enabled, the unchanged baseline first passes the
same budgeted feasibility pipeline as recipes, including checkpoint save and
reload, full-state resume with forward progress, and authenticated evaluator
parity. This also applies when a baseline checkpoint was supplied. Baseline
metric verification and research start only after those gates pass. Baseline
reports and their attestation are stored separately from discovered proposals
and recipes; proposal-only schema and scientific-support checks are explicitly
not applicable. Dry-run includes this additional static/smoke work.

Older workspaces whose baseline was accepted without this attestation cannot
resume under the stronger protocol. Use a fresh workspace; a sealed historical
run is rejected without being rewritten or retrospectively certified.


## Stable numeric budget contracts

Directly constructed BudgetEnvelope objects normalize a finite numeric exploration
reserve fraction to float after validation, matching JSON/from_dict construction.
Thus 0 and 0.0 (likewise 1 and 1.0) have the same immutable ProblemSpec fingerprint
and survive a genuine DiscoveryStore put/get/idempotent-put round trip.

Fractions reject booleans, nonnumeric, nonfinite and out-of-range values. Job and
concurrency caps require positive integers, excluding booleans and floats, with
concurrency no larger than the job cap. Limits are not increased or inferred.
Previously valid float/JSON contracts retain their identity.

This does not migrate or rewrite old stores, budgets, allocations, source pins or
audit history. A previously inconsistent integer-fraction record must not be
silently relabeled to the new fingerprint. No active campaign is modified.

## Concrete research proposals

Discovery's local vagueness check uses schema-validated operations to identify
concrete implementation surfaces: configuration mutations, typed searches,
source patches, new files, dependency changes, and parent recipe IDs for a
composition. Falsifiable prose need not contain a digit or a particular English
word to repeat the surface already named by those operations.

Descriptive file lists, surface labels, or parent names outside a composition
do not replace an operation. Populating an operation also does not bypass the
existing boilerplate and minimum-detail checks. The schema, recipe-specific
search requirement, cited-evidence/source-provenance checks, duplicate policy,
independent critic, planner validation, and compiler/adapter authority remain
in force. A named target is not proof that it exists, is authorized, or improves
the metric. Those decisions belong to the existing downstream checks and actual
experiments, not this lexical screen.

Research protocol16 identifies this change in admissibility. Existing durable
protocol15 runs are not silently rescored or resumed as protocol16; ordinary
protocol identity and explicit upgrade checks continue to apply. No response
schema, role prompt, evidence visibility policy, or training gate changes.

## Explicit phase-controlled remote inputs

This opt-in contract separates operator-declared remote byte inventories from
observed runtime admission. It does not infer an input's scientific role from
its filename, waive query/label overlap, or treat controller filesystem state as
evidence of a remote file. Legacy adapter JSON and hashes omit both empty new
fields; version-one namespace declarations remain unchanged.

`TrainerAdapterSpec.remote_dataset_inputs` provides exact `RemoteInputManifest`
records for named splits whose existing `dataset_fingerprint_inputs` entry is
empty. Each record declares canonical physical and logical roots, regular-file
hashes and sizes, and explicit finite capacities. The split fingerprint hashes
that declaration, not an observation. SDK staging must subsequently enumerate
the complete remote directory, refuse extra/missing/aliased/nonregular or changed
files, and bind its actual receipt to the job, recipe, image and namespace before
execution. Single-file inputs retain the same exact-byte requirement.
Commands containing a remote-existing directory additionally require the SDK's
`bounded-remote-existing-directories-v1` capability before staging or submission.
The original SDK `d12d74c` does not implement this directory admission; a validated
successor is required. Merely generating a directory-shaped request is not an
execution proof. File-only and same-path routes keep their existing requirements.

`shared_reference_inputs` is an explicit operator declaration of **unlabeled
reference** bytes and the exact evaluation split names that may use them. It is
not a classification algorithm or permission to relabel annotated records.
One reference may serve several evaluations; controlled split inputs may not
overlap one another or a reference, physically or logically. A version-two
remote namespace must reproduce every adapter manifest exactly, independently
of its global runtime roots. Provider options must select actual SDK staging.

| Trusted core route | Controlled inputs | New shared references |
| --- | --- | --- |
| Ordinary baseline/micro/full training | Existing train + exploration policy | None |
| Confirmation training | Existing train-only policy | None |
| Standalone exploration evaluation | Its named split | Only explicitly named references |
| Standalone confirmation evaluation | Its named split | Only explicitly named references |
| Final evaluation | Existing sealed final authorization remains required | Only explicitly named references |
| Source/static/partition preparation | Existing route-specific policy | None |

The controller supplies the standalone evaluation selector, not generated
commands or runtime metadata. Local execution, generated local fold overrides,
global mounts, and unbound namespaces cannot admit these remote manifests. The
normal source/config isolation and runtime worker still authenticate their
original domains. Full operator inventories are omitted from research prompt
and pre-final selection projections; final remote paths remain redaction tokens.
Adapter, namespace, runtime control, stage request and existing run/cache/resume
identities all bind the declaration. Changing role, phase, bytes or capacity is
a new identity, never an update to a prior admission receipt.

The child runtime control uses an explicit version-two projection: complete
controlled manifests and all physical external-source metadata stay parent-only.
The control retains an opaque full-namespace identity and an independently
authenticated image/runtime projection digest. Only actually mounted logical
file proofs are disclosed. The parent reconstructs this exact projection before
staging; the source-pinned worker verifies its digest and rejects injected full
inventories. A second external alias to a controlled physical source is refused,
even if its logical name is outside the controlled root.

### Limits

This feature does not make embedded training-time validation a protected
standalone evaluator. A trainer that consumes a full annotated metadata table
to construct its gallery still needs an independently justified separation of
query/label artifacts from genuinely unlabeled reference bytes, or a separately
protected evaluator contract. Calling that annotated table an unlabeled gallery
would be false. Filtering it may change the original ground truth or gallery and
is not authorized by this feature. It also creates no final-test policy, metric
evidence, job/GPU reservation, measured runtime closure, or workload result.

## Explicit exploration validation during a fit

`TrainerAdapterSpec.training_validation_inputs` is an opt-in tuple of
`TrainingValidationInput` records. The empty default is omitted from serialized
adapters, preserving previous adapter hashes and training behavior. This adds no
new split purpose and does not reclassify query labels or ground truth as
unlabeled data.

Each record names an existing `SharedReferenceInput.reference_id`, distinct
`exploration_split_names`, the SHA-256 of the complete immutable `EvaluatorSpec`
(`canonical_hash(problem.evaluator)`), and the literal intent
`fit_with_exploration_validation`. The referenced gallery remains explicitly
unlabeled, separately manifested, and disjoint from every controlled query/label
input. Source/target alias, ancestor, capacity and global-runtime-mount checks
remain unchanged. Annotated gallery metadata is not an unlabeled reference.

The boundary requires an executable immutable `ProblemSpec`: every selected
split must be both named in its exploration policy and labelled
`EXPLORATION_VALIDATION`, and the evaluator digest must match. Dataset-only
construction cannot admit this capability. Adapter and problem identities bind
the policy into compilation, provider preparation, durable state, cache and
resume. Enabling or changing it is a new identity, not a resume-time waiver.

Only an explicit controller-side `fit_with_exploration_validation=True`
invocation activates the capability. Ordinary HPO/baseline fits and the trusted
feasibility smoke harness set it when the adapter opted in. The fit must expose
training plus all exploration splits named by its capabilities, with no other
splits. Those opted-in callers restrict fit inputs to that selected union even
if standalone evaluation names more exploration splits; without the capability
their previous exploration inputs are unchanged. All references are authenticated through the existing exact remote
namespace and staging inventories. A command-line phase name or similarly named
environment variable is not permission. Arbitrary, focused-test and resolver
commands do not receive this fit intent.

| Invocation | Labelled inputs | Gallery |
| --- | --- | --- |
| Explicit ordinary/smoke fit with the typed capability | Training + declared exploration validation | Referenced immutable gallery |
| Default fit or train-only command | Existing split permissions | No additional gallery |
| Existing fixed-duration confirmation fit | Existing training-only/fold contract | No additional gallery |
| Standalone exploration/confirmation evaluation | Exactly its evaluation split | Existing separately declared evaluation reference |

Confirmation remains governed by its selected training context and fixed-horizon
terminal checkpoint policy. This feature neither enables early stopping nor
changes `confirmation_selected` into a metric-best checkpoint. A future fitter
that needs exploration validation during confirmation must explicitly compose
that permission while retaining its independently declared selection policy;
the current confirmation caller does not silently inherit it.

The child-readable runtime control carries only the actual selected logical
read-only files and an opaque complete namespace identity. Other-phase physical
paths, filenames, hashes and manifests remain withheld. Research/store context
projections omit the operator training-validation policy, while durable adapter
identity retains it. The sandbox audit manifest records the activated fit
intent, exploration names and exact typed policy.

For this opt-in, compilation and trial admission also reject known withheld
input paths, complete remote manifest identities and remote file hashes in
nested configuration values or fit argv/environment. Existing compiler final
path redaction remains valid; it is not restored for fitting. An adapter whose
shared base configuration exposes confirmation or unselected input identities
must prepare phase-only controls before opting in. This is a declared-identity
check, not a claim to discover arbitrary encoded secrets or inspect every
operator-authored helper's semantics.

This is generic input admission, not evaluator or model parity evidence. A
native integration must still preserve the original validation hook timing,
checkpoint selection and metric semantics, and prove its separated query/label
and full-gallery loaders. It cannot use this capability to mount a full
annotated validation corpus or confirmation/test labels into training.

## Source-relative research evidence

Built-in repository evidence and automatic trainer configuration/schema evidence
use `trainer-source://<identity>/<relative-path>` display coordinates. The
identity hashes the exact declared source root, revision, and location protocol.
Typed repository fields in the research problem/adapter view use the same
projection. Absolute base-configuration coordinates are projected only when
lexically confined to that declared source root.

This separates an authenticated checkout coordinate from evidence content. For
example, unrelated ancestor components `checkpoint-build/test-work` must not
turn ordinary trainer documentation into a measured test artifact. The exact
root remains in the durable ProblemSpec, adapter, and source attestation; source
admission recomputes the display identity and authenticates the original file
bytes, relative path, revision, adapter fingerprint, and current source tree.
Legacy absolute source locations remain admissible under those same checks.

The projection grants no provenance or leakage exemption. Arbitrary provider
locations, user metadata, dataset paths, and external configuration paths are
not rewritten. The generic evidence firewall and transitive taint rules are
unchanged. Relative test/checkpoint paths, explicit holdout roots, measured
content, and declared final-only aliases remain rejected or fully redacted.
Relative names are checked before URI encoding. Ambiguous roots with explicit
measurement semantics within one component remain conservative refusals.

This is a display/identity correction, not a claim that a filesystem path proves
scientific provenance. It does not authorize final-data access, new source
surfaces, runtime work, or benchmark promotion. Existing source display
quarantines must still be recomputed from authenticated raw bytes.

Research protocol **29** binds the changed prompt, context-reference, and
repository-provider identities. Earlier durable research requests cannot resume
under the new protocol. The compiler and native runtime contracts are unchanged.

## Prospective experimental wording in evidence

Screening evidence must not contain final-test metrics, data, labels, or caller-declared holdout material. A proposed experiment is not itself a test-set scope: sentences beginning “Test a …”, “Test an …”, or “Test whether …”, and the phrase “motivates this test but …”, can describe future training investigations.

The evidence filter disambiguates only these narrow grammatical uses of the word `test` for its last-resort co-occurrence heuristic. The stored text, hashes, citations, and caller metadata remain unchanged. Strong holdout markers and scoped measured scalars are checked on the complete original text first. Other test occurrences, explicit split/data markers, structured numeric results, caller holdout flags, and tainted ancestors retain their existing rejection paths. There is no record-kind exemption.

Sentence-initial comparative imperatives such as “Test faster updates” also
describe a prospective experiment only within a bounded clause: the object must
be updates, steps, or iterations; metric/data/final-scope terms, paths, quoted
payloads, and non-coordinate numbers keep ordinary conservative screening.
Integer protocol coordinates such as `40-update` do not imply a measured result.
This classification does not exempt a finding or its later sentences from the
unchanged original-text guards, and it never rewrites stored evidence.

The existing recorded-provider regressions exercise the original wording rule
through current-finding and later-generation prior-proposal resolution. They do
not by themselves verify the newer comparative rule or scientific performance.
Verify that extension against actual frozen research records and mixed-scope
negative inputs before using it in a fresh campaign.

Research protocol 23 introduced the original wording rule; protocol 35 adds the
comparative-action distinction. The protocol fingerprint participates in durable
research and controller identities; an older run cannot silently reuse changed
admission semantics. Existing runs and evidence are not migrated or rewritten.
