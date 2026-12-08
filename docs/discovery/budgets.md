# Budgets, resources and concurrency

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for budgets, resources and concurrency.

## Hierarchical budgets and termination

For staged SLURM execution, the optional backend setting
`resource_observation_protocol: same-job-terminal-artifact-observations-v1`
forwards measured accelerator identity from the validated same-job worker
attestation and terminal artifact storage from the validated stage/collection
inventories. These observations carry provenance through the existing trial
aggregator and selection gates; hardware requirements are not filled from the
requested resource shape.

Here `disk_bytes` is the logical size of staged input projections plus terminal
output/attestation files and their controller-collected copies. It excludes the
shared runtime image, controller-original inputs, transport metadata, filesystem
overhead and unobserved transient files. It is **not** a measured transient disk
peak, a filesystem quota or a whole-project storage limit. This explicit
prospective protocol changes backend identity; omission preserves earlier
behavior. Storage-critical deployments that require a hard peak/quota guarantee
need an appropriately enforced storage backend, not this terminal inventory.
GPU/CPU-hour accounting and all configured resource limits are unchanged.

An unsuccessful recipe-local selection now retains the exact resource/metric
eligibility reasons. Missing measured GPU identity or disk provenance must not
be misreported as a weak scientific mechanism or fixed by removing a constraint.

The durable budget manager accounts separately for context construction, LLM
research, static checks, smoke tests, micro-HPO, compositions, full HPO,
confirmation, and final evaluation. Each allocation moves through proposed,
reserved, submitted, pending, running, completed/failed/cancelled, consumed,
and released states. Total reservations plus consumption never exceed the
user-approved global dimensions, job cap, or concurrency cap.

Optional category sub-envelopes are part of that same approved budget. A
category path covers all of its descendants, so the following `micro_hpo`
limit also covers paths such as `micro_hpo/recipe-...`:

```yaml
global_compute_budget:
  limits:
    - {name: gpu_hours, limit: 100.0, unit: GPU-hour}
    - {name: llm_calls, limit: 100.0, unit: call}
  max_jobs: 200
  max_concurrency: 8
  category_limits:
    llm_research: {llm_calls: 30}
    micro_hpo: {gpu_hours: 35.0}
    full_hpo: {gpu_hours: 50.0}
```

Every category dimension must already exist in `limits`, and a category cap
cannot exceed its corresponding global cap. These sub-envelopes are included
in dry-run output and the immutable budget identity; changing or removing one
cannot silently widen a resumed run.

Every physical trainer launch requires a positive reservation in at least one
execution-time dimension (`gpu_hours`, `cpu_hours`, or `wall_time_seconds`).
For trainer-backed phases, that reservation is lower-bounded by every possible
train/evaluate scheduler command's time limit plus the attested cancellation
tail, multiplied by the declared accelerator or CPU count; an optimistic
adapter profile or phase estimate cannot reduce it.
Runtime feasibility reservations likewise use the gate-command timeout plus
the operator-authored scheduler termination bound, times the worst-case
smoke/parser command count and declared hardware. Configured
formatting, static-analysis, focused-test, and dependency-check commands reserve
their independent timeout bounds in tracked wall/CPU dimensions. When those
commands use the SLURM execution boundary, they also reserve every physical
scheduler submission and its accelerator-bearing allocation. Authenticated
scheduler resource receipts flow into gate settlement; missing receipt fields
retain the hard reservation and measured overruns close the run.
When static and runtime feasibility both submit scheduler jobs, their complete
resource and job envelopes are reserved up front, but only one phase is marked
running at a time. Static results and receipt identities are persisted and
settled before smoke is activated, so serial gates work with
`max_concurrency: 1` without weakening the cap. Custom `FeasibilityGateRunner`
overrides used on this path must forward the optional `on_static_complete`
callback at the static/runtime boundary. A callback error prevents runtime work.
After restart, retry authorization is bound to the exact scheduler request and
resource-receipt hashes. Usage is summed over every command sharing the logical
attempt—including a completed training command followed by a timed-out
evaluation command. A digest mismatch preserves the live allocation; aggregate
usage above the reservation creates a durable budget-breach record and
permanently closes the run before another submission.
For a partially completed gate wave, already-settled static work is excluded
only by joining its durable phase record to the exact authenticated request
and receipt hashes in that complete census; anonymous cost subtraction is not
accepted. Missing or changed static receipts fail closed.
For an operator-enabled trusted feasibility route, sandbox audit and remote
worker-control filenames include the full authenticated preparation identity
(command, source/configuration, namespace, logical attempt, and its original
deadline). An identical attempt reuses its exact bytes; changed controls or
audit records are refused, not overwritten. A new authorized retry receives
separate control records while preserving every earlier attempt and budget
charge. Explicit local trusted preparations use the same immutable audit rule,
with their distinct local record identity and no remote worker control.
Local commands without this preparation and remote commands without this route
retain their existing naming behavior. This execution-coordinate rule does not change the
research protocol or turn a completed failed feasibility report into permission
to rerun: normal controller lease, immutable-input, and budget rules still apply.
Measured fields carry per-field provenance. When a successful or failed
trainer omits a tracked field, settlement retains the conservative reservation
for that field; a zero-valued schema default never releases unobserved compute.
Measured overruns are retained as breach evidence and close the run to new
work. Dry-run reports the approved global limits as the true fail-closed
maximum and reports the adapter base-profile calculation separately as a
scenario, since future recipe deltas are unknown before research and gates.

LLM generations reserve the maximum possible typed role-call count multiplied
by the configured response-attempt ceiling before the first request. On
settlement they consume the exact prompt-audit count, including invalid/error
responses, and release unused capacity. The built-in LLM provider makes exactly
one physical API attempt per audit record; client-internal transport retries are
disabled. Before transport, a durable controller-owned issued-attempt receipt
binds the role, allocation, and conservative token ceiling. If a wave stops
partway through, known usage is settled exactly, an issued attempt with missing
usage retains its own ceiling, and provably unissued roles release their
reservations. Legacy ambiguous audits retain the conservative whole-wave bound.
Restart uses the same receipts and does not reissue completed roles.
Proposal IDs supplied by independent roles may collide. Ambiguous selected IDs
remain rejected; after critique and planning, Discovery restores differing
coalesced negative proposals and assigns deterministic ledger-only IDs where
needed. Accepted proposal, critic, and plan IDs are not rewritten. Original
responses remain in the audit/cache, while optional generation-level origin
receipts bind each role, request, and proposal slot to its original ID/content
hash and final ledger ID. Exact repeated rejection outcomes may share a ledger
row but retain every origin. Rejected semantic duplicates are retained without
fabricated scientific differences and are not promoted as new hypotheses.
The phase token estimate is an initial wave reservation, not an additional
hard cap. If a later role's exact transport bound needs more space, the
controller may reserve only consumed tokens plus that next request's bound,
subject to the unchanged global, category, and exploration-reserve limits.
It persists the increase before creating an issued-attempt receipt or calling
the provider. A refused increase sends no request and consumes no additional
tokens; interruption between reservation and issuance releases that unused
capacity on restart. No operator envelope or scientific replay identity is
changed by this operational adjustment.
This adjustment covers controller-managed research generations, including
result analysis, composition/refinement synthesis, independent critique, and
implementation planning. Standalone research scopes, pre-controller natural
problem compilation, and inner-HPO brain budgets retain their existing fixed
reservation policies.
Each investigator receives a bounded share of the configured proposal count
(at least one); the final generation cap is enforced independently. All
proposing roles see operator-defined config bindings and source surfaces so
they can express valid edits without being given a technique list.
Live providers default to one additional
`research.llm_schema_validation_retries` attempt when JSON decoding, local
typed-schema validation, the critic's candidate/ledger coverage and reference
contract, or the typed planner's proposal-bound contract rejects a response.
The planner receives the adapter's baseline resource profile,
proposal totals, and exact resource-combination semantics. The additional attempt repeats the
exact request, receives a distinct durable attempt ID, is independently
preauthorized and audited, and never coerces or fills the rejected response.
Provider, leakage, cache-authentication, and budget-authority failures are not
retried. Set the value to `0`, `1`, or `2`; recorded traces default to `0` so
offline replay remains byte-for-byte deterministic unless explicitly authored
with repeated request-bound responses.

After planner attempts are exhausted, a safe typed final response is checked
plan by plan against the unchanged accepted proposals. Independently valid
plans can proceed; missing, duplicate, broadened, or resource-inconsistent plans
become explicit rejected proposals with exact diagnostics. No code, search
space, cost, or metric is repaired, and valid subsets are never combined across
attempts. The rejected whole response remains an authenticated structural
archive, not a validated replay-cache entry. Restart can reconstruct the final
rejection from its issued-attempt/audit/archive chain without another paid call.
Schema, transport, security, cache-authentication, and budget failures outside
this safe typed planner boundary retain their fail-closed behavior. Introduced
in durable research protocol 7, this boundary is retained by subsequent prompt
protocols; it does not authorize reopening a completed negative campaign or
silently replaying an older prompt protocol.

Live research defaults to provider-guided `json_schema` output and streamed
collection with a hard 131,072-byte response ceiling. Typed strings and arrays
also carry finite schema bounds, and the decoded object is independently
checked for aggregate size, nesting, container size, and string length before
schema validation. The provider-facing copy uses a portable structural
profile: `maxLength` and `maxItems`, which some OpenAPI-backed compatible
gateways reject, remain in the local typed contract but are omitted from the
transported copy. The hard byte ceiling plus post-decode envelope checks still
enforce both limits, and fail-closed token accounting includes the exact
portable schema sent over the wire. A provider response stopped by its token
limit, a missing delimiter, an unterminated string, or trailing prose is
rejected; normalization is limited to an exact Markdown fence or complete JSON
with trailing commas.
There is no automatic transport retry or silent downgrade after an endpoint
rejects the submitted schema. An operator integrating a legacy endpoint may
explicitly select
`research.llm_structured_output_mode: json_object`; this choice remains in the
prompt audit metadata. `research.llm_max_response_bytes` may lower, but never
raise, the hard ceiling, and `research.llm_stream_responses` controls streamed
collection for an endpoint known to support it.

Sampling is also explicit: `research.llm_temperature: null` omits the
`temperature` request key, rather than sending JSON null. The equivalent
environment values are `AUTOML_LLM_TEMPERATURE=none` or `null`
(case-insensitive). An explicit config value takes precedence over the
environment. The existing default remains `0.7`; numeric values, including
`0.0`, are retained and must be finite in `[0, 2]`. A per-call numeric override
still applies; the Python call argument `None` continues to use the configured
value. Exact emitted kwargs determine the request token bound. No model-name
catalog, automatic parameter removal, or retry is introduced. Some providers
require unsupported sampling parameters to be omitted; see the
[official OpenAI parameter guidance](https://developers.openai.com/api/docs/guides/latest-model#update-api-and-model-parameters).
Null and numeric sampling settings have distinct provider fingerprints, so
changing this setting cannot silently resume an existing campaign or reuse a
stale research response.

Dominated families can release unsubmitted allocations, promising families can
receive more, and an exploration reserve remains protected until discovery
screening ends. On local-controller restart, incomplete reservations are
conservatively charged as failed before a separately charged retry. An external
scheduler evaluator or gate runner must reconcile its own live job state before
resuming; live logical attempts are adopted, while authenticated timeout or
preemption evidence consumes the prior reservation before a new attempt is
authorized.

The loop stops only on a persisted configured condition: confirmed target,
exhausted budget, maximum generations, no materially distinct valid idea,
plateau, or universal constraint failure. The exact termination reason is part
of the run record.

Zero accepted proposals alone do not establish exhaustion. A novel rejected or
unexamined overflow hypothesis, or an explicitly evidence-driven difference
from a prior attempt, can justify another generation under the unchanged
generation, budget and plateau bounds. The analyst receives the negative
packet; no rejected proposal is automatically accepted or rerun. Empty and
repeated-only waves still stop. Restart applies the same earlier-generation
comparison, and completed historical terminations are never reopened.

Research protocol 9 contains deterministic proposal-local lineage failures.
A structurally valid response can still contain an invalid idea: for example,
a refinement without exactly one authorized parent, or a composition with
inconsistent inherited behavior. Retain that unchanged proposal and its exact
rejection reason rather than aborting the entire research wave. Other bounded
categories continue; only eligible survivors reach the independent critic and
planner. Never supply missing parents, repair source operations, or silently
change the requested mechanism. Preserve every original occurrence and its
identity before deduplication, including duplicate labels in a rejected batch.

This is not a general exception fallback. Response-level role, size, safety,
visible-evidence, finding/provenance and cache checks remain fail-closed, as do
provider and budget failures. The cache retains the exact validated response
envelope, including scientifically rejected ideas; proposal-local rejections
are deterministically recomputed on exact-request replay. No edited envelope
replaces the original and replay does not make another paid call. The durable
protocol version changes because failure-containment behavior changes, even
though scientific prompt templates and structural schemas do not. Do not reopen
completed old campaigns or silently reinterpret their cached calls under protocol 9.

Plateau detection persists an authenticated nondominated objective-vector
history, including secondary metrics and constrained metrics. Configure
`plateau_metric_tolerances` for metric-specific tolerances, otherwise
`plateau_tolerance` applies to each metric. A change in any frontier dimension
outside tolerance prevents plateau termination; crossing a hard constraint
prevents it even inside tolerance. Legacy scalar histories are not treated as
proof that a multi-objective run has stagnated.


## Parallel recipe HPO

Resources per training trial and concurrent research ideas are independent.
For example, three recipe workers with an eight-GPU trainer can occupy three
separate nodes (24 GPUs), without splitting any trial across fewer GPUs.

Enable the public operational policy on `run` or `resume`:

```yaml
## recipe-execution.yaml
version: 1
max_concurrent_recipes: 3
```

```sh
python -m tao_automl resume --config discovery.yaml --execute \
  --recipe-execution-policy recipe-execution.yaml
```

First use is explicit operator authorization to increase simultaneous-job
capacity if necessary. It is not authorization to increase total GPU/CPU-hours,
job counts, per-job resources, training duration, retry limits or hosting time.
Dry-run reports the effective concurrency and simultaneous accelerator envelope.
The absent policy preserves sequential execution and historical identities.

Independent proposals compile, gate and micro-tune in bounded concurrent waves.
Promoted recipes similarly run their full HPO concurrently. Each recipe retains
its own source, optimizer, search space, journal, checkpoints and outputs. Trials
inside a recipe remain sequential, preserving adaptive optimizer feedback.
Baseline verification, research-generation barriers, parent-dependent composition
and final selection remain ordered. Independent confirmation fits now use the
same approved recipe concurrency: the matched baseline and candidate recipes
can train concurrently, while seeds/folds within a recipe remain sequential.
Comparison still waits for the complete matched observations, and results are
processed in deterministic baseline-first order. Existing phase identities,
completed-result caches and scheduler handoffs remain unchanged on resume.

One controller owns the workflow lease and shared budget manager. Budget snapshots
are published in order. Existing optimizer operations isolate their legacy global
random streams; the optimizer lock is never held during model training. Results
are integrated in proposal order, not completion order. All applicable gates and
test-data exclusions remain unchanged.

The append-only authorization binds the original scientific run and original and
effective budget identities. Activating it retains every allocation, transition,
charge and reservation; old snapshots are not rewritten. Subsequent resumes load
the same policy even when the flag is omitted, and refuse a changed policy.
Scheduler-owned jobs are reconciled and reattached, not cancelled or resubmitted
because another recipe starts. Uncertain execution/accounting still stops new
advancement; already submitted work retains its reservation.

A terminal-accounting fence from a parallel peer is a retryable observation
wait, not a permanent campaign failure. The public CLI returns the existing
retry exit code 75 so hosting can reconcile the same jobs. Both pre-staging
admission and transactional command creation retain this fence: no replacement
or new command is authorized while accounting is incomplete. Invalid or
unauthenticated evidence remains a hard error. Reservations, completed metrics
and checkpoint-continuation lineage are not cleared by this retry.

A recoverable interruption in one recipe requests a cooperative controller
handoff immediately. Other SLURM observers detach at polling boundaries without
cancelling their workers, and new allocations/submissions pause. The supervisor
can then reconcile and resume the whole wave instead of waiting for every other
HPO to finish. In-flight bounded staging/accounting operations finish their safe
boundary first; local or custom runners without cooperative polling may wait for
their current operation. Completed siblings keep their authenticated receipts.

The normal SLURM wait loop and cancellation-observation loop both honor this
handoff. A stale SDK terminal label is not authoritative over a complete,
independently validated scheduler census. Before output collection, Discovery can
reconcile an unconsumed terminal cache using the pinned scoped SDK's compare-and-set
operation. This requires matching request/backend identity, complete duplicate
and step inventory, and no previously published result or collection receipt.
The signed correction audit retains the old label and full census. Only the SDK
status changes: no scheduler write, deadline extension, resource refund or retry
is granted by that correction. Published outcomes and incomplete/mismatched
censuses remain fail-closed. Ordinary checkpoint-continuation policy decides
whether the authenticated timeout can subsequently resume.

A scheduler kill can also interrupt cleanup of the protected bootstrap directory.
For a complete authenticated timeout/preemption only, the collector retains its
exact two control files when their hashes reproduce the original host-observed
container command hash in the valid same-job admission. Files are neither executed
nor deleted. Unknown entries, changed bytes, unsafe files and completed-job
leftovers remain errors; this does not permit missing worker attestations.

Parallelism is capacity, not guaranteed dispatch: budget admission and SLURM
availability can reduce throughput. An admission denied while siblings hold
reservations gets one cache-backed admission retry after those siblings settle.
No uncertain execution or failed scientific result is automatically retried by
this scheduling policy. A controller-only upgrade must use a separate immutable
release, retain the existing worker SDK binding and workspace, and stop the old
controller before resuming with the new release.

#### Continuing a long checkpointed campaign

Several physical allocations may be needed to finish one logical training
trial. Recipe concurrency does not increase the separate cumulative command
allowance. If that allowance is insufficient, an operator can explicitly extend
it on `run` or `resume`:

```yaml
## job-allowance.yaml; counts shown here are examples, not defaults
version: 1
previous_max_jobs: 80
max_jobs: 512
reason: Continue the approved checkpointed campaign within its original compute envelope.
```

```sh
python -m tao_automl resume --config discovery.yaml --execute \
  --job-allowance-policy job-allowance.yaml
```

This immutable authorization changes only the command-count ceiling. The
original GPU/CPU-hour limits, consumed and reserved resources, command history,
concurrency, per-trial resources and deadlines remain intact. Dry-run reports the
effective cap without submitting jobs. Later resumes restore the authorization
even when the flag is omitted; a changed policy is rejected. This cannot reopen
a finalized workflow, erase job slots or increase a hosting supervisor's retry
allowance. Hosting changes require their own explicit deployment authorization,
retaining consumed retries, prior events and the original absolute deadline.

If measured costs require a larger cumulative compute envelope, use a separate
explicit operator approval rather than editing the original ProblemSpec:

```yaml
## compute-allowance.yaml; illustrative limits, never automatic defaults
version: 1
previous_limits: {gpu_hours: 100, cpu_hours: 800}
limits: {gpu_hours: 200, cpu_hours: 1600}
reason: Complete the existing approved recipe and confirmation schedule.
```

```sh
python -m tao_automl resume --config discovery.yaml --execute \
  --compute-allowance-policy compute-allowance.yaml
```

Only existing cumulative `gpu_hours`, `cpu_hours` and `wall_time_seconds`
dimensions may increase; values must be finite and strictly exceed the named
original limits. This is one immutable extension per unfinished run, not an
automatically growing budget. New runs should set their intended original
envelope. A dry run reports the proposed effective limits without committing
authority or dispatching work. Activation under the exclusive controller lease
binds the scientific identity, previous snapshot and any existing concurrency
and job-count approvals. Every charge, reservation, allocation and transition
is retained, including already consumed resources. Restart without the flag
restores the same authorization; a changed policy is rejected. Hardware, job
counts, parallelism, hosting deadlines, stage/recipe reservations, trial counts
and scientific selection are not enlarged. Independently limited sub-budgets
can still deny admission. This cannot reopen a finalized run.

Keep the trainer-inherited environment unchanged during a hosting upgrade,
including `PYTHONPATH`. Load hosting-only helpers through a module-file overlay
or explicit import rather than changing worker environment variables. Published
dispatch authentication or identity failures are control-plane errors: preserve
the pending trial and its reservation, and never report them as a measured
scientific failure while a worker can still be active.

Include pre-submission state in the upgrade census: a signed command cap,
invocation route or staging request can exist before any command row or GPU job.
An empty scheduler lookup is not evidence that these records can be discarded.
Preserve their original request environment. If an invalid hosting upgrade left
orphaned preparation, require an explicitly audited, exact-target correction
that proves no dispatch occurred, retains the original signed records and staging
artifacts, and changes neither deadlines nor charges. Do not automatically bypass
the frozen-cap guard or reset the experiment to get new work submitted.

Verification uses the existing actual-training acceptance suite. Classification
checks overlapping micro/full-HPO recipes, an interrupted first wave resumed
with an explicit compute extension without repeating completed training, and
unchanged completed replay;
regression and conventional Iris HPO exercise backward-compatible execution.
These CPU fixtures do not establish live SLURM throughput or model improvement.

#### Finite-domain search coverage

Bayesian optimization evaluates its existing expected-improvement acquisition on
untried configurations when a continuous proposal decodes to an already issued
category. This applies to unconditional categorical domains of at most 4,096
points. The selected category's exact latent coordinates are saved with the
brain, preserving correct observations and restart behavior. Continuous/mixed
spaces keep their existing proposal behavior; repeats remain possible after all
finite points have been issued. This does not increase the trial or compute cap.

Previously issued recommendations are not silently rewritten on resume. An
operator migration of an unsubmitted duplicate must first stop the controller,
prove there is no dispatched command or SDK job, retain the old state and frozen
preparation records, and preserve all completed outcomes, RNG state, reservations
and absolute deadlines. A running or uncertain trial is never eligible.

## Explicit SLURM per-node RAM enforcement

Set the typed execution option `memory_bytes_per_node` to a positive,
MiB-aligned integer (maximum 1 PiB). For example, 64 GiB is 68719476736 bytes.
The independent ProblemSpec hardware limit `cpu_memory_bytes` must be present
and at least this value. This option requires a single-node same-userns v3
namespace and the SDK capability `operator-per-node-memory-hard-limit-v1`.
Omission preserves the prior optional-field identity and normal HPO defaults.
In particular, a nonnull hardware `cpu_memory_bytes` declaration alone remains
an admission/observed-resource constraint, not a newly automatic hard cap.
An operator wanting kernel enforcement must explicitly set this option; a
future change requiring it globally would need a separate compatibility decision.

The SDK requests that exact per-node memory from Slurm, then verifies a
root-controlled effective job-wide kernel cgroup limit before application
admission. Merely obtaining a scheduler allocation is insufficient. Unsupported
or unbounded host policy refuses execution; no RLIMIT_AS fallback is used.
The sealed admission binds the complete job-to-root ancestor limits to the
current child's cgroup bytes and the independent hardware envelope.

Resident-memory accounting is separately checked from authenticated MaxRSS
values, excluding virtual address-space MaxVMSize. Missing MaxRSS stays unknown.
This observation is not aggregate whole-job peak RAM; aggregate enforcement
comes from the kernel hierarchy. An excessive or unknown observation turns a
scheduler-successful command into a nonzero workload result, retaining its
complete original allocation receipt for settlement. Reconciliation uses the
same rule. RAM-policy violations are not relabeled as unknown CPU/GPU usage.

Options and original stored requests bind the memory limit across resume.
This does not alter or certify hardware enforcement for previously launched
jobs. The local tests exercise real compiler/provider/SDK interfaces with
explicitly synthetic scheduler and kernel observation endpoints.

## Bounded scheduler queue allowance

The SLURM execution option `controller_queue_wait_seconds` opts in to a finite
controller allowance for queueing and control-plane work. It accepts a number
from 0 through 86400 seconds. Zero is the default: existing identity payloads,
version-1 evaluator deadline receipts, ledger schemas and execution behavior
remain unchanged. This is a controller policy, not additional GPU time or a
change to epochs, fidelity, validation cadence, or resource reservations.

With a positive allowance, the trial/phase evaluator persists one authenticated
absolute deadline equal to creation time plus the original shared execution
budget plus this allowance. Feasibility logical attempts use the same rule.
Restart reuses the deadline; it does not grant another allowance. The explicit
opt-in uses version-2 evaluator deadline receipts and ledger schema 7. Existing
workspaces cannot silently migrate to a different policy.

Before staging a command, the runner atomically freezes an authenticated cap:

```
min(original per-command limit,
    original shared execution budget - prior authenticated allocation elapsed)
```

Prior elapsed now requires the explicitly versioned
[complete-allocation protocol](budgets.md#complete-allocation-accounting-for-discovery),
including all declared writers and prior cleanup. Legacy root-only receipts
cannot establish this claim. Pending
queue time is not allocation elapsed. A successful prior command without exact
authenticated elapsed cannot be treated as zero; missing complete evidence keeps
the reservation held and cannot authorize the next command.
Active, failed, uncertain, or unclaimed frozen predecessor records also block
advancement. At most 256 command caps belong to one logical attempt.

The cap is committed before staging or command claim, so a crash in that window
leaves an owned in-flight slot. Only exact same-command replay can continue that
slot. Replay reuses its effective request identity and original cap without
debiting itself twice. Completed commands reuse their durable results and do not
submit again. Reconciliation authenticates sealed terminal receipts and polls
unsettled original jobs; it never
submits; this option does not permit a caller to bypass its own uncertain-state
or grant checks.

For example, a shared 1500-second train/evaluate attempt retains a first cap of
1500, not 1380. If training consumes 400 authenticated allocation seconds, the
evaluation cap is at most 1100. Each current command still has its separately
reserved termination tail (for example 120 seconds). A terminal allocation that
uses or exceeds the shared 1500 seconds can settle conservatively but authorizes
no further command. Unknown usage is never clamped or refunded.

Public worst-case reservations do not change: two commands with a 1500-second
original limit and a 120-second termination tail reserve 3240 GPU-seconds on one
GPU; two 900-second feasibility commands reserve 2040. The controller queue
allowance is not added to these GPU bounds. The existing SDK contract receives
its usual frozen runtime cap and absolute deadline. The required accounting v2
profile is separately authenticated and does not enlarge either bound.

The controller must remain running or use its existing explicit durable
reconciliation/resume workflow. A short-lived root admission grant is not
refreshed by queueing. This feature grants no scheduler access, runtime admission,
global budget, retry permission, or asynchronous pilot activation.

If the original logical deadline expires after authenticated training completes
but before any evaluation command is prepared, recipe HPO may request a single
distinct evaluation continuation (CLI exit 76). This does not modify the old
deadline. The controller retains the original resource reservation, reserves a
new job-count lease, and deducts measured training allocation time from both the
new execution cap and its finite deadline. Missing training receipts, unknown
cost, already prepared evaluation, exhausted compute or job capacity, or a
second continuation fail closed. See [resume behavior](operations.md#persistence-inspection-resume-and-export).

### Host deadline versus scheduler status

A source-pinned same-userns host can reach its own runtime deadline before
SLURM records `TIMEOUT`. Physical accounting may therefore correctly report
`FAILED`. The optional SDK capability `authenticated-host-deadline-v1` supplies
a separate protected terminal receipt; Discovery does not rewrite the scheduler
state or infer a timeout from exit code 1, elapsed time, or log text.

Automatic continuation requires the elapsed host-owned monotonic timer, the
exact request/contract/allocation join, workload admission, clean process
cleanup, complete resource accounting, collected outputs and an authenticated
compatible latest-progress checkpoint. That cause is retained as `HostDeadline`
in the progress lineage while the scheduler ledger retains `Error`. The existing
budgeted retry, controller supervisor and isolated-output mechanisms then apply.
Evaluation interruptions retain their separate bounded evaluation-only policy.
Ordinary crashes, cancellation, early external alarms, missing checkpoints and
legacy ambiguous host receipts do not gain retry authority.

The host reserves its declared cleanup period inside the existing runtime cap.
Scheduler partition, allocation time limit, total budget and scientific scheduler
horizon do not increase. SDK/source changes require a fresh execution binding;
old failed receipts are not reopened or re-signed under the new implementation.

## Portable complete-allocation duplicate census

Select `resource_accounting_protocol: authenticated-complete-allocation-census-v3`
explicitly for an SDK/site supporting the complete retained duplicate census.
This is distinct from v2's numeric `Restarts` evidence, which Slurm 23.02.8 does
not expose through `sacct`. There is no automatic fallback or receipt conversion.
Historical `None` identities remain readable but cannot authorize Discovery jobs.
The legacy HPO path and strict v2 receipt validation are unchanged.

The SDK must advertise `complete-allocation-duplicate-census-v3`, source-bind its
additional census implementation, preflight the required accounting columns before
creating a new job, and emit explicit `--no-requeue`. It chooses the receipt
protocol only from the job's original stored profile. The same deadline-bounded
`get_job_allocation_usage` method cannot be instructed to downgrade a receipt.

The supported profile remains one node and one fixed `srun`, with independently
declared root, batch, extern and step0 writers. Its exact 16-column query includes
`Submit` and `DBIndex`, uses `--duplicates` from Unix epoch, and applies no state
filter. It requires complete retained scheduler history. Missing required rows,
partial or delayed inventories, duplicate allocation instances, and extra,
resized or foreign inventories fail closed. The client cannot reconstruct a
fully purged earlier attempt; complete retention is an explicit supported-site
condition, not something proven by four observed rows alone. One common positive
DBIndex identifies the admitted census; it is not a claimed numeric restart count.

The core independently checks the exact 22-field receipt, complete inventory,
resource allocation and UTC intervals. Root Submit must lie inside the original
SDK submission window; each step Submit may differ but cannot precede root Submit
or follow its own Start. The window start cannot predate the HMAC-authenticated
core command creation by more than one second (timestamp rounding only), and its
deadline must equal the authenticated command deadline. A later observer cannot
renew that window. The complete interval remains max End minus min Start: root60
with extern70 charges70 GPU-seconds per allocated GPU, without summing overlaps.

Missing/unsupported accounting retains the existing reservation and immutable
terminal-observation fence. Unknown/Pending/Running polls do not permit a fresh
request. Only valid observation of the original job can recover; stale cached
clocks or a receipt from another protocol refuse without refresh or relabeling.
No queue, GPU, cancellation or controller-readback limit is increased.

Version-specific field and requeue semantics are documented by the upstream
[Slurm 23.02.8 accounting manual](https://raw.githubusercontent.com/SchedMD/slurm/slurm-23-02-8-1/doc/man/man1/sacct.1).
Source/CPU tests do not establish that a particular site's retained history is
complete, authorize a job, or constitute native runtime acceptance.

## Complete allocation accounting for Discovery

New built-in SLURM Discovery execution requires the explicit operator option
`resource_accounting_protocol: authenticated-complete-allocation-v2`. The SDK
must advertise `complete-allocation-interval-accounting-v2`, authenticate its
accounting implementation in the capability source inventory, and provide the
deadline-bounded `get_job_allocation_usage` API. Unsupported SDKs fail before
job submission. Normal non-Discovery HPO and the SDK's legacy resource API are
not changed.

For sites without the `sacct Restarts` field, explicitly select the separate
[portable duplicate-census v3 protocol](budgets.md#portable-complete-allocation-duplicate-census).
V2 receipts and identities are never silently converted or downgraded.

This is a narrow supported-site contract: one node, one fixed launcher `srun`,
no restart/requeue, and the independently declared root, `.batch`, `.extern`,
and `.0` writer inventory. The SDK stores the selected profile with the new
authenticated submission; observing four rows does not establish the profile.
The site must retain those accounting records. In particular, `extern` depends
on site configuration; the API does not claim to inspect or verify that setting.
Other layouts, missing/delayed records, unknown timestamps, duplicate/restarted
allocations, incomplete writers and inconsistent clocks are unsupported and
fail closed. See the upstream [job launch description](https://slurm.schedmd.com/job_launch.html)
and [accounting interface](https://slurm.schedmd.com/sacct.html).

The versioned SDK receipt preserves root elapsed separately and reports the
interval from the earliest writer start to the latest writer end, in explicit
UTC seconds. The core independently checks all declared records and recomputes
that interval. Overlapping step durations are not summed. For example, root
elapsed 60 seconds with an extern writer ending at 70 seconds charges 70 seconds
per allocated GPU, not 60. An external settlement policy may conservatively
round that measurement to 120 seconds; this core protocol does not invent that
rounding or relabel root-only measurements as complete allocation evidence.

The option participates in workspace/request identity. Omitted or `None` values
retain the old identity payload for historical parsing only; they cannot build
a new Discovery provider, run/resume a command, or reconcile a legacy workspace
through this strict path. No automatic migration, relabel, or fresh submission
is attempted. Cached v1 receipts are refused without rewriting them.

Missing or invalid v2 evidence leaves the original command nonterminal with its
reservation retained (`AccountingUncertain`). An immutable parent-authenticated
terminal-observation marker also survives transient Unknown/Pending/Running
status polls; only valid v2 measurement satisfies that fence, without deleting
its history. A different command is fenced;
only bounded observation of the same scheduler identity can recover. A terminal
row cannot be published with an absent/zero-inferred measurement. Measured usage
above the original command-plus-cancellation envelope is retained, never clamped;
it blocks further submission and remains visible for explicit reconciliation.

Shared compute caps debit the complete interval before another command. GPU/job
reservations, queue allowances, cancellation bounds and controller readback
windows are unchanged. The readback window is not additional allocated GPU time.
These source changes grant no scheduler access, retries, new budget or activation.

## Explicit never-allocated terminal accounting

The operator may prospectively select `authenticated-terminal-allocation-census-v4`. There is no new default and no migration of existing v2/v3 jobs or ledgers. The SDK must advertise the exact v4 feature plus unchanged v3 support and exact source closure. The independent core consumer recomputes every raw row, original submission window and summary before accepting the HMAC-bound command receipt.

Allocated v4 observations preserve the unchanged v3 four-writer complete-interval calculation. A unique root-only cancelled census is accepted only when independent raw columns positively establish nonallocation. Missing, mixed, repeated, foreign, partially retained or contradictory observations remain AccountingUncertain, preserving the full reservation and fencing new work.

Only for the selected v4 profile does terminal handling authenticate accounting before staged output collection. Proved never-allocated jobs have no worker outputs or worker attestation to collect; the resulting command remains cancelled/failed, not scientifically complete. Allocated v4 and all legacy paths retain their output/attestation requirements. Original command IDs and deadlines are unchanged; idempotent replay does not resubmit. The physical submitted-job count remains one, scheduler GPU/CPU allocation time is zero, and local controller CPU costs remain separately payable.

The existing ResourceProfile type has numeric zero defaults for unprovided peak-memory fields. These defaults are not measurements: memory keys are absent from resource provenance, and the authenticated SDK receipt retains peak_memory_bytes=null (plus unknown within_limit if a memory ceiling was declared). Consumers must not interpret an unprovenanced default as measured memory.

The synthetic tests exercise the actual SDK parser/SDK dispatch with recorded collaborators, actual core ledger authentication/reconciliation, and genuine BudgetManager idempotent settlement. They are not evidence that a real site's history is complete or that an existing job may be upgraded. No actual endpoints, scheduler state, credentials or original campaign ledger are accessed.

## Explicit terminal deadline census v5

An operator may prospectively select `authenticated-terminal-allocation-census-v5`. This distinct fingerprinted protocol requires the matching SDK v5 feature and authenticated source closure. Existing v4/v3 protocols and receipts remain unchanged; no default, cache migration, fallback or implicit upgrade is added.

The independent consumer validates complete duplicate history, original request identity/window, every raw allocation field and the SDK summary. A unique root-only `DEADLINE` with supported exit `0:0` or `1:0` may establish zero allocation only when CPU/TRES/start/node/elapsed and step inventory all satisfy the same strict nonallocation requirements. Clock expiry, missing records, a partial row or empty output alone never releases a reservation.

The result stays `Error` with return code1 and no scientific result, not `Canceled` or `Complete`. Accounting is authenticated before attempting to collect worker files, because a proved never-allocated job has no worker. Submitted-job count remains one, CPU/GPU allocation time is zero, and memory remains unknown rather than measured zero. Controller CPU costs remain separately payable. Unknown or contradictory evidence preserves AccountingUncertain and its reservation; later reconciliation uses the original job and deadline without resubmission or double settlement.

This capability needs newly reviewed source/provider bindings before live adoption. It does not grant execution, alter research prompts, expand budgets or admit a diagnostic's incomplete scheduler row as a full product receipt.

### Prepared checkpoint input exclusions

The data-only trusted preparation manifest may include `excluded_inputs`: at
most 64 sorted, unique, nonoverlapping canonical absolute whole-input paths.
Absent or empty declarations preserve the legacy representation. Core refuses
known configuration, command, source, control and output conflicts; this field
does not itself grant access or prove a filesystem boundary. The independently
authenticated SDK still requires each exclusion to match one complete readonly
projection and inner bind, and refuses covering mounts and aliases before
deriving either numerical child. The trusted parent can retain those inputs
for isolated evaluation; the reference and resume children cannot.
