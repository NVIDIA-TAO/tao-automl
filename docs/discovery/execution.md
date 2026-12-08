# Execution backends

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for execution backends.

## Plan and execute

Run the public CLI with `python -m tao_automl` (or `python -m tao_automl.cli`). A compatible TAO Client containing the optional
bridge exposes the identical parser as `tao automl`. The bridge loads AutoML
lazily, so unrelated TAO commands remain available without this package, and
an older AutoML build that lacks `tao_automl.cli` fails with an actionable
capability error. A direct workflow is:

```bash
python -m tao_automl run \
  --mode discovery \
  --problem problem.yaml \
  --trainer-adapter trainer_adapter.yaml \
  --base-config train.yaml \
  --budget budget.yaml \
  --workspace discovery-workspace \
  --dry-run

python -m tao_automl run \
  --mode discovery \
  --problem problem.yaml \
  --trainer-adapter trainer_adapter.yaml \
  --base-config train.yaml \
  --budget budget.yaml \
  --workspace discovery-workspace \
  --execute
```

The first command performs no training submission. Its returned plan includes
the compiled problem, unresolved facts, evidence providers and research roles,
generation allocation, expected recipe DAG, and the worst-case compute
envelope. It also reports the canonical execution-backend manifest but does
not persist that manifest or invoke an evaluator. Review the envelope and
resolve blockers before execution.

Supplied evidence passes the same pre-final leakage and ancestry checks during
controller construction, including dry-run. Result-like records must declare
their actual split purposes; unknown provenance is not assumed to be validation
data. Correct invalid records in a versioned input contract, not by relabeling
holdout results or editing a frozen run's evidence.

When dynamic evidence connectors are configured, the dry run enumerates every
worst-case eligible role/generation query slot (including later refinement,
critic, and planner calls), each provider's maximum, and the aggregate maximum.
That aggregate is included in both candidate budget allocation and the base
resource scenario. Cost-bound resolution is pure and performs no retrieval;
an unbounded connector makes planning fail closed. Runtime queries must match
one advertised slot on problem, role, generation, view, evidence kinds,
topics, and response limits (residual values are deliberately excluded from
the slot key). If a residual-aware callable reports a larger runtime bound
than that slot advertised, Discovery rejects it before connector transport.
Planning uses the same generation-indexed allocation as dispatch and advertises
the union of enabled categories reachable with unknown parent/pair eligibility.
This includes categories receiving redistributed unavailable-parent slots. It
does not enable zero-weight categories or arbitrary retrieval. Each reachable
slot retains its provider cost ceiling and durable reservation before retrieval.

### Trusted execution providers

Discovery defaults to the built-in `local`/`local-command` provider only when
no platform is supplied. This provider runs the command adapter through the
hardened local evaluator boundary and requires Linux Bubblewrap (`bwrap`) for
its empty-root namespace. A nonlocal platform never falls back to local
execution. `--platform slurm` selects the built-in TAO SDK SLURM provider;
install the `nvidia-tao-automl[slurm]` extra and configure TAO SDK SLURM
credentials in the execution environment. An explicit alternate provider name
is resolved from exactly one installed Python entry point in
`tao_automl.discovery_execution_backends`; absence, duplicate registration,
distribution-provenance mismatch, or a provider reporting a different
platform fails closed.

An installed trusted local provider can supply its own feasibility executor with
`feasibility_execution="backend"` and
`local_preflight_protocol="authenticated-local-sandbox-v1"`. This contract is
separate from the remote preflight protocols: it requires a nonscheduler local
platform, an explicit command executor, and no remote protocol declaration.
The declaration does not authorize a process or prove isolation; the provider
must authenticate each compiled source/configuration/phase, enforce its closed
execution and resource limits, and return genuine completion/resource evidence.
Unknown or interrupted executions must not be replayed as successful commands.
The built-in local provider and existing remote manifests are unchanged; absent
local-backend fields are omitted from canonical manifests so existing workspace
identities and resume hashes remain stable.

With a shared execution budget, resume may read an authenticated completed
predecessor while the final command is pending or collecting accounting. The
original command caps, predecessor receipts, deadlines and source/output
bindings are still checked. This is result replay, not permission to submit
another allocation: a new command still requires every predecessor's complete
resource accounting, and a disappeared or changed completion cannot be relaunched.

Configured formatting, static-analysis and focused-test commands each own a
separate `feasibility/tools/<kind>-<index>` output directory. They never receive
the shared feasibility parent as a writable output: later smoke and evaluation
artifacts must not change a completed tool's authenticated inventory. This is
also a resume boundary. A historical run that used the shared parent and has
already accumulated downstream artifacts must retain its failure evidence;
start a fresh run with the corrected layout instead of rewriting its receipts.

For a trusted local H2 command, the executor can return
`PreparedLocalTrustedFeasibility` rather than a remote namespace preparation.
Its finite canonical local manifest is data, not an admission grant. The gate
rejoins the exact original command, compiled configuration and trusted harness
files, requires the explicit local protocol and no remote namespace, and mounts
the manifest read-only outside model-writable outputs. It rechecks those inputs
and manifest bytes before and after sandbox construction. The provider still
owns the real local role admission and must bind its existing logical attempt
and original deadline; supplying this object cannot authorize arbitrary H2 work.
The local record has `namespace: null` and no remote provider binding.

Image-only local interpreters require a separate `LocalRuntimeProjection` on
both the provider's command runner and feasibility executor (`local_runtime`).
The shared sandbox builder maps explicit read-only image/runtime sources to their
original guest paths; it never resolves the guest interpreter against the host
or substitutes a remote namespace. It pins the finite origin descriptor and
interpreter bytes, checks host and guest overlap against controlled data and
dynamic mounts, and preserves original source/configuration/output coordinates.
The provider must authenticate the complete immutable image/tree/driver origin
and persist this projection identity in backend options; checking a descriptor
and directory identity alone is not full image authentication. Runtime projection
data grants neither device access nor permission to train or evaluate.

Local copies of declared remote input manifests use a separate typed
`LocalInputProjection` (`local_inputs` on both the command runner and feasibility
executor). It binds each original manifest to a physical local source while
preserving the immutable guest target and split identity. Only inputs authorized
for the current phase are authenticated and mounted; training-time validation
and shared evaluation references retain their explicit phase contracts. The
builder verifies the complete selected file inventory, hashes and sizes, rejects
links, unexpected files and overlapping roots, and rechecks before returning the
sandbox. A local projection cannot be combined with remote namespace authority
or split overrides. Child audit records contain its fingerprint, not the full
inventory or withheld source locations. The provider remains responsible for
read-only storage, role admission and cold authentication; a projection is not
permission to access withheld splits, devices or an evaluator.

Provider selection and options are operator configuration, never LLM output:

```yaml
automl:
  platform: slurm
  execution_backend:
    # Omit this field to use the built-in provider.
    provider: slurm
    options:
      # Tags alone and mutable aliases such as `latest` are rejected.
      image: nvcr.io/example/trainer@sha256:<64-lowercase-hex-digest>
      partition: gpu-short
      account: training
      gpu_count: 1
      num_nodes: 1
      # Optional additional shared roots. Source and container target are
      # always the same absolute path; workspace_root is mounted automatically.
      shared_filesystem_paths: [/lustre/project/datasets]
      poll_interval_seconds: 5
      cancellation_grace_seconds: 30
      resource_accounting_protocol: authenticated-complete-allocation-v2
      log_tail_lines: 200
      max_log_chars: 65536
      # Hard UTF-8 byte ceiling for each authenticated command response.
      max_output_bytes: 1048576
```

`--execution-provider` and `--execution-options path.yaml` override those
fields. The built-in provider accepts only its documented fields, rejects
secret-like options and command environments, and owns its TAO SDK
`state_file`; an operator cannot redirect that state. Its SQLite command ledger
stores hashes and scheduler identities, never argv, environment values, logs,
or raw options. The manifest binds platform, provider provenance,
problem/adapter fingerprints, option fingerprint, seed, and timeout to the
workspace. Execute writes the manifest atomically before work; resume rejects
a different backend or option identity before scheduler access. Scheduler jobs
are keyed by an authenticated evaluator-request identity, reconciled before
resume, and never resubmitted while their launch or terminal state is
uncertain. Polling returns only bounded, credential-redacted logs. The
authenticated request, ledger row, and receipt bind the lower of
`max_output_bytes` and the evaluator's per-command ceiling. The required SDK
capability bounds bytes on the remote host before applying the line tail, so a
single giant line cannot create an unbounded controller response;
`max_log_chars` is an additional display-tail limit, not a memory bound. A
timed-out job is cancelled and remains retryable until the scheduler proves a
terminal state. Dry-run constructs no TAO SDK, SLURM-provider state files, or
jobs.
If a staged submission was interrupted before the SDK could establish its job,
an operator may explicitly run
`python -m tao_automl resume --config discovery.yaml --execute --recover-submissions`.
This retries only authenticated, existing staged requests through the SDK's
idempotent submission API. It preserves their request keys, reservations, source,
commands, deadlines, and resource limits; it cannot extend an expired deadline
or restart a completed/cancelled allocation. Each recovery attempt is recorded
and bounded by `max_resume_attempts`. Incomplete terminal accounting blocks it.
The SDK must adopt an existing physical job or refuse uncertain launch state,
never submit a duplicate. Ordinary resume reconciliation remains observation-only;
dry-run/status do not invoke submission recovery. This is not a retry of a failed
scientific experiment or authority to change an immutable execution contract.

For a failed or cancelled allocation, reconciliation requires authenticated complete
terminal resource accounting, but does not collect or consume its application
artifacts. A killed bootstrap may leave private temporary files instead of a
valid workload attestation. A failed protected comparison may intentionally omit
its success attestation. Preserve those files, bounded logs and the failure as negative
evidence; they must neither block independently verified accounting nor become
a successful result or promotion checkpoint. Successful commands still require
their exact attestations. Timeout/preemption collection remains separate because
those paths may recover authenticated progress checkpoints.

Resume between sequential static and runtime gates retains the original paired
allocation IDs. A paid static phase is reused only after its immutable observation,
budget settlement and every physical scheduler receipt agree. Source, adapter,
proposal and dataset/evaluator bindings are rechecked before continuing the runtime
phase. The static command is neither resubmitted nor charged twice; an active smoke
reservation must not receive a newly generated logical attempt identity. Missing
or inconsistent recovery evidence leaves the reservation fenced.

New SLURM Discovery execution also requires
`resource_accounting_protocol: authenticated-complete-allocation-v2` and a
supporting SDK. The [complete-allocation accounting contract](budgets.md#complete-allocation-accounting-for-discovery)
requires all independently declared writers; legacy root-only receipts cannot
authorize new commands or release an unknown allocation as zero.

Optional SLURM execution option `allowed_nodes: [node-a, node-b]` limits placement
to 1–64 unique lowercase literal DNS-style hostnames. Names have at most 253
characters and labels at most 63; hostlist ranges, shell syntax, wildcards,
whitespace, duplicates and empty lists are rejected. Order is normalized, not a
preference. Absence or `null` preserves automatic placement and prior option
identity. Explicit node selection is bound into workspace/request identity;
changing or removing it cannot silently resume an existing workspace. The SDK
must advertise `operator-allowed-nodes-v1` before submission. This is neither a
node-health attestation nor an automatic retry policy, and has no ambient
`SLURM_ALLOWED_NODES` fallback.

An optional operator-owned `partition_routes` list avoids placing short gates on
a long-job queue solely because full training needs that queue. For example:

```yaml
partition: gpu-long
partition_routes:
  - partition: gpu-short
    max_time_seconds: 14400
```

Before submission, the executor selects the first route whose limit covers the
original logical request's wall-time allowance; otherwise it uses `partition`.
Limits must be positive, strictly increasing integers (at most 16 routes), and
every partition must be one literal name. Verify site access, GPU/node membership
and actual partition time limits before configuring routes. This is not a promise
of prompt scheduling and does not shorten training or expand its budget.
The routes are part of the immutable execution identity. Each SDK job receives
exactly one partition, retaining its authenticated allocation/accounting contract.
Reattachment uses the original recorded limit, not elapsed queue time. Do not
move a submitted job between partitions or edit an active workspace's routes;
use a fresh execution binding after reconciling the prior run. With no routes,
the existing single-partition behavior and serialized option identity remain
unchanged. Research proposals cannot select queues.

SDKs with live placement resolution intersect that immutable allowlist with the
current partition membership before constructing each authenticated job. A
removed hostname cannot invalidate the remaining approved pool; no unapproved
host is added. The resolved subset is recorded in SDK runtime metadata. An
unavailable inventory or too few remaining approved nodes fails closed. This
does not change busy/down-node scheduling or retry a terminal request. Deploying
an SDK repair changes its source-bound capability: retain the failed workspace
and use a fresh reviewed execution binding, rather than editing ledger hashes
or silently replacing the SDK underneath an existing campaign.

For an enforced RAM ceiling, explicitly set
`execution_backend.options.memory_bytes_per_node` on the supported single-node,
same-user-namespace v3 route. The value is a positive, MiB-aligned integer no
greater than 1 PiB or the independently declared
`hardware_limits.cpu_memory_bytes`; 64 GiB is `68719476736` bytes. A hardware
declaration or planning estimate alone does not request or establish this hard
cap. Absence preserves the legacy execution identity and behavior, not a claim
of kernel enforcement. Adding or changing the option requires a fresh reviewed
run rather than silently altering an existing workspace.

The SDK must advertise `operator-per-node-memory-hard-limit-v1`, request the
exact per-node SLURM `--mem` allocation, and authenticate the effective kernel
cgroup limit before releasing the application. The job and every applicable
ancestor participate in that limit. The real cgroup-v2 hierarchy root has no
`memory.max` and is explicitly exempt; missing interfaces at other levels are
not treated as unlimited. Unsupported or unverifiable host enforcement refuses
execution. An allocation request alone is not proof of a hard cap.

Resident `MaxRSS` observations remain distinct from virtual `MaxVMSize` and
the aggregate cgroup cap. Unknown or over-limit resident observations fail the
opted-in workload even when SLURM reports `Complete`. Preserve the authenticated
CPU/GPU allocation receipt and scheduler state for accounting; neither a RAM
refusal nor an unknown peak makes consumed compute zero. See the
[per-node memory contract](budgets.md#explicit-slurm-per-node-ram-enforcement) for enforcement and
resume details. These controls do not retroactively certify earlier jobs.

`cancellation_grace_seconds` is required for SLURM execution. By default it is an
operator-authored upper bound from the cluster's termination policy, not a
client retry delay. Discovery reserves it for every possible scheduler job and
fails closed if authenticated accounting later exceeds that envelope. The TAO
SDK environment must independently set `SLURM_TERMINATION_GRACE_SECONDS` to the
cluster operator's maximum termination tail. At execution time Discovery
requires the SDK's typed cancellation contract, verifies that this attested
tail fits inside `cancellation_grace_seconds`, and binds the contract to the
workspace. An absent or larger operator bound stops before submission.

For an explicitly approved operational-budget run, set these backend options
prospectively in a **new workspace**:

```yaml
termination_policy:
  mode: operational
  acknowledge_unbounded_scheduler_tail: true
```

This policy does not require a fabricated cluster termination guarantee. The
SDK's actual cancellation declaration is preserved, including an unknown tail.
The finite grace remains a per-command planning reserve and cancellation/RPC
allowance, not a hard guarantee of allocation release. The total compute envelope
is an operational admission limit: scheduler failures can cause actual usage to
exceed it. This is not strict hard-envelope compliance. Finite budgets, scheduler
time limits, complete allocation accounting, concurrency/job caps, sandboxing and
test exclusion remain enforced. Uncertain work keeps its reservation and blocks
new submission; measured overruns are retained without clamping and stop progress.
The policy is bound into execution/resume identity and reconciliation reports.
Omitting it preserves strict behavior and existing identities. It does not change
ordinary HPO or grant authority to retry failed scientific experiments.

For large staged inputs, an operator may separately set
`terminal_observation_seconds` (greater than zero, at most 3,600 seconds) for
terminal output collection, immutable input/image revalidation, logs and
accounting. This control-plane allowance starts only after the scheduler reports
a terminal state. It does not enlarge training time, queue allowance, the
cancellation tail, or GPU reservations. Omission retains the original
`cancellation_grace_seconds` readback window and workspace identity. An explicit
value is bound to the workspace identity and must be chosen before execution.
The controller's own lifetime/CPU budget must cover this extra readback time.
An expired or unauthenticated readback remains retryable, never successful or
zero-cost; recovery reuses the existing job instead of resubmitting it.

Missing terminal accounting (`None` from the authenticated SDK), a transport
timeout, or interrupted output readback emits a dedicated observation-only
deferral (CLI 75). The supervisor retries within its existing hosting bounds.
The terminal-observation fence and reservation survive restart. With incomplete
accounting, `recover_submissions()` deliberately performs no submission; public
resume then runs reconciliation before constructing the controller. A temporary
status outage cannot erase that terminal fence. Both normal completion and resume
use the same declared terminal observation window, separately from cancellation.
Returned malformed receipts, output identity/hash mismatches, changed backend
identity and resource overruns remain fatal. Unavailable evidence is not proof
of a transient cause, zero allocation or permission to replace a worker. A
successful readback must validate the original job and actual collected bytes
before consuming metrics or advancing to another command.

The compiled `ProblemSpec.hardware_limits` must also declare positive
`accelerator_count`, `accelerator_type`, and `cpu_count` values. The strict SDK
requests that exact CPU count from SLURM and authenticates the scheduler
environment, process affinity, and terminal accounting receipt against it.
Cancellation, status, log-tail, and resource-accounting calls use absolute
deadlines exposed by the SDK. The cancellation RPC deadline bounds controller
communication; it is deliberately not treated as proof of scheduler
termination. Only the separately operator-attested termination tail provides
that resource-envelope proof. A job whose terminal state remains uncertain is
quarantined under its live allocation and cannot be converted into a failed
scientific trial or a fresh submission.

Providers can reuse the hardened recipe evaluators by injecting one trusted
command runner. The runner receives a `CommandRunRequest` containing the exact
compiled sandbox argv tuple, absolute working directory, bounded environment,
and timeout, and must return `CommandRunResult`. It cannot replace that typed
boundary with a shell string. The same runner can be supplied to trial and
confirmation/final evaluators, so scheduler submission does not duplicate
checkpoint, holdout, parsing, receipt, or resume logic.

The timeout in each `CommandRunRequest` is derived from the monotonic remainder
of the typed `TrainerExecutionEnvelope`. The request also carries a stable
logical-attempt ID and absolute deadline. An HMAC-authenticated deadline receipt
is persisted outside generated-code mounts, so restart after training cannot
silently give evaluation a second full allowance. A normal trial or
confirmation counts as at most two physical jobs (train plus evaluation);
checkpoint-only baseline evaluation and frozen final evaluation count as one.
An interrupted local attempt is conservatively charged to its full reservation
before an explicit resume can create a freshly reserved retry.

A problem file may instead request typed natural-language compilation:

```yaml
problem_statement: >-
  Improve validation quality for the supplied trainer while preserving the
  immutable evaluator, deployment contract, and data splits.
explicit_configuration:
  primary_metric: {name: quality, direction: maximize}
  # Other known facts belong here. Unknown facts remain unresolved.
```

That compiler is itself an LLM research call, including during `--dry-run`.
The CLI therefore refuses to invoke it until a `BudgetEnvelope` is supplied by
`--budget`/`automl.budget`, `automl.global_compute_budget`, or
`explicit_configuration.global_compute_budget`. A separately supplied budget
is authoritative and is inserted into `explicit_configuration` before prompt
construction, so the compiler cannot reason from a stale or conflicting
envelope. Its single call is reserved before invocation under
`llm_research/problem_compilation`, charged on either success or failure, and
written to the same durable `controller-state/budget.json` later used by the
Discovery controller.

The default cost is one `llm_calls` unit and zero for dimensions represented by
`ResourceProfile`. Set
`discovery.phase_estimates.problem_compilation.<dimension>` for any other
approved dimension (and for a nonzero provider-side resource/currency cost).
If `llm_calls` is an approved dimension, its value must be exactly one. Missing
nonstandard estimates fail before the provider is called.

Successful output is stored as a content-hashed ProblemSpec under
`controller-state/problem-compilation/`, keyed by the raw problem, ordered
evidence hashes, adapter fingerprint, and approved envelope. Resume reuses that
artifact without another call. A failed or interrupted call is
conservatively charged; a plain rerun cannot silently retry it. An explicit
`resume` or `run --resume` may create a separately accounted retry if budget
remains. Replay is intentionally different: it requires a fresh, otherwise
empty workspace and consumes its recorded responses from the beginning. Once a
retry succeeds, later resumes reuse its immutable artifact. An advisory
workspace lock prevents concurrent compiler calls for the same input.

Conventional HPO continues through `--mode hpo` and the existing plan/runner
contract. The CLI routes the legacy plan directly to the existing runner;
Discovery configuration is never injected into legacy AutoML state.


## Remote image namespace preparation and staged execution

For the explicit current-child, same-user-namespace v3 extension, see
[same-user-namespace remote execution](execution.md#explicit-same-user-namespace-remote-execution).
The v1/v2 contracts described below remain supported without changing defaults.

Parent: `72b8105d15cbd1412e28ebd4f51c9f33bf20dbda`. Worktree:
`tao-automl-discovery-remote-namespace-20260915T223900Z`, branch
`fix/discovery-remote-namespace-20260915T223900Z`. The parent was clean and no
ancestor or tracked AGENTS.md existed when this worktree was created.

### Decision

An interpreter existing only in an immutable scheduler image cannot be resolved
against the controller filesystem. Add a strict, optional operator-authored
remote-runtime declaration and a provider-prepared namespace contract. Bind the
declaration to the exact backend/image/options, problem, adapter/source, budget,
and execution envelope. It is preparation only, never successful admission.

The ordinary local path remains unchanged. Logical image paths may avoid local
stat only through this typed SLURM contract. Source, config, selected checkpoint,
control and output paths still receive the existing controller-side checks.
No proposal can choose the backend contract or gain extra roots/devices.

In the existing authenticated same-job SDK command, a pinned stdlib worker must
verify actual regular-file bytes/sizes and exact declared device identities
before invoking the intended executable. The immutable image and complete
command remain bound by the existing SDK execution contract and scheduler
hardware/deadline checks. Native-specific protected admission remains additional,
not replaced. Host preparation cannot report runtime success.

### Physical staging is a separate, required boundary

The parent SDK has separate source/target fields, but both strict v1 validators
require identical paths. A new, explicitly negotiated v2 staging protocol is
therefore necessary; v1 must remain unchanged. The SDK uploads its
small scheduler controls but does not stage arbitrary recipe/source/checkpoint
inputs or collect their outputs. Merely changing interpreter resolution or
mount targets would therefore not provide a usable local-controller/remote-Lustre
workflow.

The opt-in v2 route uses `stage_execution_inputs` and
`collect_execution_outputs` on the selected SDK. Both use the exact original
canonical stage request. Core and SDK persist independently bound receipts;
stage/collect cannot submit a job. The SDK owns protected input transfer and
terminal job observation, while the core authenticates collected guard receipts
before handing metrics to an evaluator. Default local and v1 APIs are unchanged.

### Operator contract

The protected backend options contain `image_identity`, `remote_namespace`,
`staging`, and `expected_backend_identity`. No proposal supplies these options.
An image identity is either an immutable OCI reference or a canonical existing
`.sqsh` file with independently approved SHA-256 and size. Runtime image files
have exact logical paths, sizes and hashes; the versioned cap is 21,000 entries,
1 GiB per file and 8 GiB total. Declared external assets have separate physical
remote paths and logical mounted paths, with finite file/aggregate bounds.
Image paths are not manufactured on the controller. System configuration paths
and `/usr` aliases are explicitly declared, never inferred from controller
`/etc` or symlinks. Broad `/sys` and broad device grants are unsupported.

The stage manifest distinguishes three path domains: controller input/output,
canonical physical remote storage, and unchanged logical job paths. Locally
uploaded inputs are readonly data; a direct executable such as Bubblewrap must
come from the immutable image or an independently pinned remote-existing file.
Remote-existing input bytes are verified, never uploaded or overwritten.
Readonly child overlays are retained over input/output ancestors; collection
excludes only those explicit readonly children. A new job's writable roots must
be fresh apart from those overlays. Collection never overwrites differing local
bytes. Failed or interrupted transfer is not authority to resubmit a job.

An explicitly declared logical root with a coherent, complete remote directory
inventory can use one readonly projection. Every relative file path, hash and
size remains bound; the SDK must reject missing, extra, aliased or changed files
before execution. Noncoherent physical layouts, such as logical model filenames
stored under hashed blob names, retain individual file mappings. File/ancestor
conflicts still fail closed. The existing limits of 256 projections and 32 MiB
for the complete serialized stage control remain unchanged.

### Runtime and scheduler admission

Legacy allocation profiles are explicitly operator-selected,
single-node/single-GPU Slurm physical ordinal or preserved CUDA zero. The
version-three scheduler CUDA-UUID policy and explicit version-four two-to-eight
GPU set policy are documented in
[trusted scheduler GPU identity](execution.md#trusted-scheduler-cuda-identity-explicit-opt-in).
MIG, arbitrary caller remappings and multi-node allocation remain unsupported.
Host/container interpreters, `srun`,
and scheduler cgroup policy have independent pins. The SDK authenticates actual
host allocation, job/step and device inode provenance, then replaces the fixed
device slot with the exact admitted device set plus required control/UVM nodes. Only it
sets CUDA visibility. The core does not assume `/dev/nvidia0` or weaken PID/net
isolation. A readonly sealed allocation record is distinct from trainer output.

The runtime worker checks image files and effective inner readonly input paths
after dataset/fold overlays, then executes the original argv without a shell.
When an allocation policy is present, its independently pinned
`container_python` starts that stdlib worker, independently of the trainer's
executable. The trainer may therefore use another explicitly inventoried
executable; its original argv is preserved through authentication and handoff.
Declarations without an allocation policy retain the legacy requirement that
the workload entrypoint itself be Python. No interpreter is guessed from the
controller filesystem, and neither path permits undeclared executables.
The whole recipe, provider, image, runtime-control and execution identities stay
bound throughout stage, submission and collection. Numeric scheduler identity
comes from authenticated SDK accounting and is joined to the collection and
allocation receipts; the SDK's friendly backend job name is not a numeric ID.

Remote feasibility preflight checks the provider-bound namespace's pinned
launcher, not the CPU controller's PATH. Local feasibility still requires its
local Bubblewrap executable. This distinction prevents a correctly prepared
remote run from failing before submission on a controller without Bubblewrap;
it does not bypass the allocated node's independent launcher authentication.

### Proof limits and cost

Local tests exercise genuine compilation, provider preparation, SDK store and
contract validation, wrapper rendering, binary stage/collection, metric parsing,
and idempotent resume. Their transport, scheduler and hardware observations are
explicitly synthetic; they do not prove a deployed image or GPU namespace.
The first worker startup and host interpreter dependency closure remain trusted
operator prerequisites. Native-specific model/source/checkpoint admission is
still additional. No hostile generated-code observation claim is made here.

Authentication intentionally rehashes bytes at each security boundary. Large
SQSH/model/runtime inputs can incur substantial repeated I/O; no unmeasured
performance or cached immutable-mount guarantee is claimed. Staging, execution,
cleanup and collection must fit the operator's existing bounded deadline and
resource envelope. This implementation does not launch jobs, expand budgets,
or grant final-data/model access.

## Explicit same-user-namespace remote execution

Discovery's existing local executor and authenticated remote v1/v2 paths keep
their defaults. An operator may opt into remote namespace declaration version
3 to request `authenticated-remote-sandbox-v3`. This is an execution protocol,
not a research technique, optimizer or bypass for failed feasibility checks.

Version 3 includes the version-2 controlled-input manifests (an empty mapping
is permitted for a workload with no controlled datasets), plus:

- `bootstrap_policy`: profile `mapped-zero-same-userns-private-proc-v1`, exact
  construction capabilities `[8, 12, 21]`, bounded cleanup, and independently
  pinned paths, SHA-256s and byte counts for Bubblewrap, overlay controls and
  selected-device kernel controls.
- `bootstrap_module_sha256`: the exact 21-module SDK bootstrap/reader closure,
  keyed by full module name. These operator pins must match the actual SDK's
  negotiated 38-module strict-control source manifest before submission.

All three tool/control paths must match exact `external_files` inventories and
be explicitly staged and projected read-only, including the Bubblewrap launcher.
Image-only `/usr` entries are not supported for these bootstrap inputs; a pinned
launcher can instead use an operator path such as `/operator/bwrap`. Declaring
an input's existence does not mount it or authorize its execution.
The SDK must support every v3 capability. The provider rejects an old SDK, a
different source closure, static additional device grants, missing controls,
or a cleanup allowance exceeding the operator's envelope before execution.

The trusted SDK constructor maps inner zero to the unprivileged job owner,
creates fresh private PID, mount and network namespaces within that user
namespace, and drops every capability before running the workload. Global
proc controls remain read-only; writable private process entries do not expose
an ancestor PID namespace. Only the allocated device and required support
devices are admitted. Hardware inspection reads selected-device kernel
metadata, not a broad GPU inventory.

The fixed read-only locator at
`/run/tao-remote/admission-locator-v3.json` refers to an immutable inherited
descriptor. Its admission belongs to the actual current child, not its parent.
The core runtime worker verifies **all** independently pinned source modules
before compiling any reader source; it never imports an ambient SDK package.
It then checks current-child admission, the host-bound public source-bundle
digest, exact worker argv, CUDA token and selected device inodes. The final
host-authenticated receipt separately binds scheduler, recipe, source, image,
control, namespace and workload identities. Legacy JSON device receipts are
not reinterpreted as v3 authority.

Preparation and dry-run are not runtime admission. Local CPU tests with
synthetic hardware do not establish GPU, scheduler, native-model or metric
success. Actual execution still requires independently measured image/runtime
inputs, current scheduler authorization, budget reservation, full feasibility
gates and ordinary terminal accounting. Changing any declaration or source
pin changes its execution identity; an existing uncertain submission is never
silently retried under a new protocol.

### Fixed checkpoint/resume child seals (explicit opt-in)

Ordinary bootstrap policy version 1 and its exact 21-module reader closure
remain unchanged. Bootstrap policy version 2 adds only
`checkpoint_resume: {path, sha256, bytes}`: an independently pinned, at-most
1 MiB manifest. This fourth control must have its exact staged external file
identity and a final read-only projection, distinct from the existing controls.
The profile remains `mapped-zero-same-userns-private-proc-v1`.

This opt-in requires SDK feature `fixed-checkpoint-resume-child-seals-v1` and
explicit capability negotiation with `checkpoint_resume=True`. Its exact reader
closure appends only `same_userns_h2` to the original 21 modules. Every source
pin is independently checked before any module is compiled. The child worker
selects this closure from its prepared policy, never from a bundle's untrusted
self-description. Ordinary capability negotiation does not gain the extra
module or feature implicitly.

The SDK owns the fixed parent/reference/resume lifecycle and independently
observes and seals each actual child. A parent record cannot authorize a fresh
branch interpreter. Core keeps the existing current-child record/locator checks
and binds the original parent receipt; branch contracts and sealed observations
are separate runtime evidence. This is not arbitrary command delegation,
checkpoint adoption, a retry service, additional scheduler permission or a new
resource allowance. The manifest declaration alone proves none of those events.

Core tests exercise policy, byte inventory, complete source closure, read-only
projection, capability refusal and normal compiler/provider/stage/collect
routing. Their simulated SDK transport and hardware are not deployed child-seal
or numerical checkpoint/resume proof. Those runtime proofs and complete
source/control regeneration remain prerequisites for operational use.

## Per-invocation trusted feasibility routing

This optional preparation route selects the fixed checkpoint/reference/resume
SDK profile only for the immutable base adapter's trusted smoke invocation.
Ordinary training, evaluation, confirmation, imports and static commands retain
policy 1 and the ordinary 21-module reader closure. There is no role inference
from command text and no mutable global namespace selection.

An already selected installed execution-provider plugin may inject an object
with `identity` and `prepare(TrustedFeasibilityContext) -> bytes` into
`SlurmDiscoveryExecutionProvider(trusted_feasibility_preparer=...)`. The matching
operator option `trusted_feasibility_route` is an exact object containing:

- `version: 1` and `profile: fixed-checkpoint-resume-child-seals-v1`;
- `preparer_identity_sha256` and a finite `preparer_source_sha256` absolute-file map;
- `checkpoint_module_sha256`, independently pinning the added SDK module.

Core does not discover or import a preparer from recipe text or file paths. It
checks the supplied bound method's source path and all declared source hashes
before and after preparation. The installed provider remains responsible for
authenticating its whole distribution, original harness, compiled bundle and
the exact numerical worker commands. Source-pinned Python running in the
controller is trusted code, not a hostile same-process isolation boundary.

The typed context carries the actual compiled bundle, original harness identity,
resolved argv/cwd/environment, measured compiled configuration, exact smoke
output and the existing durable attempt/deadline. Only the trusted-smoke gate
invokes this hook, after dependency-runtime resolution. The builder returns
canonical manifest data of at most 1 MiB; it cannot return a new command,
namespace, image, device set, timeout or scheduler request.

Core publishes the manifest once under the recipe's protected
`sandbox-manifests` directory, without overwrite. The derived namespace differs
only by the policy-2 checkpoint descriptor, independently pinned 22nd module,
and exact `materialized_bootstrap_inputs` checkpoint row. The three original
bootstrap tool/overlay/kernel inputs keep their existing external-inventory
requirements. An initial operator namespace cannot claim materialization.
The new manifest uses ordinary local authenticated staging and a read-only
final projection; it is never mislabeled as a pre-existing remote file.

The feasibility executor exposes `trusted_feasibility_routing_enabled`,
`prepare_trusted_feasibility(context)` and
`run_prepared_trusted_feasibility(preparation, argv, *, cwd, environment,
timeout_seconds)`. Wrapping providers must guard these explicit methods with
the same compiled-source admission used for ordinary execution, before and
after delegation. Generic attribute forwarding alone is not an admission hook.

One runner, authentication key, SDK state and ledger serve both profiles. An
explicit route uses ledger schema 6 and one authenticated finite capability
catalog; the ordinary capability metadata never changes to the last-used
profile. Common SDK modules, implementation provenance and cancellation
contract must agree. Each command binds its exact catalog entry and namespace,
while one authenticated per-attempt preparation rejects changed replay. An
existing schema-5 ledger is not silently migrated. Default configuration keeps
schema 5 and the original capability/reconciliation formats.

Reconciliation authenticates every persisted route and original deadline; it
does not rerun the builder or create a new budget. Existing controller-wide
reservation, physical-job/concurrency accounting, scheduler deadlines and
uncertain-submission fences remain in force. The three SDK roles occupy one
physical allocation, not three independently counted jobs. SDK success still
requires its independently sealed child identities and complete terminal proof;
the core preparation itself is not an SDK admission or numerical H2 result.

Tests cover real compiler/gate/staging/ledger paths with explicitly simulated
scheduler/hardware endpoints. Those tests do not establish native driver
compatibility, GPU execution, numerical checkpoint equality, or campaign
activation authority.

## Opt-in static evidence projection (protocol 15)

This change starts from clean `98885dabc2b28ada2046d73154fbc063170316e9`
in a separate worktree. It does not modify any previously issued research
capsule, provider grant, result, or source release. No new model/provider,
scheduler, native workload, or network execution is needed to test it.

The default remains the existing kind-based static evidence broadcast. An
operator may opt in through `ResearchEngine(static_evidence_projection=...)`
or the ordinary CLI's `research.static_evidence_projection` configuration:

```json
{
  "research": {
    "static_evidence_projection": {
      "version": 1,
      "role_surfaces": {
        "model_and_architecture_researcher": ["model"],
        "optimization_researcher": ["optimizer", "scheduler"]
      },
      "shared_record_ids": [],
      "maximum_bytes_per_role": 1048576
    }
  }
}
```

The example names existing generic roles and surfaces, not scientific
techniques. This is a context-allocation policy, **not** additional mutation
authority. Every requested surface must exist in the authenticated adapter's
`relevant_source_files`. The adapter's existing confined filesystem resolver
expands its patterns. Each source record is reauthenticated against its exact
source revision, path, bytes, and adapter attestation before its normalized path
is compared with those resolved sets. No excerpt, keyword, model decision, or
post-hoc result participates in routing.

Whole records are retained or excluded. Explicit shared IDs and all non-source
or unattested records remain shared. Authenticated source files not classified
by any declared surface are shared by default. Set
`include_unclassified_source: false` to omit that unclassified background from
explicitly routed investigation roles. This opt-in can reduce oversized role
requests without truncating source or selecting techniques. Required citations,
explicitly shared schema records and provenance parents still take priority;
unconfigured roles are unchanged. The audited omission reason is
`unclassified_source_omitted`. A file overlapping several surfaces remains
visible to every matching role. Unconfigured roles retain all otherwise
allowed evidence. Critic/planner/analyst/synthesizer roles cannot be narrowed by
this policy: their existing findings, counterevidence, and accepted-proposal
citation rules remain intact. Unknown surface names fail closed.

The complete incoming corpus still undergoes provenance and holdout checks
before routing or any dynamic/provider call. Existing kind allowlists and
REJECT/REDACT behavior still apply. Redaction never reintroduces the original
ID or content through the manifest. The original records and retrieval metadata
remain in the controller's store; projection is not a replacement record or a
summary. Every selected static record (including common records) includes its
available, kind-allowed static derived-record ancestry, whether selected by an
explicit upstream citation or by the shared/source policy. Direct dynamic
retrieval and existing downstream dynamic citation
routing are unchanged; registering all stored records on resume must not
mistake static inputs for newly retrieved evidence.

The raw final prompt merge receives the same central transitive-taint check.
Only named ancestry is restored from available records before that check, so a
safe parent hidden by source routing is not mistaken for missing evidence.
This closes reinsertion of an innocent-looking derived child through persisted
context references. A supplied finding that cites a now-tainted or unresolved
record is refused, even in REDACT mode: the engine does not rewrite its claim
or let opaque redaction create citation authority. Dynamic records unrelated
to the selected records are not added to the prompt. Restored static ancestors
count toward the static cap before the model call.

The positive exact-integer cap (at most 64 MiB) applies independently to each
role's selected static records, including common records and citation closure.
It counts canonical UTF-8 record bytes excluding only the existing volatile
`retrieved_at` audit field; no truncation or lexical dropping occurs. The cap
does not claim to limit total prompt, response, schema, or dynamic retrieval
bytes: existing independent transport and dynamic-query limits still apply.
The already-available cited-record closure is included in that preflight, so an
exceeded known static cap refuses before dynamic retrieval or model transport.
New dynamic results can introduce previously unknown static ancestry; that
expanded closure is checked again before model transport. The already-performed
dynamic query retains its independent query-budget charge in that case.

The complete per-role manifest records IDs, immutable content hashes, byte
counts, matched surfaces, inclusion decisions and reasons in
`PromptAuditRecord.static_evidence_projection`. Only its digest, policy digest,
and selected byte count enter the prompt. Omitted IDs are not added to citation
enums or context authority. The manifest must hash to its prompt binding on
load, including cache replay. Visible authenticated source IDs determine the
role-local maturity ceiling; a hidden source cannot unlock a source-backed
proposal. Original compiler mutation/immutable-field checks remain mandatory.

Policy contents enter the durable research protocol fingerprint. Manifest and
policy hashes enter exact request/cache identity. Ordering is canonical; raw
records retain their complete storage identity. Changed routing or byte caps
cannot silently reuse an old-policy prompt/response or controller run. Protocol
15 distinguishes the new audit and validation contract; a default-mode run does
not retroactively upgrade a protocol-14 grant.

This component does not implement refill, change generation diversity or
proposal quotas, authorize a scientific outcome, or widen any credential,
device, runtime, source, or evaluation boundary.

### Repository source display safety (protocol 20)

Before repository-source evidence is persisted or prompted, its provider now
quarantines credential-like text using a deterministic, versioned display
projection. The general credential scanner is unchanged. Python syntax only
enlarges removal to complete statements/defaults/docstrings; it never exempts
annotations or documentation. Credential-labelled literal values are checked
with the same structured-field semantics, including multiline strings. Private
key blocks are removed through their end or EOF; ambiguous labelled source or
remaining scanner matches cause whole-excerpt quarantine. The complete displayed
text is checked again. No raw credential value enters projection metadata.

The raw source bytes and their adapter attestation remain unchanged. A projected
record carries a strict `source_display_projection` declaration in its existing
`structured_finding`: protocol, original line count, removed line numbers, and
display digest. Authentication rereads the pinned raw blob and recomputes the
exact display and metadata. A fabricated excerpt, omitted/tampered projection,
changed source, or removed original holdout taint fails closed. The projected
excerpt is never represented as the attested raw file. Clean source records
remain byte-identical and retain ordinary source authority.

Quarantined records are ordinary context only: they do not independently unlock
source-backed maturity/capability claims, even when their provenance validates.
Compiler patch authorization continues to use unmodified source hashes. Raw
holdout taint is retained before quarantine, so removing a credential-like line
cannot make final-result content selection-safe. Opaque user evidence is not
implicitly sanitized, and persistence/provider guards remain mandatory.

This collection-time display safety is separate from the whole-record role
routing above. The provider identity binds the display algorithm; protocol 20
invalidates earlier request/campaign identities. Use a fresh campaign: do not
rewrite stored evidence or silently resume a protocol-19 campaign under these
new semantics. No active native profile is retrofitted by this generic change.

## Explicit physical GPU mapping profile

The legacy allocation policy remains unchanged. Scheduler GPU indices must not
be interpreted as Linux device minors under the new opt-in profile. No existing
namespace, source pin, execution receipt or campaign is silently migrated.

Only a version-3 remote namespace may declare allocation policy version 2,
`slurm-nvml-physical-uuid-v1`. Its existing allocation fields are retained, with
an additional `physical_mapping` record containing exact complete `slurm.conf`
and `gres.conf` path/hash/size declarations, a physical GPU count from 1 to 64,
an absolute NVML library path, and a 1–30-second mapping limit. These are public
prospective controls, not evidence that a host, library or GPU has been admitted.
The SDK independently authenticates configuration, current full physical NVML
inventory and device observations; core does not call NVML or inspect remote
hardware locally.

The SDK capability getter receives `physical_gpu_mapping=True` only for this
explicit profile. The profile's feature and independently pinned
`tao_sdk.platforms.slurm.allocation_nvml` source are required before staging.
Ordinary legacy getters retain their original keyword shape. Capability version
3 and the existing two-route catalog format remain unchanged; all capability
identities bind their actual module sets and mapping policy.

Reader module order is deterministic:

| Allocation / bootstrap policy | Ordered reader closure |
| --- | --- |
| Legacy / ordinary | Original 21 modules |
| Legacy / checkpoint-resume | Original 21, then `same_userns_h2` |
| Mapped / ordinary | Original 21, then `allocation_nvml` |
| Mapped / checkpoint-resume | Original 21, then `allocation_nvml`, then `same_userns_h2` |

The standalone reader's optional `allocation_policy` argument is an independent
input. It must equal the protected bundle contract before any source compiles.
Bundle metadata cannot select a broader closure by itself. Existing ordinary
and checkpoint calls remain valid without this argument. External fixed-source
helper packages must be explicitly regenerated to bind the new worker, mapped
policy and exact 22/23-module closure before using the new profile.

The mapped receipt retains the scheduler index in `physical_selector`, retains
the incoming numeric token in `scheduler_cuda_token`, and uses a complete
physical GPU UUID as `runtime_cuda_token`. Its exact `resolved_device` carries
the profile, device name, major, minor, canonical PCI BDF, full UUID and evidence
hash. The unchanged independently sealed current-child mechanism supplies
authority; these fields alone do not. Core checks the kernel BDF/UUID/minor and
actual selected character-device inode against that resolved identity rather
than deriving `/dev/nvidiaN` from the scheduler index. Numeric, abbreviated and
MIG runtime tokens are refused for this profile.

Mapped ordinary/H2/ordinary commands retain one original runner, ledger, route
catalog and deadlines. Each H2 role still requires its own current-child seal;
this profile adds no child delegation or parent-seal reuse. Host mapping config
paths do not create blanket application mounts. Scientific plans, metrics,
checkpoint selection, budgets and final-test policy are unaffected.

CPU tests use explicitly synthetic transport/hardware records to exercise core
construction, staging, receipts, restart accounting, source-loader refusal and
device identity checks. Those tests do not establish deployed Slurm/Pyxis/NVML
compatibility, CUDA execution, or permission to activate any campaign.

## Trusted scheduler CUDA identity (explicit opt-in)

The allocation policy `version: 3`, profile
`slurm-cuda-visible-uuid-v1`, delegates GPU selection to the trusted scheduler
and administrator launch environment. It is not independent proof of a global
Slurm-index-to-Linux-minor mapping. The existing ordinal policy and
`slurm-nvml-physical-uuid-v1` full-node count, ordering and MIG checks are
unchanged.

The new policy retains the original nine allocation fields and adds exactly:

```json
{
  "cuda_mapping": {
    "trusted_scheduler_selection": true,
    "cuda_library_path": "/usr/lib/libcuda.so.1",
    "nvml_library_path": "/usr/lib/libnvidia-ml.so.1",
    "maximum_seconds": 20
  }
}
```

These paths are illustrative declarations, not authenticated site facts.
Paths must be canonical, absolute, bounded, distinct non-covering public paths.
The duration is an exact integer in 1–30 seconds within the existing original
job deadline. The SDK independently authenticates the actual administrator
libraries and scheduler context. No declaration or capability query initializes
a GPU.

Only namespace version 3 may opt in. Existing protected backend-option and
CLI/config parsing reaches the same namespace validator; no recipe-level switch
or ambient default enables this profile. The SDK capability call uses
`trusted_scheduler_gpu_mapping=True`, never simultaneously
`physical_gpu_mapping=True`. Source closure is the original 21 modules followed
by `allocation_nvml`, `allocation_cuda`, and, only for the existing trusted H2
route, `same_userns_h2` (23 or 24 modules). Every source hash and the independently
supplied policy is checked before compiling any bundle source.

The host captures the original scheduler `CUDA_VISIBLE_DEVICES` and
`CUDA_DEVICE_ORDER`; absent order remains null, and explicit FASTEST_FIRST or
PCI_BUS_ID is preserved. The sealed receipt additionally requires
`selection_authority: delegated_scheduler_selection` and
`scheduler_cuda_device_order`. Original scheduler visibility is not a
caller-selected device grant. Caller sandbox overrides of either CUDA variable
are refused for this profile. The actual runtime CUDA token is a full GPU UUID,
joined to the independently authenticated selected PCI identity and current
device inode/major/minor. Partial UUIDs, MIG identities, missing authority fields,
and cross-profile records are not admitted.

The new profile does not change recipe/source/configuration identity, model or
resource constraints, current-child seals, H2 reference/resume terminal proofs,
the single durable capability catalog, idempotent reconciliation, deadlines,
concurrency, reservations or accounting. Ordinary/H2/ordinary still uses the
same runner and ledger; each role requires its own genuine current-child seal.

Local tests use explicit scheduler/OS/hardware stand-ins. Their success is a
core protocol compatibility result, not GPU, training, capacity or allocation
admission.

### Exact single-node GPU sets

Allocation policy version 4 opts into `slurm-cuda-visible-uuid-set-v1` with an
explicit `device_count` between two and eight. It retains the version-three
`cuda_mapping` contract and requires the SDK's matching negotiated feature.
The requested scheduler GPU count, contract count, and resolved device count
must agree; version-three callers remain single-GPU.

The host captures the complete scheduler token order, resolves every CUDA UUID
and PCI identity, and independently joins each to NVML's device minor. Duplicate,
missing, extra and MIG devices fail closed. The authenticated receipt contains
an ordered set of scalar device identities plus its digest. Constructor, gate
and runtime worker each verify the exact device-node and readonly proc subtree
set. Only the authenticated set sets child CUDA visibility. No arbitrary UUID
grant or multi-node profile is implied.

Device admission is not framework compatibility or distributed-training proof.
Typed workload environments must retain approved image runtime settings (for
example, a required CUDA forward-compatibility library path when the image
entrypoint is disabled). A functional check must actually initialize PyTorch,
perform distributed optimizer steps, and compare fresh-process checkpoint
continuation; CUDA enumeration alone cannot establish these properties.

## Optional installed-source authentication batches

`CommandTrainerAdapter.read_authenticated_sources(paths)` returns an immutable,
ordered tuple of the existing `(bytes, SourceEvidenceAttestation)` pairs.
`verify_source_evidence_batch(pairs)` validates every claim, including conflicting
claims for duplicate paths. The runtime-checkable `TrainerAdapter` protocol and
its singular APIs are unchanged. Git and custom adapters retain the singular
implementation.

An eligible installed-source call performs two complete manifest-v2 hashes,
independent of record count. Traversal is descriptor-relative and errors refuse
the entire call. Selected regular files use no-follow opens, bounded exact reads,
and stable device/inode/mode/owner/link/size/mtime/ctime identity. Both scans bind
the full execution tree, root ancestors, dataset exclusions, adapter fingerprint
and revision. No attestation is returned before the closing check succeeds. No
cache or reusable authorization handle survives the call. This is a checked read
transaction, not a filesystem lock or an immutable snapshot supplied by the OS.

The semantic manifest remains unchanged: normalized JSON/YAML adapter descriptors,
owner-executable bits, confined unselected symlinks, declared dataset exclusions,
and deterministic ignored runtime caches. Selected symlinks are never admitted.
The batch is bounded by the existing source file/count/byte limits; duplicate
paths preserve output order but share only the call-local physical read. The
traversal also uses the existing fingerprint entry bound.

Known dataset/cache selections outside execution-manifest membership raise
`BatchSourceNotApplicable` before source-byte reads. Generic evidence collection
may use the existing singular API for precisely that outcome. This preserves
legacy attestations; it does **not** claim excluded bytes are execution-manifest
members. Drift, traversal errors, symlinks, replacements and other integrity
failures never trigger fallback. As in the singular API, `PurePosixPath` normalizes
leading `./` and repeated separators; absolute paths and `..` remain invalid.

Only the exact stock installed-source adapter and its genuine bound batch method
receive the optional evidence fast path. Record IDs, provenance, exact source
bytes, display-quarantine recomputation, raw holdout taint, and maturity rules are
unchanged. Quarantined records still cannot independently authorize source-backed
maturity. Collection validates against its own call-local authenticated buffers;
later evidence validation and maturity checks start fresh batches. Legacy
`fail_on_invalid_attestation=False` remains singular per-record reporting.

The tests assert two full snapshots independently of record count, exact
singular/batch identities, and adversarial failures. This is not an end-to-end
performance measurement. No external blind-boundary or live native campaign is
adopted by this change.
