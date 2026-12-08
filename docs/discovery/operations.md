# Status, resume and recovery

[Documentation](../README.md) · [Discovery quickstart](../discovery-mode.md)

This reference covers the configuration and operating contracts for status, resume and recovery.

## Persistence, inspection, resume, and export

### Recovering a pre-submission timeout

With a recovery-capable TAO SDK, a timeout in the read-only partition-membership
lookup is `SubmissionDeferred` only when the durable launch fence proves that
`sbatch` was never attempted. The SDK keeps the original request pending. The
controller retains its optimizer recommendation, command, reservation and
absolute deadline, and exits with status 75. An ambiguous `sbatch` failure is
**not** this condition: it stays fenced until the original launch is reconciled.
Authentication failures, invalid placement and ordinary training errors do not
become automatic submission retries.

An authorized resume retries the same request:

```bash
python -m tao_automl resume --config discovery.yaml --execute --recover-submissions
```

For unattended hosting, wrap the public CLI in the durable supervisor:

```bash
python -m tao_automl.discovery.supervisor \
  --state-directory /absolute/run/controller-hosting \
  --max-restarts 3 --backoff-seconds 30 \
  --deadline-epoch <approved-absolute-epoch> \
  -- run --mode discovery --config discovery.yaml \
     --workspace /absolute/run/workspace --execute
```

The retry limit and absolute hosting deadline are operator-selected and survive
process restarts. Only dedicated deferred-submission, queued-deadline,
known-job observation and authenticated terminal-interruption signals (75), and completed-training
evaluation-continuation (76), initiate a
fresh controller process with `resume --execute --recover-submissions`. Successful
completion is cached; rerunning the supervisor does not start another search.
Include controller CPU time and retry capacity in the approved envelope.
`--max-restarts` accepts an explicit nonnegative signed-64-bit integer; it is
not capped at 100. Size it for the whole configured workflow: controller
allocation rollovers, authenticated training continuations, queued observations,
evaluation continuations and bounded transport recovery can all spend retries.
Parallel worker searches do not make these counters per-recipe. The finite
absolute deadline remains independent, and every resumed stage still obeys its
compute, job and concurrency budgets. A larger retry allowance authorizes none
of those limits to increase.

The selected capacity is part of the immutable supervisor binding. Changing it
on an existing state directory is refused, including after completion. An
approved hosting extension must first reconcile exclusive controller ownership,
preserve the predecessor journal and spent retries, retain all live workers,
and record the changed capacity in a versioned successor. Never delete/reset
the old counter or blindly retry a non-retryable scientific or security failure.

`--slurm-requeue` can requeue the current numeric controller job, using
`scontrol`; the same script and durable state must be available after requeue.
The batch script must permit requeue, and the controller needs the scheduler
client or an operator-owned authenticated proxy. Optional `--controller-module`
selects a trusted installed hosting entry point, never an LLM-generated command.

For controllers that can outlive one SLURM allocation, additionally set
`--slurm-requeue --rollover-margin-seconds 120`. The supervisor reads the
scheduler's `SLURM_JOB_END_TIME`, stops its owned local controller process group
before that time, persists a waiting transition, and requests requeue. It does
not cancel separately submitted training jobs. The next scheduler incarnation
uses public resume to reconcile the same requests, checkpoints and brain journal;
completed training is collected, not resubmitted. Worker deadlines and scientific
budgets are never extended. Rollover uses the same bounded restart allowance and
absolute hosting deadline as submission retries. Include **all** possible host
allocations in the CPU envelope. Use a backoff at least as long as the run's stage
lease (for example 310 seconds for a 300-second lease), and an allocation long
enough for that backoff plus useful progress and the handoff margin.

With rollover enabled, a dedicated retryable CLI exit uses the current healthy
CPU allocation when the original end time leaves room for backoff, the handoff
margin and at least 60 seconds of work. It records `controller_retry_local`,
cleans up the exited controller's local process group, then uses the same public
resume path. This does not renew deadlines, release reservations, increase retry
capacity or bypass worker reconciliation. Planned wall-time handoff still
requeues the same scheduler job.

Scheduler-client acknowledgement has its own 45-second outer bound; an
authenticated transport proxy should use a shorter timeout. Timeout cleanup
terminates that owned client process group, including local SSH descendants.
An absent or nonzero acknowledgement is recorded as uncertain, not proof that
requeue failed. The durable waiting/incarnation fence is retained and the host
returns the deferred status without starting another child or submitting a new
job. Reconcile the same scheduler job: it may already be pending or running in
its next incarnation. An unavailable scheduler cannot be treated as proof of
terminal state or as permission to reset the journal.

For sites that reach the scheduler over SSH, the optional stdlib-only
`tao_automl.discovery.slurm_controller_requeue` transport makes retries safe at
that boundary. A trusted site proxy calls `request_over_ssh` with the same typed
request (job ID, native restart count, supervisor directory/policy binding and
hosting deadline) and a pinned copy of this module on the login host. This is an
operator deployment choice; the default supervisor and ordinary HPO are unchanged.
The endpoint validates ownership and the supervisor's waiting transition, then
locks and durably records an intent for that job/incarnation **before** issuing
one native requeue. Transport retries revisit that receipt rather than repeat a
bare `scontrol requeue`. An accepted receipt or an advanced native restart count
resolves a replay without another mutation, including after acknowledgement loss.
Retries have a total bound below the supervisor's 45-second outer timeout.

This does not make an ambiguous native scheduler RPC safe to repeat: an issued
but unresolved RPC remains fenced for reconciliation. Nor does it submit a new
controller, renew a deadline or reset retry capacity. Verify deployment with a
short native job that saves actual training state, injects a transport timeout,
automatically requeues the same ID, resumes training and advances to evaluation;
also replay the accepted request and confirm zero further native mutations.
Version the proxy/module and retain receipts when upgrading an existing host.

An already completed fit can also expose a serialization mismatch between a
logical training coordinate and a checkpoint's physical coordinate (for example,
after changing batch size at a preserved epoch boundary). Do not rewrite the
training config/checkpoint or weaken the frozen evaluator's identity checks.
Discovery `resume --execute --evaluation-config-repair repair.json` accepts an
explicit `EvaluationConfigRepairPolicy`. Each target binds one recipe/execution,
original config, completed training request, checkpoint bytes and metadata, and
unchanged evaluator fingerprint. Only adapter-declared, immutable training-budget
paths (`max_steps`/`max_epochs`) may be projected to exact checkpoint-bound values;
search parameters, model/data/metric fields and final-test evaluation are excluded.
An operator may also declare `training_only_omissions` on a target: exact dotted
`path`, canonical `value_sha256`, and a reviewed `reason`. Use this only when
source inspection proves a training-only scalar is absent from, and not consumed
by, the pinned evaluator. The path must be explicitly immutable in the adapter;
subtrees, HPO parameters, model identity and training-budget fields cannot be
removed. This is not automatic filtering of unknown keys and must not be used
to hide model, data, split or metric incompatibilities. The original training
config and checkpoint remain unchanged. Empty omission lists preserve existing
policy hashes, and exports retain the separate projected evaluation config.
The separate evaluation config is immutable and replayed idempotently.

For an existing failed evaluation, additionally bind its exact terminal request.
The original dispatch, output, negative result and costs remain intact. Authenticated
completed-training recovery then reserves its existing bounded evaluation-only
continuation, subtracting both prior commands' consumption; it does not retrain,
renew the old deadline or grant more compute. A prospective target may instead
correct the first evaluation of an exact already-completed checkpoint. Policies
are operational records, not research evidence, and cannot reopen a finalized
workflow. Ordinary evaluation failures remain non-retryable without this exact
authority. This narrow repair currently supports exploration micro/full HPO,
not confirmation or final evaluation.

The batch script must preserve `SLURM_JOB_ID`, `SLURM_RESTART_COUNT` and
`SLURM_JOB_END_TIME` for the supervisor and keep credentials available across
requeues. Do not delete its private credential sidecar on every batch `EXIT`;
clean it up only after the hosting record is terminal and no continuation remains.
An absent/expired allocation end time fails closed. Rollover is opt-in; it does
not change ordinary HPO or local supervisor behavior. Do not shorten a running
allocation underneath its recorded end time without separately arranging a safe
handoff. Unexpected hard kills still require ownership reconciliation.

Remote recovery also preserves the original training invocation when collected
checkpoints appear before the HPO completion receipt is committed. A collected
checkpoint is not permission to rewrite that invocation into a new resume
command. The original protected preparation is rebuilt and authenticated, then
the runner adopts its existing allocation and returns its measured result. This
applies to screening/full HPO and confirmation; local checkpoint resume is
unchanged. Never classify a command-identity mismatch as evidence that a training
technique failed without investigating its retained execution receipts.
The runner's completion-only lookup can return an authenticated terminal result
after its original deadline without submitting anything or changing that
deadline. Unfinished evaluation still needs valid execution authority; completed
training does not renew the expired attempt's permission to launch another job.

For queue-allowance-enabled screening/full-HPO attempts, there is one narrow
automatic continuation: exactly one completed training command, authenticated
checkpoint and allocation receipts, no prepared evaluation command, and measured
training cost below the original shared compute budget. The runner records the
retirement and the CLI exits 76. Public resume settles only the old job-count
lease, retains the live HPO resource reservation, and reserves a distinct
`<original-attempt>-evaluation` lease. The new deadline and command cap subtract
the original training's measured allocation elapsed. The final trial outcome
includes that training cost exactly once; the old request, deadline, checkpoint,
recommendation, source and configuration stay unchanged. No training is allowed
in this continuation, and a continuation cannot create another continuation.
Its additional job-count reservation must fit the global cap. This original
expired/no-launch path applies to recipe HPO, not confirmation/final-evaluation
phase attempts; the distinct interrupted-evaluator path is described below.

An explicitly retired `NeverSubmitted` evaluation is also eligible, provided
there is exactly one completed training command and one authenticated zero-cost
no-launch receipt under the same original deadline. This requires the existing
operator retirement procedure first; an empty scheduler ID alone is insufficient.
The completed-training preparation must then be replayed to authenticate its
checkpoint and create the version-2 continuation proof before the controller
settles the old lease. Preserve the failed SDK record and both original requests.
This is an explicit recovery path, not an automatic retry of a terminal SDK error.

Reattachment to an authenticated Pending or
Running allocation does not consume `max_resume_attempts`: it only observes the
same job under its original deadline and reservation. Submission recovery,
ambiguous-launch recovery and failed terminal-evidence retries remain bounded.
This distinction prevents routine controller rollovers from exhausting a
healthy long-running job's failure-recovery allowance. Legacy counters are
retained, not reset.

### Recovering loss of scheduler observation

A controller also needs backend identity before it can reconcile existing work.
If three read-only identity lookups cannot obtain an identity, the dedicated
`DeferredBackendIdentityError` emits CLI 75, allowing the same bounded supervisor
backoff and public resume. This is not authentication: no scheduler operation is
authorized until a later lookup succeeds and matches both the configured and
persisted identities. Missing identity APIs and observed identity mismatches
remain fatal. Existing reservations, requests, terminal evidence and deadlines
are retained; temporary identity loss does not justify using an old cached
identity, changing clusters, zero-settling work or submitting a replacement.

A transient unknown status or failed status query for an authenticated, already
submitted job is not evidence of failed training or permission to submit again.
Before its original deadline, a nonterminal request with a recorded backend
identity and no cancellation or accounting fence emits the dedicated
`DeferredObservationError` (CLI 75). Its reservation and original request remain
unchanged. The supervisor's existing finite retry count, backoff and absolute
hosting deadline bound automatic controller retries.

Public resume reauthenticates the backend and reconciles the same SDK job.
`--recover-submissions` skips already-submitted uncertain requests: it does not
call `create_job`, spend a submission-retry slot, renew a deadline, infer zero
cost, or cancel a worker. Reconciliation must recover a verified status before
the workflow proceeds. Persistent uncertainty after the original deadline,
ambiguous launches without a confirmed submission, cancellation uncertainty,
incomplete terminal accounting, and changed authority remain fail-closed.
Read-only terminal reconciliation is still allowed after expiry; execution is not
renewed. This is distinct from retrying a terminated training allocation.

### Recovering terminal timeouts and preemptions

An ordinary baseline/micro-HPO/full-HPO training timeout or preemption, or a
resumable independent confirmation fit over an explicit split, exits the CLI
with retryable status 75 only after terminal outputs and complete resource
accounting have been collected **and** a compatible latest-progress checkpoint
has been sealed. The supervisor then uses public resume: consumed resources are
settled and a new physical attempt requires its own budget reservation. It writes
to a separate output directory, resumes the sealed full-state checkpoint (never
metric-best), and retains the same scientific trial identity and training horizon.
Original deadlines, partial outputs, costs and negative results stay immutable.

A controller-authenticated dispatch record is published before execution. If
the controller dies after terminal accounting but before sealing progress, the
next process first replays that exact terminal command read-only. It cannot
silently start a fresh fit or overwrite the interrupted output. Successful
completion records point to the actual physical output, including on cached
replay and later checkpoint promotion.

Read-only terminal/completed receipt lookup remains valid after the original
command deadline. It does not renew execution authority: an expired attempt
still cannot launch another command, and subsequent evaluation or fitting
requires the appropriate remaining or separately reserved authority.

This handoff does not classify arbitrary exit code 2, uncertain jobs, user
cancellations or trainer errors as retryable. Missing/incompatible progress,
uncollected controller-cancellation outputs, terminal-only confirmation policies
without independently proven full-state resume, and generated-fold retries whose
partition command has a separate resource lineage remain fail-closed;
this mechanism is not permission to turn them into fresh scientific runs.

### Isolating standalone evaluation attempts

Standalone trial, checkpoint-only, exploration-fold, confirmation and final
evaluators journal their physical command before execution. A terminal
timeout/preemption or authenticated nonallocation retains the exact dispatch,
checkpoint identity, resource receipt and partial output. A separately authorized
logical attempt writes into a new evaluation directory and receives a distinct
sandbox identity. It cannot overwrite a failed evaluator's output or infer
metrics from those partial files. Completed training and completed split results
remain reusable through their existing authenticated receipts.

If the controller dies before interruption recording, a new process first looks
up the old physical command read-only. Unpublished atomic-write temporaries are
retained but never used as authority. Missing terminal evidence blocks a new
evaluation; it is not treated as zero work. Completed replay launches no command.
Unjournaled nonempty evaluation outputs from an older release are not silently
adopted: complete that in-flight command with its original release, or use an
explicitly reviewed migration. Already authenticated completed results retain
their normal replay behavior.

Output isolation does **not** by itself authorize an automatic retry. With
queue-allowance execution enabled, a completed fit followed by exactly one
allocated evaluator timeout/preemption can receive one version-3 continuation:

- The runner authenticates the completed fit and journals the exact intended
  evaluator before its first submission. Existing commands without that prior
  authority cannot be retroactively enrolled.
- Both commands must have complete terminal resource receipts, the evaluator
  must be a timeout/preemption (not cancellation, node failure, arbitrary error
  or uncertain state), and their combined cost must leave positive compute in
  the original execution envelope. A timeout that consumed the entire envelope
  cannot be retried under this policy.
- CLI status 76 requests public resume. The controller reserves **one** new
  physical-job slot. A shared HPO parent stays reserved, including its sibling
  trials. For standalone baseline/explicit-split confirmation, the original
  commands are paid once and only the unused original reservation is admitted
  for the continuation. Unknown positive resource dimensions prohibit that
  standalone transfer; they are never converted to zero.
- The new command cap and logical deadline subtract both prior commands' actual
  allocation elapsed. Scientific results retain all three costs; incremental
  settlement excludes only authenticated, already-paid amounts. Checkpoints,
  old requests, deadlines, output directories and negative evidence remain intact.
- Pre-submission intent lets reconciliation recover a controller death before
  interruption sealing without executing work. The evaluator must still recover
  the exact old terminal receipt, reauthenticate its input checkpoint and seal
  the old output before using the new physical namespace. Completed replay
  launches nothing.

This covers a single standalone evaluator after an ordinary baseline/HPO fit or
independent explicit-split confirmation fit. It does not enroll checkpoint-only
evaluation, multiple exploration-fold evaluation, generated confirmation folds,
terminal-only confirmation selection, or final-test evaluation. A continuation
cannot spawn another continuation. Global compute, submission, concurrency and
hosting limits still apply, as does the supervisor's finite restart policy.
No scheduler failure is converted into a metric or a scientific rejection.

### Recovering a never-started scheduler deadline

The prospective `authenticated-terminal-allocation-census-v6` profile also
supports root-only `NODE_FAIL` and `BOOT_FAIL` before allocation. Both SDK and
controller independently require complete duplicate-inclusive history, exact
submission identity/window, no start/node/steps, and zero allocated CPU, GPU
and elapsed time. A scheduler state alone is insufficient. These failures use
the same separately budgeted continuation and exit-75 supervisor recovery;
their original cause remains in the receipt and failed-attempt lineage.
V5 and earlier profiles are unchanged. Selecting v6 requires a new explicit
execution contract and matching SDK capabilities, not relabeling old receipts.
Allocated node/boot failures are not automatically retried by this exception.

SLURM `--deadline` is an admission constraint, not just a timer: a queued job
can terminate as `DEADLINE` when its requested runtime no longer fits before
that deadline. A 72-hour request with a 24-hour queue allowance is therefore
not guaranteed to remain schedulable for 96 hours. Size queue allowances from
the site's queue behavior; a retry does not improve priority or guarantee a slot.

For allocated node failures whose cancelled cleanup writers have unknown exit
codes, see [explicit allocated-node-failure recovery](operations.md#adr-allocated-node-failure-recovery).
That separately authorized path preserves the full resource charge and permits
only one budgeted evaluation-only retry after authenticated completed training.
Strict legacy accounting and the SDK source binding are unchanged.

With explicitly selected terminal-census-v5 accounting, Discovery distinguishes
this from a trainer failure only when the complete authenticated history proves
one never-allocated `DEADLINE` root, no execution/steps, and zero resource usage.
It retains the terminal job, original deadline and negative evidence, and exits
75 so the supervisor can resume. Reconciliation settles that attempt before
a new logical attempt reserves its own compute and physical-job capacity.
The original job is never requeued, rewritten, or granted a longer deadline.
Global job/compute limits and the original hosting deadline/restart allowance
still apply. Ordinary errors, allocated failures, cancellation and incomplete
or ambiguous accounting do not gain this recovery permission.

For a standalone submitted reservation with no child work, that complete
never-allocated census releases its measured-zero CPU/GPU/wall-time reservation.
The failed outcome, terminal receipts, and charged job slots remain; dimensions
without scheduler evidence retain their conservative charge. The settlement is
persisted separately as non-selection accounting evidence and is idempotent on
resume. Parent/shared HPO reservations and mixed completed/interrupted work do
not receive this narrow release, and previously settled charges are not rewritten.

Allocated timeout/preemption recovery also distinguishes a reservation from
measured consumption. A live standalone training/evaluation reservation can be
settled at its authenticated CPU/GPU/wall-time usage when the complete terminal
command census covers the attempt. A flat HPO parent can use the same accounting
only when every submitted zero-cost trial lease is covered, including completed
sibling trials. Counting just the interrupted trial would incorrectly discard
earlier work. Nonterminal siblings fence recovery; missing receipts, nested
allocations, LLM/local-work children and other unsupported trees retain the
conservative full-reservation charge. Hash-mismatched receipts and measured
overruns remain hard failures, not permission to extend the budget.

The non-selection `scheduler_terminal_usage_settlement` record binds exact
request/receipt identities, the original reservation and measured settlement.
Unknown resource dimensions retain their reserved amounts. Submitted job counts
are not refunded, and a retry still needs a new reservation within the unchanged
global and per-recipe envelopes. This applies only to live reservations: old
conservative settlements remain immutable and cannot become retrospective
credits. Replaying an already-settled attempt is a no-op.

Resumed HPO retains completed trials in its cumulative scientific result. It
must not bill those commands again when their earlier interrupted HPO parent
was already settled from a complete terminal census. Version-2 settlement
records retain per-command measured costs. The later settlement excludes an
earlier cost only when the durable failed-parent charge, request identity,
scheduler receipt hash and retained command-phase measurements all agree, and
the trial's resource total is a complete sum of those command phases. This
also covers a reused training phase followed by a newly executed evaluator.
The non-selection `hpo_prior_usage_exclusion` record explains the deduction;
earlier charges, job counts, metrics and checkpoints remain unchanged. Missing
phase projections, legacy settlements and ambiguous scopes retain conservative
accounting. Conflicting command identities or duplicated physical commands
fail closed. No measured-replay check substitutes for observing a live resumed
HPO timeout through its final settlement.

With sequential remote gates, a failed required static/focused check leaves the
future smoke reservation unsubmitted. Its complete skipped report settles that
reservation at zero without charging unused job slots. Started or ambiguous
runtime work does not qualify. The failed prerequisite and its actual consumed
resources remain in the ledger; previously settled conservative charges are not
rewritten. Recovery authenticates the same retained phase/report and allocation.

Legacy baseline failures recorded before this distinction are retained in
quarantine. Resume may pass over one only after matching its exact training
request and resource-receipt hashes to independently validated zero-allocation
evidence, verifying it contains no metrics, curves or checkpoint, and confirming
its original budget settlement. The recovery decision is persisted separately;
the retry uses a separately authenticated stable execution namespace so the old
evaluator result cache is retained rather than overwritten or replayed forever.
Completed feasibility gates remain reusable, and no negative record is deleted.

Resume reconciliation authenticates sealed terminal accounting without collecting
every historical output again. This avoids restart time growing with the total
checkpoint bytes ever produced. Unsettled/uncertain rows still require scheduler
reconciliation. Actual consumers still authenticate staged worker outputs and
checkpoint bytes before evaluating, loading, committing or exporting them; a
cached terminal row is not permission to trust modified checkpoint contents.

The read-only backend identity lookup has three bounded attempts when the SDK
raises or returns an empty identity (for example after an SSH/RPC timeout).
A returned identity that differs from the ledger binding is rejected immediately;
it is never retried until a convenient answer appears. This does not retry job
submission or other scheduler writes. If all three reads fail, recovery stops
with the original work and accounting intact. A separately authorized hosting
continuation must preserve the stopped supervisor record, original execution
workspace, SDK binding and remaining hosting envelope.

SLURM time limits have minute resolution and round seconds upward. A compatible
SDK must round strict execution caps down to whole minutes and leave submission
headroom before the fixed deadline; otherwise a near-deadline job can be rejected
as an invalid time limit. Less than one usable scheduler minute fails before
submission. This is not additional GPU allowance or permission to update the SDK
source capability of an existing ledger. Deploy an SDK change in a fresh,
authenticated execution workspace; retain the original SDK for existing work.

An unclean host death while a child is running is not proof of quiescence: the
supervisor stops for ownership/scheduler reconciliation rather than duplicating
that controller. Retry exhaustion, an expired request without the narrow
completed-training continuation above, a changed source
capability or incomplete accounting also stops recovery. Older SDK records
already terminalized as `Error` are not silently converted into pending work;
they require a separately reviewed recovery transition. Do not delete ledgers,
reset optimizer state, relabel uncertain launches, or renew deadlines to force a
resume.

For a legacy terminal `Error`/`Canceled` record that never crossed the launch
fence, an operator can explicitly retire that exact request before resuming:

```bash
python -m tao_automl resume --config discovery.yaml --execute \
  --retire-unsubmitted <exact-request-sha256> \
  --retirement-reason "Reviewed pre-submission transport failure"
```

This requires the original authenticated SDK capability, matching contract and
deadline, no launch token, no attempted/uncertain submission, no scheduler ID or
retry history, and a terminal SDK record. It produces a signed `NeverSubmitted`
receipt: zero allocation cost is proved from the durable fence, not guessed from
missing `sacct` rows. The original SDK record and deadline stay unchanged. Normal
logical-attempt recovery settles earlier commands using their actual receipts
and reserves a new attempt within the remaining budget. Any evidence of a
possible launch refuses this transition. Repeating it is idempotent.

Resume retains the originally persisted representation of cited evidence when
fresh inspection has the same semantic content hash but a newer retrieval time.
It still authenticates the proposal, research call and citation closure, and
rejects changed content. Durable-store integrity failures stop execution instead
of becoming scientific recipe failures. An occupied concurrency slot is likewise
a control-plane reconciliation condition, not evidence that the cumulative
compute budget is exhausted; it cannot authorize another submission.

Operator-owned formatting, static-analysis and focused-test commands may declare
`automl.feasibility_gates.policy.tool_environment`, a map of credential-free
string values. Use it for the trainer image's required library paths and
explicit check-tool settings (for example `PYTEST_DISABLE_PLUGIN_AUTOLOAD: "1"`).
These values override the allowed inherited environment for those tools only;
training, evaluation and smoke commands retain their own adapter environments.
The map is immutable, part of the gate fingerprint, and passes the same sandbox
and holdout checks. Changing it requires a fresh run. Omission or an empty map
preserves existing gate identities and behavior. Do not rely on the controller
host's library paths being correct inside a remote container.

Discovery uses a SQLite knowledge store with transactional, idempotent stage
claims and an audit chain. It persists fingerprints, evidence, proposals,
bundles and patch hashes, graph edges, gate results, experiments and curves,
budgets, promotions, generations, HPO state locations, and confirmation. The
recipe-specific legacy AutoML state remains in each recipe workspace.

Selection sealing blocks every new or changed scientific artifact while still
allowing an exact content-authenticated replay of a record committed before
the seal. Post-seal writes use a narrow allowlist for termination and
budget/accounting records; it is not a generic non-selection escape hatch.
Budget snapshots are committed to SQLite before their JSON display mirror, so
resume repairs a stale mirror only when it authenticates as an earlier
committed snapshot; an uncommitted or divergent mirror remains a hard error.

Each recipe-local inner-optimizer run also has an authenticated transaction
boundary. Its identity binds the problem, recipe/bundle, absolute workspace,
optimizer, search schema, objective, fidelity, trial cap, and execution
context. A controller-signed append journal is reconciled against the
optimizer's durable history before resume; missing, changed, reordered, or
unsigned completed work fails closed. Reused PBT members are distinguished by
checkpoint window as well as recommendation ID. Lifecycle and budget
settlement precede the signed terminal receipt, while the plain JSON result is
only a reconstructible display mirror. Authentication keys remain outside all
recipe-writable sandbox mounts. Controller output directories are traversed
without following symlinks, and JSON state uses unpredictable exclusive
staging files plus file and directory fsync before publication.

The optimizer's deterministic sampling identity is distinct from this durable
run identity. Derivation `discovery-scientific-v3` excludes only dataset split
`location` fields from its dataset projection, retaining every other dataset
and split field. Moving unchanged fingerprinted data must not change the random
sequence; it does not authorize moving or adopting a persisted run. Full bundle
and run authentication still binds paths. Existing v2 optimizer state refuses
under v3 before another evaluator call, whether interrupted or complete; there
is no silent reset, migration, or permission to repeat completed trials.

Operational commands are:

```bash
python -m tao_automl status --workspace <workspace> --problem-id <problem-id>
python -m tao_automl inspect-proposals --workspace <workspace> --problem-id <problem-id>
python -m tao_automl inspect-recipes --workspace <workspace> --problem-id <problem-id>
python -m tao_automl inspect-generation --workspace <workspace> --problem-id <problem-id> --generation 1
python -m tao_automl export-recipe --workspace <workspace> --problem-id <problem-id> --recipe-id <recipe-id> --destination <directory>

# Resume adopts authenticated durable state. Replay starts from empty state.
python -m tao_automl resume --config discovery.yaml
python -m tao_automl replay --config discovery.yaml --recorded-research recorded-research.json
```

Resume reconciles in-flight work and skips completed stages by idempotency key.
An exported recipe contains its manifest, typed experiment plan, resolved
configuration, source patch or plugin identity, pinned dependency declarations
and identity, search schema, commands, dataset/evaluator fingerprints,
checkpoint policy, provenance, and measured results. It does not fabricate a
package-manager lock when the trainer did not produce one. Export preserves
the compiler's declared JSON or YAML resolved configuration, including its
authenticated serialized bytes. It requires exactly one such configuration
in the compiler control manifest; missing or ambiguous records are rejected.
Configuration equivalence uses the same canonical semantics as bundle identity,
so immutable nested tuples/mappings round-trip as serialized arrays/objects.
This does not waive serialized-byte authentication or allow changed values.

The exported `config/resolved_config.yaml` or `config/resolved_config.json` is
the immutable recipe base, not necessarily the winning full-HPO configuration.
When full HPO has a winner, use
`discovery_knowledge.json.full_hpo_result.winner.best_config` to reproduce that
optimized point. Keep the base configuration and its hashes unchanged: they
identify the recipe and its search, while the winner records the selected
parameter values. A screened-only export need not have a full-HPO winner; do
not infer one from the base configuration.

For an approved execution revision, use the exported
`selected_effective_configuration` to reproduce the revised optimized training
point. A selected checkpoint that used an evaluation-only configuration repair
also needs `export-recipe --trainer-adapter <verified-adapter.json>`: export checks
the adapter fingerprint, retained repair authority, successful selected trial,
training request, checkpoint bytes, metadata and evaluator identity. It writes
`selected-checkpoint-evaluation.json` separately, authenticates it in the export
manifest, and retains the checkpoint metadata sidecar when the checkpoint is a
single file. Use this configuration only to evaluate that saved checkpoint;
it does not replace the training recipe or change future training budgets.
Missing authority, a different adapter, or changed checkpoint/configuration
bytes fail closed. Ordinary exports without an evaluation repair are unchanged.

For single-file checkpoints, the command runner also mounts an existing,
adapter-declared metadata sidecar read-only for standalone evaluation, including
baseline, exploration, confirmation and authorized final evaluation. It does
not expose the checkpoint's parent directory; symlinked, non-regular or oversized
sidecars are refused. Directory checkpoint inputs already include their metadata.

Replay requires a
fresh empty workspace and a recorded research trace, revalidates typed records
and source identities, rejects an invalid optional trace content hash, and
fails if even one recorded response is missing or unused. It never aliases
resume and is not an unverified shell transcript.

Durable research-call reuse is stricter than matching a role name. A version-2
trace or cache entry binds the exact prompt, stable context projection,
response schema, evidence scope, generation metadata, provider identity, and
validated response hash. The live-provider identity also commits to every
non-secret response-affecting setting, including model, temperature, token and
byte ceilings, timeout/retry policy, streaming, structured-output mode, and
parser/schema profile. Only an endpoint digest and whether credentials were
configured participate; endpoint and key values are never persisted. Changing
any bound setting produces a cache miss rather than replaying a stale answer.

Normal export is fail-closed: the linked proposal must be `screened` or
`promoted`, and the durable ledger must contain a selection-safe, faithful,
completed micro-HPO result with the problem's primary metric. A compiled,
gate-failed, or unscreened bundle is not presented as a successful recipe.
For an explicit reviewed diagnostic handoff only, `--allow-unsuccessful`
exports such a bundle while retaining all source, dependency, and checkpoint
authentication checks. Both the export manifest and knowledge payload record
that override so a diagnostic artifact cannot masquerade as a successful
recipe export.

When an export contains a selected checkpoint, its manifest identifies the
digest scheme as `tao-relative-path-nul-content-nul-sha256-v1`. The digest
authenticates each sorted relative path and its raw bytes, separated by NUL
framing; it is deliberately not the bare file-byte SHA-256 even when the
checkpoint happens to be a single file.

Top-level configuration rejects unknown keys. Dry-run validates the same
objective, optimizer, feasibility-policy, and execution-backend identities as
execution or resume, reports known blocking issues with a nonzero status, and
does not mutate a replay workspace. A blocked natural-language compilation
still reports its committed LLM budget. `status` authenticates and returns the
latest budget snapshot and persisted termination reason without launching or
reconciling work.


## Explicit early research-protocol upgrades

Research protocol 47 conservatively projects excerpts from versioned public
literature before caching or prompting. Raw provenance, ancestry, explicit split
taint, task-specific final-only identifiers, and credentials are checked first.
Any publication clause rejected by the existing pre-final measurement checks is
withheld; remaining mechanism text and citation provenance stay available.
Projection metadata retains the original content hash and omitted-clause hashes,
never the omitted values. If clause boundaries cannot separate the ambiguity,
the entire excerpt is withheld. Other evidence fields and all task measurements
still pass the unchanged strict cache and prompt guards. This is not permission
to treat task test results as literature or to weaken final-test isolation.

Dynamic query identities include the research-protocol fingerprint. An existing
failed campaign therefore requires the explicit transition below, not an
ordinary retry of a security rejection. The old rejection, paid calls, evidence,
and budget charges remain in the ledger. An unchanged retry authorization may
carry across only the exact authenticated transition; its original row and cap
are retained, not overwritten or renewed. No model or dataset names determine
this behavior.

Research protocol 19 applies the same task-description evidence check to direct
`ResearchEngine` APIs as to CLI/controller input. Raw compiler instructions retain
non-measurement policy, seed and target prose; their separate semantic check
rejects present-tense result assignments and final/test-scoped artifact paths.
This includes plain `test` references to data/results and operator-defined metric
names; unit-test code paths and non-result coordinates remain usable.
Scalar target exemptions apply to the assignment's own target expression, not an
unrelated goal elsewhere in the same clause. Mixed unit-test or target prose cannot
shield an independent test-result assignment. These are bounded semantic checks,
not a claim that every possible natural-language paraphrase is recognized.
Both statement boundaries run before retrieval, cache lookup or provider transport.
Protocol 42 keeps redaction notices in the audit view but excludes their opaque
identifiers from citation authorities and the structured response reference enum.
An omitted source cannot support a scientific finding. Older response caches are
not reused under the changed prompt and reference policy.

Protocol 41 also recognizes explicitly qualified `unit-test`, `unit_test`, and
`unit test` code-check wording at the broad text boundary. Strong final scope and
independent scoped measurements are checked on the original text first; a code
check phrase cannot hide a separate test result. This avoids rejecting ordinary
operator instructions about code files when they also mention evaluation checks.
Independent evidence excerpts use the shared report detector before the provider;
their split authority and third-party literature classification are unchanged. Typed
disabled-final policies are projected as `enabled: false` without changing their
execution policy. Enabled-policy prompt projections are unchanged.

This validation change has a new protocol fingerprint even for otherwise safe
unchanged prompts. Use a fresh campaign; ordinary resume of a protocol-16, -17 or -18
campaign refuses before provider calls. The narrowly eligible, explicit
explicit boundary upgrade below remains the only exception. No completed campaign,
sealed result or failed security response is silently reinterpreted.

Ordinary resume rejects a changed research prompt/schema protocol. An operator
may explicitly approve **one pre-recipe protocol correction** for an interrupted
campaign without resetting its scientific inputs, baseline, hypotheses or budget:

```sh
python -m tao_automl.cli resume --config discovery.yaml \
  --research-protocol-upgrade protocol-upgrade.json
```

The approval document must contain exactly `old_protocol_fingerprint`,
`new_protocol_fingerprint`, `old_run_input_hash`, `new_run_input_hash`,
`budget_snapshot_hash`, and a nonempty `reason`. All five hashes are lowercase
SHA-256 values. `budget_snapshot_hash` is the canonical hash of the complete
latest immutable SQLite budget snapshot, not the bare JSON file-byte hash.
For a configured controller, the read-only API
`controller.plan_research_protocol_upgrade(old_protocol_fingerprint, reason)`
returns this typed approval; it calls no provider and writes no state. The
operator reviews it, saves its `to_dict()` as JSON/YAML, and supplies that file
explicitly. The corresponding Python execution API is
`controller.execute(resume=True, research_protocol_upgrade=approval)`.

The old run hash must match the original failed controller claim when **only**
the current run's research-protocol fingerprint is replaced by the approved old
one. Problem, trainer, provider, configuration, evidence, gate and global-budget
identities therefore remain fixed. Eligibility rejects running or unreconciled
claims, unsettled calls/allocations, candidate recipes or experiments,
confirmation/final-selection history, completed runs, and sealed selection.
Only baseline verification may already have executed. The workspace must use
its persisted store/budget and existing private compiler authority.

Approval atomically appends a signed transition, its original-claim and ledger
prefix, and an audit-chain anchor. SQLite guards prevent even an older controller
binary from reclaiming retired run/research claims. Existing records are not
rewritten. Completed research generations retain their original protocol,
scopes, responses and negative results; unfinished research receives new
transition-specific scopes and uses the corrected prompts. Old paid attempts
remain charged, and fresh calls reserve against the same remaining envelope.

Subsequent ordinary `resume` automatically authenticates the transition. Repeating
the exact approval is idempotent, including after completion; another approval
or protocol change is rejected. This is not a general migration facility, does
not permit changed datasets/evaluators/constraints/budgets. The six-field
pre-recipe approval still cannot upgrade a program with candidate execution.

A separately reviewed **completed-generation boundary correction** can retain
already screened candidates when the *next* research generation failed before
freezing any proposals. Request it explicitly with
`controller.plan_research_protocol_upgrade(old_protocol_fingerprint, reason,
completed_generation_boundary=True)`. Its approval adds the required
`completed_generation_boundary_hash`: the exact canonical hash of the historical
ledger prefix and audit anchor. Use the same resume flag/API with this seven-field
document. Omitting the extra field never opts into the broader recovery mode.

Every prior generation must have authenticated finalization, promotion and
measurement lineage; every proposal outcome and micro-HPO measurement must be
retained in its packet. There may be no running claims, unsettled issued calls or
execution allocations, unfinished candidate, full-HPO stage, confirmation,
frozen final portfolio, terminal run or final evaluation. Authenticated future
family plans may remain only in the unreserved, unsubmitted `proposed` state.
They are preserved, not released or turned into execution permission.

The signed version-2 receipt additionally binds gates, compatibility edges and
source revisions. Historical proposal bodies remain immutable; screened recipes
may subsequently acquire only audited promotion/full-HPO-failure status changes,
with exact problem, reason and timestamp binding. Rejected or failed historical
proposals cannot be reopened through this recovery. Completed training, negative
results, paid research calls, budgets and old protocol records are not reset,
edited, or relabeled. A second transition remains unsupported.

Research protocol 46 binds inherited search-parameter hash choices to the exact
trusted parent IDs and parameter names shown to the role. Nested override
citations must also be explicitly cited by the enclosing proposal. The provider
receives literal hash choices; local provenance, parent ownership, range and
citation validation remain authoritative. Invalid responses are retained as
failed attempts, never silently repaired into valid proposals.

Research findings use local role IDs. When a model reuses an existing context
label, Discovery preserves the original authority and assigns only the new
finding a deterministic qualified identity with an audited origin map. All
scientific text and citations remain unchanged. Safe typed responses are also
archived before later semantic checks as non-selection evidence; this archive is
not a validated cache and cannot authorize selection or automatic replay.

Research protocol version 4 advertises each validated finding physically shown
to the critic in `context_reference_ids`. The planner receives only findings
referenced by critic-accepted proposals, their validated finding dependencies,
and a prior evidence packet when those references require it. Proposal citation
strings alone never create authority: absent, hidden, self-derived, unvalidated,
or test-derived findings remain unavailable. Researcher-local IDs and their
qualified identities retain the same exact bodies and citation provenance.

This authority-visibility correction deliberately changes the durable research
protocol fingerprint, even though structural response schemas stay unchanged.
An old completed campaign and its negative critiques remain immutable; ordinary
resume must not reinterpret them under the new protocol. A new campaign requires
explicit remaining-budget authority, or an unfinished campaign must separately
satisfy the restricted upgrade policy above. No correction refunds paid calls,
rewrites a critique, or authorizes test-informed research.


## Operator execution revisions

An execution revision changes how the remaining fits are run without rewriting
the research ledger or an existing optimizer's recommendations. It is separate
from an LLM-generated recipe and from ordinary unchanged-contract resume.

For example, increasing a minibatch and enabling replayable parallel data
loading can reduce epoch time, but changes the future optimization trajectory.
It must not be presented as a bitwise-equivalent continuation. A trainer must
explicitly implement and verify any full-state checkpoint transition. The
generic controller does not change checkpoint tensors, scheduler counters or
trainer-specific configuration keys.

### Contract and behavior

`ExecutionRevisionPolicy` binds the original problem, run input, exact budget
snapshot, installed runtime identity, operator reason, and a route for every
promoted recipe plus its matched baseline. Each `ExecutionRevisionRoute` binds
both immutable bundles, the reviewed configuration delta, adapter fingerprint
and completed feasibility evidence. Changes to the dataset, evaluator, search
space, dependencies, checkpoint-shape declaration, selection role and required
resume state are not permitted by this version.

The runtime uses the existing command evaluators and their original command
runner and deadlines. A separately compiled source tree and physical output
namespace are used for each revised recipe. The original HPO configuration,
journal, recommendation ID and completed observations stay unchanged. New
outcomes carry the effective configuration hash, physical bundle hash and
execution-revision hash. Full-HPO selection excludes historical-only results;
matched confirmation uses the revised contract for candidates and baseline.
Historical observations remain historical evidence, not measurements of the
new regime. The original optimizer history is retained, including any influence
it had on recommendations issued before the revision.

Activation requires a stopped controller, reconciled stage leases and terminal
scheduler commands, a frozen discovery portfolio, unfinished full HPO, and no
confirmation work. The verified static/runtime gate results must be linked to
settled accounting in the unchanged budget ledger. The revision is appended and
signed in one SQLite transaction. Persistent claim guards prevent an older
controller from reclaiming the retired run scope. Removing the revision option
cannot revert the campaign to its previous execution contract.
If hosting stops after approval inputs are published but before preparation
releases its lease, activation reconciles expired leases through the existing
store API. Live ownership and unresolved scheduler work still block activation.

Successful export packages the revised source/configuration and selected
checkpoint, retaining the logical recipe and explicit execution amendment in
the knowledge record. It never labels the old source as the implementation that
produced a revised checkpoint.

### API and provider integration

An installed trusted provider may expose
`ExecutionBackendComponents.build_execution_revision(policy)`. It must resolve
immutable inputs without submitting jobs and return an
`ExecutionRevisionRuntime`. The CLI accepts `--execution-revision-policy` on an
explicit campaign resume; unsupported providers fail closed. Python callers
can pass the runtime as `DiscoveryController(..., execution_revision=runtime)`.
Neither interface is permission to replace the original backend manifest,
cancel a running fit, reset budgets, or import an arbitrary checkpoint.

The provider owns checkpoint-origin authentication and any trainer-specific
transition command. Source compilation, feasibility verification, scheduler
retirement and accounting must be completed before activation. This API is not
an automatic migration command, and no stock provider is implicitly opted in.

Use `FeasibilityGateRunner.run_execution_revision(...)` for the operator-authored
physical amendment. It validates the unchanged scientific contract and explicit
configuration delta, then runs the same source, constraint, isolation, static,
focused-training and native-runtime checks. It does not reuse old citations as
support for a new source revision or approve a new research hypothesis. Admission
still requires the original accepted portfolio and the complete paid report.
Activation also refuses any submitted, pending or running budget reservation
that has not been settled; terminal scheduler state alone is not sufficient.

An infrastructure-rejected preparation gate can be explicitly revalidated via
[authenticated gate recovery](operations.md#feasibility-gate-recovery). This retains the
negative evidence and charges, uses a separate attempt output namespace, and
does not reopen gates that have already passed.

For a pending SLURM command explicitly withdrawn by the operator, the runner's
`retired_pending_result(request)` authenticates the exact original request and
its complete terminal census. It requires cancellation before allocation and
zero measured CPU/GPU/wall consumption. It does not cancel, submit, extend a
deadline, or classify an ordinary cancellation as retryable.
`TrainingContinuation.retired_pending_handoff(...)` then seals only that
dispatch's already-authenticated resume input. The original dispatch and
interruption journal remain unchanged. A separately admitted revision can
authenticate this handoff again; allocated, unknown, missing-checkpoint and
changed-command cases are refused. This is an explicit import boundary, not a
search for the largest checkpoint step or a metric-best fallback.

Before activating a revision after this withdrawal, use
`settle_retired_pending_budget(...)` under the original workflow lease. It
authenticates that handoff against the complete scheduler census and settles
the original flat full-HPO reservation, including completed sibling costs.
All submitted-job counts remain charged. The unchanged optimizer then obtains
a fresh resource/job reservation for its pending recommendation. Repeating this
step is idempotent; allocated cancellations, missing sibling accounting and
unrelated or already-settled reservations are refused. This does not make
ordinary cancellation retryable or change an old command's deadline.

### Explicit repair of an approved revision

Version 2 appends a successor instead of replacing the version-1 approval. Each
`HPORepairTarget` binds the signed predecessor journal, exact failed or withdrawn
recommendation, predecessor revision, terminal request and accounting receipt.
Successful or measured trials cannot be replaced. A pending withdrawal requires
an attested cancellation before allocation. Its reservation can be settled with
`settle_retired_repair_budget(...)` under the owned workflow lease, including all
sibling costs and retaining submitted-job charges.

The successor preserves the original portfolio, scientific configuration delta,
optimizer history and budget. It creates revision-qualified full-HPO stages,
artifacts and optimizer directories. The existing Bayesian or BFBO engine runs
exactly one repair fit per target, initialized with the original recommendation.
This is a bounded, explicitly authorized replay branch, not a fresh search or a
silent reset of the optimizer. Other engines currently fail closed. The provider
must authenticate any imported checkpoint separately. New source requires new
paid feasibility evidence; unchanged bundles may retain their exact valid proof.
The full approval chain and latest run guard are authenticated on every resume.

Both versions are intentionally limited to fresh, fixed-contract confirmation and
disabled final evaluation. Metadata-selected confirmation and post-selection
final-test authorization are rejected for a revised campaign until their
cross-contract authorization is explicitly supported. Ordinary Discovery
campaigns retain their existing confirmation and final-evaluation behavior.

### Verification status

The implementation has been exercised with actual CPU minibatch training:
interrupt a Bayesian search after one completed recommendation; change batch
size from eight to sixteen in isolated compiled recipes; resume the pending
recommendation; complete two recipes' full HPO and matched confirmation;
restart the controller in a fresh process without new trials or budget charges;
and export the actual revised source/configuration/checkpoint. One candidate
improved and another regressed under confirmation. A separate unchanged-mode
demonstration completed two research generations and full HPO/confirmation.

These checks do not establish any specific trainer's native GPU continuation or
deployment. In particular, a native verification job and provider checkpoint
handoff must pass before a live campaign may activate a new execution regime.

## Feasibility gate recovery

SLURM feasibility outputs are scoped to an authenticated logical attempt.
New attempts write below `outputs/feasibility/attempts/<digest>` and use distinct
sandbox manifests. Reattaching to the same attempt recovers the same namespace.
Attempts created before this feature retain their original paths; upgrading
does not move, clear, or reinterpret old outputs. Source, configuration and
scientific recipe identities remain unchanged.

The trusted checkpoint/resume preparer resolves this same namespace from the
authenticated logical-attempt ledger. Its exact output check accepts only that
attempt's `smoke` directory (or the unchanged legacy directory for a legacy
attempt). It does not accept arbitrary descendants or another attempt's output
root. Source, compiled-configuration and preparer authentication still run.

A completed negative gate is ordinarily cached, including its exact failure.
Fixing infrastructure does not silently approve that recipe or erase the
failure. A trusted operator may use `gate_retry.GateRetryPolicy` and
`gate_retry.authorize(controller, run_claim=..., policy=...)` to authorize
revalidation of one exact negative report after reviewing a correction. The
policy names its recipe, full report digest, correction digest and reason.
The trusted operator integration must verify the installed correction against
that digest; this API does not infer which code constitutes an external fix.

Authorization requires the original live workflow lease, open selection,
matching immutable failure evidence, and settled phase reservations. It appends
an authenticated retry lineage, preserves attempt counts and all past evidence,
and binds the next gate input to that authorization. It refuses successful
reports and changes to the recipe, plan, evidence or gate policy. Repeating the
same authorization is idempotent. This is not an LLM action or a public CLI
override, and does not grant new global budget, extend old deadlines or cancel
jobs.

Every new gate attempt must obtain fresh reservations. Completed gate replay
does not execute commands. This implementation does not carry individual
completed phases across a new logical attempt: failed gates are revalidated in
full, while successful gates remain closed.

Terminal runtime/evaluation accounting excludes static work only when its
separately paid immutable phase record and every receipt match the complete
physical census. Missing or inconsistent evidence retains conservative
accounting or fails closed. An already terminal charge is never reopened or
refunded. Resource reconciliation is not scientific acceptance.

Bounded functional verification used actual CPU training, an evaluator-launch
interruption, a new isolated retry, and a separate-process completed-gate replay
without commands or changed budget. A two-generation actual-training run also
completed existing Bayesian micro/full HPO and confirmation after interruption.
These checks are not proof of any particular deployment's GPU gate completion.

## Allocated node failure before application launch

The explicitly authorized node-failure recovery consumer also handles a node
lost during the source-pinned host's `host_preflight`, before `srun` or model
execution. A missing `.0` accounting row alone never authorizes a retry.

Recovery requires the original authenticated SDK/request/source identity, a
complete duplicate-history census containing exactly the terminal root, batch,
and extern records, and queue-absence observations bracketing that census. The
root must be `NODE_FAIL` or `BOOT_FAIL`. Resource clocks, requested CPU/GPU
counts, ownership, submission window and node identities must all agree.

The protected host-terminal reader must additionally authenticate positive
pre-launch evidence: `host_preflight` failure, no child admission, no host/child
snapshot, no process return code, and successful cleanup. No synthetic training
step is added. Ordinary v6 accounting remains unchanged; the three-record
projection is private to this separately authorized recovery consumer.
The recovery consumer tokenizes that three-writer inventory itself; the pinned
SDK parser and its one/four-writer semantics are deliberately left unchanged.

The entire allocated interval is charged, even though the model never ran.
Missing peak RSS remains unknown, not zero or a successful memory measurement.
Failed outputs cannot become metrics. Training continuation authenticates and
retains its original dispatch input (including a previous latest-progress
snapshot), then obtains a new bounded reservation and isolated output directory.
It does not select a metric-best checkpoint, change the recipe, or reset the
training horizon. No unfinished or ambiguous allocation is replaced.

Incomplete observations remain retryable observation-only waits with the
spending fence retained. Invalid or contradictory evidence remains fatal.
Controller resume independently revalidates the recovery cause and settles
nonzero consumption; this failure is never classified as nonallocation.

## ADR: allocated node-failure recovery

### Decision

Keep strict SDK terminal-census-v6 accounting unchanged. Add an explicitly
authorized, controller-owned recovery receipt for an allocated `NODE_FAIL` or
`BOOT_FAIL`. It is not an upgraded legacy receipt or a replacement SDK source
pin. This closes an indefinite observation loop when cancelled batch/extern
cleanup writers lack exit codes despite a complete allocation resource census.

Enable on an existing run with:

```sh
python -m tao_automl resume --mode discovery --config discovery.yaml --execute \
  --node-failure-recovery-policy recovery.yaml
```

```yaml
version: 1
max_evaluation_retries: 1
reason: Recover a terminal node failure while preserving costs and completed training.
```

The authorization is immutable, HMAC-protected and bound to the original
execution options. It persists across controller restarts. It changes no
scientific inputs, SDK pins, deadlines, compute limits or job allowances.
It is rejected in conventional HPO and on planning/non-resume invocations.

### Accounting and safety boundary

The source-pinned, scoped SDK supplies its original authenticated ownership,
request identity, backend and bounded SSH transport. The controller reads exact
job-name live-queue absence before and after the full duplicate-history census.
It requires the original root, batch, extern and single workload step, one
database identity, original submission window, matching user/account/partition,
terminal states, CPU/GPU counts, placement and measured start/end intervals.
Only an empty exit code on a cancelled `.batch` or `.extern` writer is permitted.
Root and workload exit codes remain mandatory. Unknown values remain unknown.

The entire allocation interval is charged, including failed cleanup time.
Missing cost evidence, live jobs, duplicate or missing writers, changed ownership
and ordinary cancellation remain fenced. Missing memory measurements are not
zero. A failed memory ceiling cannot authorize evaluation continuation. The
receipt has distinct provenance `controller-slurm-node-failure-census-v1` and
kind `authenticated-node-failure-recovery-v1`. Independent consumers revalidate
its raw census, original command binding, policy and charge.

A stale SDK terminal label may be corrected only by the existing audited
compare-and-set path before any terminal receipt/output is published. No
scheduler cancellation or change to already published receipts is authorized.
The complete-accounting global submission fence remains in force.

### Bounded continuation

Accounting recovery does not make the failed job successful. Its output remains
quarantined even if its application process reported success before node failure.
Only an evaluator with original pre-submission dispatch authority can use the
existing single evaluation-only continuation. It requires a unique completed
training command, authenticated checkpoint, both terminal charges and positive
unused original trial budget. The replacement consumes a new job allowance and
isolated output namespace. Training is not rerun. A second evaluator failure
does not gain another retry; ordinary training errors are not made retryable.

#### Optional training continuation

An operator may additionally consent to a finite number of latest-progress
training continuations with one optional field:

```yaml
version: 1
max_evaluation_retries: 1
reason: Recover a terminal node failure while preserving costs and completed training.
max_training_continuations: 2   # integer 1..255
```

The three original fields keep their exact evaluation-only meaning and are
the only policy embedded in recovery receipts. The training bound is stored as
a separate immutable record bound to the same execution options, so it can be
added to a run that already holds the three-field consent: resubmit the same
three values plus `max_training_continuations`. A different bound is refused.

Only a training command dispatched through sealed continuation lineage after
this change carries pre-submission training intent. With consent, its
authenticated allocated (not pre-launch) node failure, under the same complete
charge and memory requirements as evaluation recovery, is classified as
`TrainingNodeFailure`. Its staged outputs are collected and continuation still
requires a sealed, compatible latest-progress checkpoint; no fresh fit is
started. Once the lineage already holds the consented number of
`TrainingNodeFailure` records, the next failure stays the ordinary terminal
failure. Commands without consent or intent are unchanged.

Resume revalidates the immutable receipts and debits prior commands once. After
accounting reconciliation, other recipe searches can resume normally under
the existing concurrency policy. No scientific metric is inferred from a
scheduler state, model log or failed allocation.

### Verification scope

The existing three functional checks train actual classification, regression
and conventional-HPO models. A separate operator diagnostic replays a captured
full allocation census and verifies failure rejection; it is not a live
node-failure injection or a production accounting receipt. Live recovery must
additionally show the failed cost retained once, evaluation-only resubmission,
checkpoint continuation of other recipes and subsequent authenticated results.

This first version deliberately supports the existing explicit single-node,
single-srun v6 launch contract. It does not cover partial history, multiple
workload steps, arbitrary scheduler errors or unconsented training-node retries.

## Operator reopen of an interrupted confirmation fit

A confirmation fit interrupted by infrastructure failure can have a retained failed result and a completed stage claim. Reopen that scope only with an explicit policy bound to its exact result and scheduler receipts; do not delete the original failure or edit its metrics.

`confirmation_retry` is the explicit, fail-closed operator path for such rows. It
does not apply to an ordinary training error, a proven memory violation or a
completed fit.

### Usage

```sh
python -m tao_automl resume --mode discovery --config discovery.yaml --execute \
  --confirmation-retry-policy confirmation-retry.json
```

```json
{
  "version": 1,
  "problem_id": "<problem>",
  "reason": "Single-line operator explanation",
  "targets": [{
    "experiment_id": "confirmation-<recipe>-<split>-<seed>-none",
    "failed_result_hash": "<experiments.content_hash>",
    "failed_outcome_hash": "<outcome receipt outcome_hash>",
    "request_id": "<command ledger request_id>",
    "resource_receipt_digest": "<command ledger resource_receipt_digest>",
    "classification": "HostDeadline | TrainingNodeFailure"
  }]
}
```

The policy is accepted only on `resume --execute`. It is stored as an
HMAC-protected append-only artifact under the workflow lease, so a later resume
does not need the flag again. Store facts are checked before the policy is
persisted: the stored hash, the failed `confirmation training exited` result,
the completed claim, and the absence of any decision. A target that fails these
checks gets a refusal record, not authority.

A newer policy that names a still-pending scope supersedes the earlier target.
The earlier target gets an `OperatorSuperseded` refusal. An optional
`"withdraw": ["<experiment_id>", ...]` list retires a pending target with an
`OperatorWithdrawn` refusal. A policy may contain only withdrawals. To reopen a
scope that was already reopened, name `<experiment>-reopen-<n>` in a new policy.

A `TrainingNodeFailure` target also needs the existing training consent. Pass
`--node-failure-recovery-policy` with its three original fields plus
`max_training_continuations`.

### What happens

The controller reaches the scope through the normal confirmation path. Before it
claims the scope, it validates every fact below. Nothing changes until all of
them pass.

- **Store.** The experiment row matches `failed_result_hash`. It is a failed
  `confirmation training exited` result. Its completed stage claim has the same
  input identity and output hash. Selection is open. No decision or final
  confirmation uses the scope. Every earlier allocation for the scope is settled.
- **Evaluator.** The authenticated outcome receipt matches `failed_outcome_hash`
  and names the same ledger request and resource receipt. The stored row is
  rebuilt exactly from that receipt. The scope still has its unretired
  confirmation-training dispatch.
- **Ledger.** The row is a terminal `Error` with the named logical attempt and
  receipt digest. It was not an evaluation command and was never unallocated.
  - `HostDeadline` must pass `SlurmCommandRunner._host_deadline`; memory
    `within_limit` must be `true` or unobservable (`null`). After staged-output
    collection, `slurm_host_deadline.from_job` must also pass.
  - `TrainingNodeFailure` must pass `slurm_node_failure.training_from_job`.

Then:

1. The runner collects the exact staged outputs with `_collect_staged_outputs`.
   It builds the interruption that a current runner would have raised, with an
   `operator_confirmation_retry_sha256` evidence key. The ledger row, its
   returncode and its charge are not rewritten.
2. `TrainingContinuation.retain` seals the continuation record, using
   `_checkpoint_roles`, `check_checkpoint_compatibility` and
   `_snapshot_resume_checkpoint`. This retires the old dispatch.
3. The outcome receipt is renamed to
   `outcome-receipts/superseded/<token>.<authority>.json`.
   `trial_result.json` is renamed to `trial_result.superseded-<authority>.json`.
4. A chained `operator_confirmation_retry` record and a `reopened` audit event
   are appended. The scope's experiment and stage identity becomes
   `<experiment>-reopen-<n>`.
5. The normal path claims the new scope. `_next_allocation_id` returns a new
   charged `-retry-N` allocation, and the evaluator resumes from the sealed
   snapshot in a new physical-attempt directory.

The failed experiment row and its completed claim are never deleted or updated.
`list_experiments` hides a superseded row unless `include_superseded=True`, so it
is never aggregated with its continuation. Consumed allocations, receipts and
other experiments are unchanged, and no budget is refunded.

### Refusal and fallback

A refusal never fails the controller run and never blocks other scopes. Refusal
causes include:
- a store or decision mismatch;
- an evaluator, ledger or rebuild mismatch;
- a missing or incompatible staged checkpoint;
- any failure after collection, including the final store write.

Each refusal is written once as a signed `operator_confirmation_retry_refusal`
record and a `refused` audit event. The record carries the reason class, a
bounded message and the stage (`bind` or `apply`). That scope then keeps its
original failed experiment exactly as if no policy existed, and later resumes do
not retry it. If the outcome receipt was already archived, it is renamed back
before the refusal is recorded, so the failed result is still served.

A continuation record sealed before a late failure is kept. It retires only the
old dispatch of an already-failed scope. A later corrected policy completes from
it idempotently, without a new staged-output readback.

Only the existing deferred observation errors defer. An example is an
incomplete staged-output readback. A deferral leaves the controller with the
standard retryable exit code. Each deferral is recorded durably. The third
deferral becomes a refusal (`MAX_DEFERRALS = 3`).

Recovery does not fall back to a fresh, same-seed retrain from scratch. A fresh fit
would replace a lost measurement under the same scientific identity while
discarding the provenance of its interrupted predecessor. It would also bypass
the existing "no automatic fresh fit" invariant of interrupted training. If a
retrain is wanted, it remains a separate, explicit scientific decision that this
mechanism does not make.
