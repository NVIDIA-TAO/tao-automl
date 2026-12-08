# Discovery Mode configuration skeleton

These files show the complete public configuration topology. Replace every
`replace-me` value, pin an exact Git revision (or installed-source `sha256:`
manifest), and place the base configuration inside the adapter source root.
The command adapter is declarative: placeholders become argv tokens and are
never interpreted by a shell.

`metric_parser` is also a typed result contract. Map every required primary
and secondary metric explicitly, then optionally map a nested slice/class/
difficulty object, an ordered learning curve, and trainer-measured
`ResourceProfile` fields. Missing, nonnumeric, nonfinite, duplicate-step, or
unordered evidence is rejected. Runtime results preserve provenance per
resource field. The evaluator independently measures wall time and checkpoint
bytes and never copies `default_resource_profile` estimates into observed
peaks, throughput, or cost.

`discovery.yaml` selects the built-in local-command execution provider, which
requires Linux Bubblewrap (`bwrap`). Core also ships a built-in TAO SDK SLURM
provider selected by `platform: slurm`; it requires a digest-pinned OCI image
and the `nvidia-tao-automl[slurm]` extra. Strict SLURM execution also requires
the cluster operator to set `SLURM_TERMINATION_GRACE_SECONDS`; configured
`cancellation_grace_seconds` must cover that attested termination tail. The
SDK's bounded cancellation and observation contract is authenticated before
submission. Alternate nonlocal providers use a
uniquely installed `tao_automl.discovery_execution_backends` entry point.
Provider options are operator-authored, fingerprinted without being persisted,
and bound to the workspace before execution. Scheduler providers reconcile
durable state before resume.

`trial_timeout_seconds` is required for execute. It is one hard monotonic
deadline shared by training and standalone evaluation, not a fresh allowance
for each command. When the budget tracks GPU- or CPU-hours, declare the
corresponding hardware count in the problem so the controller can reserve the
per-command time limit plus termination-tail worst case. A retry after
interruption is charged under a new reservation only after terminal scheduler
evidence has reconciled the prior allocation.

Populate `config_field_bindings` for every configuration family a recipe may
mutate or search. These operator-owned bindings authenticate the affected
generic trainer surfaces, checkpoint-shape effect, and whether the field is in
the public HPO schema. An unknown path fails closed; Discovery never trusts an
LLM to understate the surface, shape, or maturity impact of a field.

The adapter skeleton opts into model-changing recipes with
`checkpoint_policy.model_fingerprint_config_path`. Add that exact path to the
base trainer config, initialize it to the adapter's `model_fingerprint`, and
make checkpoint metadata copy the resolved value. Plans and each recipe HPO
parameter declare `checkpoint_shape_effect` (`preserves`, `changes`, or
`unknown`). Only explicitly preserving parameters may use a checkpoint-
promoting inner optimizer; other parameters receive trial-specific model
identities under single-fidelity HPO.

`trusted_feasibility_harness` is a mandatory operator trust boundary. Its
entrypoint and every helper it imports must be listed with exact SHA-256
digests, kept outside LLM patch surfaces, and independently exercise model
construction, a finite forward/loss/backward/optimizer step, checkpoint
save/reload/full-state resume, evaluator parity, and measured resource use.
The checked-in harness is deliberately non-attesting: replace it with the
trainer-specific implementation and update the pinned digest before running.

Run from this directory after populating `trainer-source`:

```bash
python -m tao_automl run --config discovery.yaml --dry-run
python -m tao_automl run --config discovery.yaml --execute
```

Use `resume --config discovery.yaml` only to adopt authenticated state in that
workspace. `replay --config discovery.yaml --recorded-research trace.json`
requires a different, empty workspace and consumes every recorded response;
missing or unused responses fail the replay.

For a ready-to-run gradient-trained classification example with recorded
two-generation research, checkpoint parity, Bayesian HPO and matched-seed
confirmation, use [learned_classification_discovery](../learned_classification_discovery/README.md).
The [functional training suite](../../tests/README.md) also exercises a distinct
fitted regression trainer and recipe composition.

`feasibility_gates.yaml` is the standalone form accepted by `--gate-config`.
Its dependency-check command is intentionally commented out: dependency-changing
recipes are rejected unless an operator explicitly configures a trusted,
shell-free resolver/checker.
