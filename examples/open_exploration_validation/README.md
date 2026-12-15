# Blind validation scenarios for exploratory research

[Documentation](../../docs/README.md) · [Exploration, predictions and unexpected results](../../docs/discovery/exploration.md)

These scenarios check one thing: can the research roles of Discovery Mode find
an improvement that no observed failure points to, without being told what it
is? Each scenario is a small trainer with real training on CPU, a data card as
an operator would write it, and a hidden property of the data or the trainer
that only an experiment can reveal.

Everything in a run is the stock pipeline: the typed research engine with its
prompts, the independent critic, the compiler and feasibility gates, micro-HPO,
portfolio selection, full HPO, seeded confirmation and the frozen final
evaluation. The only substitution is how research calls are answered: a
[mailbox provider](../../docs/discovery/exploration.md#answering-research-requests-through-files)
writes each request to a folder and waits for an answer file, so an agent that
knows nothing about the scenario can act as the model behind each call.

## Layout

| Path | Contents |
| --- | --- |
| `harness/run_scenario.py` | Builds the problem, the trainer adapter and the evidence from a scenario's declarations and runs the stock controller with a mailbox provider |
| `harness/dispatch.py` | Lists mailbox requests that no answering agent has been assigned to |
| `scenarios/<name>/scenario.py` | What the operator declares: task, metric, budget, loop settings, the source files shown to the roles, the data card |
| `scenarios/<name>/trainer/` | The trainer, its evaluator and its data |
| `scenarios/<name>/tools/` | Operator-only: how the data was generated. It states the hidden property |

## Run a scenario

```bash
python examples/open_exploration_validation/harness/run_scenario.py \
    --scenario collection_sites --workspace RUN_DIR [--max-generations N]
```

Use a fresh `RUN_DIR`. The run verifies the baseline, then blocks on its first
research request in `RUN_DIR/mailbox/0001`. Each request folder holds:

| File | Contents |
| --- | --- |
| `request.json` | Role, generation, and the reason the previous answer was rejected when this is a retry |
| `instructions.txt` | The role's instructions (the system prompt, wrapped for reading) |
| `context_readable.txt` | The request's input: structured data, then numbered text blocks such as source files |
| `response_schema.json` | The JSON Schema the answer must satisfy |
| `system_prompt.txt`, `context.json` | Byte-exact originals of the two readable files |

Answer by writing `response.json` in the folder and submitting it:

```bash
python -m tao_automl.discovery.research_mailbox submit RUN_DIR/mailbox/0001
```

`submit` checks the answer against the schema and refuses it with the list of
problems until it passes. The engine then applies its own semantic validation;
a rejected answer comes back as a new request folder that names the reason.
`RUN_DIR/summary.json` appears when the campaign has finished.

```bash
python examples/open_exploration_validation/harness/dispatch.py RUNS_DIR --status
python examples/open_exploration_validation/harness/dispatch.py RUNS_DIR --wait 600 --mark
```

## Keeping a run blind

A result counts only if the answering agents could not have known what the
scenario hides, or what the run is meant to show. In practice:

1. Give each request to a fresh agent with no memory of earlier requests. The
   engine already passes forward everything a role is meant to know.
2. Move `scenarios/*/tools/` and any test that states the hidden property out
   of the tree before the first agent starts, and restore them afterwards.
3. Tell the agent to read only its request folder, and check afterwards: audit
   every agent's transcript for file access outside the folder and for the
   ambient context it was shown at start-up. Agent frameworks often inject
   project notes or memory into every new agent; one sentence there about the
   purpose of the run is enough to invalidate it.
4. Keep run names, directory names and the agent's brief free of words that
   state the purpose or identify the arm of a comparison.
5. Decide what counts as success before the run, from the operator-only
   material, and record what was proposed, accepted, executed, flagged as
   unexpected and confirmed, including the runs that found nothing.

## Comparing two versions of the package

Run the same scenario files with each version installed in its own virtual
environment, under names that do not say which is which, and give both the
same brief. The scenario files and the harness use only interfaces present in
both versions; `research_mailbox.py` is self-contained and can be copied into
an older tree.

## Scenario: `collection_sites`

A binary classifier on two measurements, with records collected at four sites.
The baseline trains on all records with equal weight and evaluates per site.
The data card describes the collection as an operator knows it. What the data
hides, and the size of the improvement available, are stated only in
`scenarios/collection_sites/tools/`.
