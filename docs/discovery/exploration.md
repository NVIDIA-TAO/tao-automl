# Exploration, predictions and unexpected results

[Discovery Mode](../discovery-mode.md) · [Research](research.md) · [Recipes](recipes.md)

A research loop that only repairs what is visibly broken cannot find an
improvement that nothing points to. Some of the most useful changes to a
training recipe are of that kind: the baseline looks healthy, the change looks
harmful or pointless in advance, and its value shows only when someone runs it.
This page describes how Discovery makes room for such experiments, how it
notices when one of them turns out better than run-to-run noise and its own
author allow, how it checks that result again before spending on it, and how it
keeps such experiments from being discarded on an early bad reading.

Nothing here names a technique. The engine supplies purposes, capacity and
bookkeeping; what to try is still decided by the research roles from the
evidence of the problem at hand.

## Why an experiment is run: research intent

Every proposal and hypothesis declares a `research_intent`. The intent decides
what the idea has to be grounded in, and the independent critic applies the
matching rule.

| Intent | What grounds it |
| --- | --- |
| `address_observed_failure` | An observed failure and a causal intervention on it. This is the original contract. |
| `explore_untested_mechanism` | A mechanism or degree of freedom that the supplied evidence shows was never measured on this system. No failure is needed. |
| `challenge_assumption` | One specific default, convention or constraint of the current recipe that was adopted without a measurement here, and a deliberate departure from it. |
| `characterize_response` | A controlled, bounded change made to learn how the system responds. It claims no benefit; it says what each outcome would tell later research. |
| `follow_up_unexpected_result` | A measured result that left its predicted interval, cited by its ledger record. |

A baseline that performs well is not treated as evidence that nothing remains
to be found. For the last four intents the absence of an observed failure is
never a reason to withhold or reject an experiment. Unbounded cost or harm, an
outcome the evidence already determines, an unfalsifiable claim, a duplicate and
a violated constraint remain reasons. A proposal whose declared intent
misdescribes it, for example a routine parameter change presented as a
challenge to an assumption, is rejected for that. The critic's grounding
criterion keeps its stored name, `connected_to_observed_failure`, and carries
this reading as its description in the response contract.

Records written before intents existed carry none and are read as
`address_observed_failure`.

## What is expected: typed predictions

Every proposal registers a `predicted_effect` before it runs:

```json
{
  "expected_change_low": -0.03,
  "expected_change_high": 0.0,
  "basis": "Halving this setting has never been measured here; I expect a small loss, where convention expects a larger one.",
  "transient_degradation_expected": false
}
```

The two bounds are the change of the primary metric relative to the measured
baseline at the faithful evaluation horizon, signed so that a positive number
is an improvement whatever the metric's direction. The interval is the author's
own expectation, including when that expectation is harm; where it differs from
what conventional practice would predict, the basis says so. A proposal without
an intent or a prediction is rejected before critique.

The interval buys nothing by itself. A pessimistic or narrow interval makes more
results "unexpected", but only a lead (below) reserves an experiment or delays
a stop, and a lead must also beat the baseline, and any recipe it was derived
from, by more than noise allows.

## How much repeated runs differ: baseline noise

A single screening run cannot say whether a difference is real. Before any
research call, the controller therefore trains the unchanged baseline again
under other seeds and records how much the primary metric differs between
those runs.

```yaml
automl:
  discovery:
    baseline_noise_replicates: 4                      # default; 0 disables
    primary_metric_noise_standard_deviation: 0.004    # only used when nothing is measured
    lead_replication_limit: 2                         # default; 0 disables replication
```

- Each repeat is an ordinary accounted baseline training under the next seed
  after the one the verified baseline used, with its own budget allocation.
  Every outcome, including a failure or a budget refusal, is stored once as
  that repeat's record and read back on resume, so the evidence the research
  roles see never changes within a campaign. A repeat that fails or cannot be
  afforded is skipped; the campaign continues. The repeats run before any
  research call.
- Where a recipe execution policy lets several recipes train at once
  (`max_concurrent_recipes` above one), the repeats train side by side, and so
  do the replication runs of a generation. Each is its own stage, allocation
  and output, so what it measures does not depend on when it runs. With
  trainings that take hours this decides how long the campaign waits before
  its first research call.
- With the verified run, four repeats give five baseline runs. Fewer are
  allowed, but the single-run margin grows quickly (about 8 standard deviations
  with three runs, 4 with five), and replication (below) needs at least three
  repeats to pair with.
- The training command must take `{seed}`; otherwise repeated trainings would
  be the same run and none is started. Repeats that come out identical measure
  nothing and are treated as no measurement.
- The repeats are not run when the baseline is an evaluated checkpoint, when the
  evaluator cannot be bound to another seed, or under scheduler-managed
  execution. Declare `primary_metric_noise_standard_deviation` in those cases:
  a positive number, taken as exact. A declaration that is too small produces
  false leads; half the true value produces them in roughly one record in six.
- The research roles see the result as an evidence record, "Run-to-run variation
  of the unchanged baseline", with the value per seed, the standard deviation,
  the smallest difference distinguishable from noise, and which repeats failed.
- With a coarse metric (for example accuracy on a few hundred examples) most
  repeats can agree exactly and the standard deviation then rests on very few
  differing runs. Replication guards the decision, but treat the reported
  noise as a lower bound.

## What happened: the expectation ledger

After screening, the controller compares each recipe with its own prediction
and puts one record per recipe into the evidence packet (`expectation_ledger`).
The comparison is deterministic and uses controller-owned measurements only; no
research model writes any part of it.

| Field | Meaning |
| --- | --- |
| `outcome` | `as_predicted`, `unexpected_improvement`, `unexpected_degradation` or `not_comparable` (with the reason in `note`) |
| `observed_change`, `predicted_change_low`, `predicted_change_high` | Measured and predicted change against the baseline, positive is better |
| `baseline_value`, `baseline_source`, `noise_runs`, `noise_standard_deviation` | The baseline the recipe is compared with (the mean of every baseline run) and the measured or declared noise |
| `tolerance`, `tolerance_basis` | The margin run-to-run noise rarely exceeds, and what it rests on |
| `selection_allowance`, `selected_from_trials` | Extra margin on the improvement side, because the measured value is the best of that many tuned runs |
| `incumbent_change` | The best measured change among the recipe's parents; zero without parents |
| `candidate` | Whether the result passed the loose first screen |
| `replication_runs`, `replicated_change`, `replication_margin` | What training the same configuration again under the baseline repeats' seeds showed |
| `lead` | Whether the result reserves follow-up experiments |
| `transient_degradation_observed`, `largest_interim_shortfall`, `largest_interim_shortfall_step` | Whether the run trailed the baseline's curve during training and then recovered, and by how much |
| `generation_number`, `method` | The generation that produced the record, and the version of the rule |

The margin for measured noise is a one-sided Student-t quantile with
`runs - 1` degrees of freedom, times the sample standard deviation, times
`sqrt(1 + 1/runs)`: the difference between one new run and the mean of the
baseline runs. A declared standard deviation is taken as known and compares one
run with one. The rate behind the quantile is 1% for `tolerance`; where the
measured value is the best of N tuned runs the rate is divided by N, and the
difference is the selection allowance.

A result is **unexpected** when the measured change lies above the predicted
interval by more than the margin plus the allowance, or below it by more than
the margin. Whether it is a **lead** is decided in two steps.

1. **First screen.** The result must exceed the highest of three things (its
   own predicted upper bound, the baseline, and the best recipe it was derived
   from) by a deliberately loose margin: the same formula at a rate of 10%
   divided by N. Results that pass are candidates.
2. **Replication.** The controller trains the configuration behind up to
   `lead_replication_limit` candidates per generation again, once under each
   seed of the baseline repeats, and subtracts the baseline run of the same
   seed. These are fresh runs of one fixed configuration, so nothing was
   selected, and the pairing removes what the seed alone explains. The result
   is a lead when the mean paired difference minus its one-sided 1% Student-t
   margin still exceeds the same three things. The spread of the differences is
   never taken below the measured single-run noise.

   What is replicated is decided once per generation from the screening
   results alone and stored before the first training. A resumed campaign
   follows that stored plan: it never chooses again, never trains more than
   the plan, and judges a result only when its whole plan has run. The last
   generation is not replicated, because nothing could follow it up.

A candidate that was not trained again (replication disabled, fewer than three
baseline repeats, a declared noise scale only, the last generation, or the
per-generation limit reached), or whose replication yielded fewer than three
usable runs, is a lead only if its single screening result exceeds the three
things by the stricter 1%-over-N margin; its record says so. Without a measured or declared noise
scale the outcomes are still recorded, with a tolerance of zero and a basis
that says so, and nothing is a lead.

What this rule does was measured by simulation with the real ledger code
(six recipes per generation, best of four tuned runs each, predictions of no
gain, five baseline runs):

| | With replication | Single-run rule only |
| --- | ---: | ---: |
| False lead per record when nothing differs from the baseline | 0.2% | 0.8% |
| At least one false lead in a generation | 0.9% | 2.9% |
| Configurations trained again per generation when nothing differs | 0.4 | 0 |
| A real gain of 3 standard deviations becomes a lead | 45% | 22% |
| A real gain of 5 standard deviations | 92% | 56% |
| A real gain of 10 standard deviations | 100% | 98% |

A gain its author half expected is harder to flag, by design (32% at 5 standard
deviations): the ledger looks for what nobody predicted, and a predicted gain
is promoted by its metric as before. A recipe is still the best of several
tuned configurations compared with an untuned baseline, so part of a gain can
come from the tuned parameters and not from the mechanism; replication repeats
the tuned configuration and does not separate the two.

A lead is not a confirmed effect. Seeded confirmation against a matched
baseline on separate data remains the only place where an improvement is
established.

The trajectory comparison needs learning curves that cover the whole run, and
is judged only when the baseline repeats provide noise for each curve point and
at least two interim points are shared: a temporary loss is reported when the
run trailed the baseline by more than that point's margin on two consecutive
shared points and was no longer behind at the end. Curve points are matched by
step number; a recipe that changes how steps relate to training progress shares
none, and its record says so.

The result analyst must account for every lead and every other unexpected
record: competing explanations, always including what the record says about
noise and selection and any way the recipe differs from the baseline other than
its intended change, and the experiment that would tell them apart.

## Capacity for experiments nobody asked for

**The exploratory investigator.** A ninth investigation role runs last in the
first wave. It reads what the other roles proposed and works where none of them
went. It first takes inventory of the choices the current recipe treats as
settled (what data goes in and how, what is optimized, how, which parts are
trained and from where, for how long and in what stages), noting which were
ever measured against an alternative on this system and which are inherited
from convention. It then chooses experiments by what they would teach for what
they cost. It may propose only the three open exploratory intents.

**A reserved share of the first wave.** When the first wave has more viable
candidates than slots, `exploration_floor_fraction` (default 0.25) of the slots
are kept for candidates with an exploratory intent, and at most
`exploration_cap_fraction` (default 0.5) of the slots may be taken from
failure-driven candidates:

```yaml
automl:
  research:
    exploration_floor_fraction: 0.25
    exploration_cap_fraction: 0.5
```

The reserved slots go to the exploratory investigator's own proposals first,
and only then to other candidates with an exploratory intent. On a baseline
with no observed failure every role declares an exploratory intent; in a blind
validation run the reserve was then spent on the first roles in the order, and
both probes of the exploratory investigator, called last, were cut.

The cap never leaves a slot empty: once no failure-driven candidate remains,
exploratory candidates fill what is left. With both set to zero, exploratory
candidates enter only the slots that failure-driven candidates leave unused.
Neither bound changes what the critic must still decide about each candidate.
The critic can still reject every exploratory candidate; with
`replenishment_rounds` of one or more, rejected capacity is offered again.

**Which candidates take the remaining slots.** After the reserve, a slot goes
to the next candidate in role order whose kind of experiment no admitted
candidate has. The kind is the pair a proposal declares for the coverage table:
which settled choice it changes and how the change varies. When no remaining
candidate brings a new kind, the slot goes to one that changes a surface no
admitted candidate changes, and otherwise to the next in role order. A
candidate that declares no kind, or only half of it, is placed by its surfaces
alone. What the reserve admitted counts as admitted.

The preference works inside the two bounds and never past them. Between the
reserve and the cap it serves failure-driven and exploratory candidates alike:
an exploratory candidate of a new kind is taken before a failure-driven
candidate whose kind is already admitted. Once the cap is reached, exploratory
candidates wait as before, whatever they declare.

The kind is asked first because surfaces can be uninformative. A trainer that
binds the recipe namespace to several surfaces makes every recipe with a
parameter of its own declare all of them. In the first campaign on such a
trainer the surfaces of eight of nine candidates were identical, the slots went
to the first roles in the order, and the wave admitted three experiments of one
kind and cut the only candidate of another.

**Exploration in later waves.** The `high_novelty_challengers` category carries
the three open exploratory intents into later waves, and receives the same
method the exploratory investigator works by. Every wave of four or more
proposals holds at least one such slot when the category's share is positive,
so a short campaign with a small share does not stop exploring after its first
wave. With the default shares this is one slot for waves of four to eight
proposals, and more when refinement or composition has no parents to work from
and their slots are redistributed.

**A follow-up reserve.** `follow_up_unexpected_results` (default 0.15) is a
share of a wave handed to follow-ups only when the generation that just ran
produced a lead. It is rounded to at least one slot and to at most half the
wave rounded down, and never takes the wave's exploratory slot. The four
scheduled shares are unchanged from earlier releases, and a configuration that
leaves the reserve at its default has the same identity as one written before
the reserve existed.

Both adjustments take a slot from the category that holds the most slots
relative to its share in that wave, so the category with the largest share is
not the one that always pays. In a wave of four that follows a lead, the two
moved slots leave room for two of the three remaining categories, and
composition, which has the smallest share of the three, is the one left out.

```yaml
automl:
  discovery:
    generation_allocation:
      refine_successful_mechanisms: 0.35
      address_remaining_failure_modes: 0.30
      compose_complementary_winners: 0.25
      high_novelty_challengers: 0.10
      follow_up_unexpected_results: 0.15
```

A follow-up must cite the lead it pursues and be designed to tell explanations
of it apart. It may refine the lead's recipe as its single parent or stand
alone. A lead reserves capacity in the generation after the one that produced
it and then expires, whether or not anything pursued it. A refinement of a lead
is judged against the recipe it refines, so matching its parent does not make
it a lead again. A lead produced by the last generation is not followed up; its
recipe still competes for the portfolio on its metric.

## Not judging a recipe at the wrong moment

A change that costs something first and pays back later is lost by any
procedure that ranks trials before the payback, and nobody knows in advance
which exploratory change behaves that way.

- Every recipe with an exploratory intent, every recipe that sets
  `transient_degradation_expected`, and every refinement or composition built
  on one, is screened and tuned with full-length trials only, even when the
  operator configured a promotion-based optimizer (ASHA, Hyperband, BOHB, DEHB,
  PBT, Hyperband-ES) or an optimizer race. A recipe that searches the trainer's
  own fidelity parameter keeps the configured optimizer, because nothing else
  can run it. A recipe that answers an observed failure and predicts no such
  behaviour keeps the configured optimizer too, so a temporary loss nobody
  foresaw in such a recipe can still be cut.
- A promotion-based optimizer spends most of its executions on shortened runs.
  A recipe moved to full-length trials in a phase that offers nothing else
  receives `full_horizon_trial_fraction` (default 0.25) of the phase's trial
  cap, never fewer than three trials. Phases, and races, that already include a
  full-length optimizer are unaffected.
- The loop does not stop for a plateau in the generation that produced a lead;
  it waits exactly one more generation. Generation and budget limits still bound
  the campaign. With the default of three generations a plateau can only be
  declared in the last one, so this matters for longer campaigns.
- Recipes are still selected on the faithful end-point metric, as before.

## Measuring an experiment as it was designed

A recipe states a value for every parameter it searches, and its registered
prediction is about the recipe with those values. Until now the first screening
trial was a random draw from the declared range (the Bayesian sampler's own
note says the first point should be the defaults), so with a handful of trials
a recipe could be judged without ever being run as its author described it.

- The first screening trial of a recipe is now its configuration as stated;
  the trials after it explore the declared range, starting from that
  measurement. It is an ordinary trial: charged, recorded, and used by the
  sampler like any other.
- This applies where the sampler can start at a given point (Bayesian and
  BFBO) and the stated values have a place in the declared search: every value
  inside its declared range (bounds included), no boolean parameter, declared
  relations between parameters satisfied. Otherwise the sampler's own first
  draw is kept. A log-scale value is issued to within floating-point rounding
  of the stated one.
- The stated point never costs a recipe its screening, nor the tuning that
  follows. The samplers never issue a value on a bound of a range and cannot
  reproduce a few others to the last digit; such a value is still issued as
  stated, at its position in its range (for a parameter that depends on
  another, the range that the stated value of that other parameter leaves).
  The same holds when the best screening configuration is handed to full
  tuning to be measured again first: it may be that stated point. Only a point
  with no place in the search at all is refused there, as before. (The first
  version of this change handed the sampler a point it then refused, and a
  recipe whose stated value sat on a bound lost its whole screening; the
  second fixed screening and left the hand-over refusing the same point. An
  independent review caught both before any campaign used them.)
- A recipe that changes no source, searches only publicly exposed fields and
  leaves each at its baseline value is the baseline at its stated point; it
  keeps the sampler's first draw, since that configuration was already
  measured. The comparison is with the baseline's compiled configuration.
  A refinement that only narrows its parent's ranges, and a recipe whose new
  parameter defaults to "no change", are not detected: their first trial
  repeats a measurement.
- `screening_starts_at_designed_point: false` in the loop settings restores the
  earlier behaviour. The point is derived from the recipe alone, so a resumed
  campaign derives the same one; a screening run that was started by an earlier
  version is not continued by this one.
- The registered prediction is still compared with the best screening trial,
  not with the stated one alone; what this change guarantees is that the
  stated configuration is among the trials.
- The roles are told so: every role that proposes is asked to state, for each
  searched parameter, the value it would choose if the recipe were run once,
  inside the declared range and with the change in effect. Before this was
  said, a blind run stated a ratio of one for a recipe whose whole change is
  that ratio, so its first of three trials would have repeated the baseline.

One hazard in this area is older than this change and is not fixed by it. A
recipe that declares a relation between two searched parameters (one must
exceed the other) can be issued a pair that breaks the relation by the
Bayesian or BFBO sampler in a later trial; the screening then ends with an
error and its earlier trials are not recorded. Parameters that are independent
of each other (a start and a length, not a start and an end) avoid it. None of
94 research answers in the blind validation runs declared such a relation.

## Expressing a change the configuration does not have

An idea that varies something the trainer holds fixed usually has no parameter
to set. Discovery can express it at maturity level 3 as an isolated source
patch.

- With a `recipe_config_extension_points` namespace declared for the file it
  edits (see [research](research.md)), the patch can bring its own searchable
  parameters, so screening measures a response to how much, where or when the
  change applies. Declaring one for the training loop is the single most useful
  thing an operator can do for exploration.
- Without one, the roles are asked to propose the change with fixed, stated
  settings and to search an existing parameter alongside it, rather than to
  shelve the idea.
- `maximum_maturity_level` below 3 limits every experiment to what the trainer
  already exposes.

**A patch can be corrected in the same call.** When a proposal carries a diff,
the engine checks it against the exact source text the role was shown: the base
digest, the file named in the headers, whether the diff applies, and whether a
Python file that parsed before still parses after. It also checks that a
change to a file which consumes a recipe parameter carries its base digest: the
roles are told that this is the `blob_sha256` attested on the file's evidence
record, because a proposal without it is rejected before critique. (In the
first blind validation run half of the proposals were lost to an empty digest
that nothing had explained.) A recipe with one parent is
checked along its whole chain of changes; a composition of two parents and a
file not shown in full are left to the compiler. A diff that fails is refused
while another answer is permitted (`research.llm_schema_validation_retries` of
one or more; the mailbox provider uses the maximum), and the role is told why
in the checker's own words: an endpoint model receives the reason as an added
message, a file-answered request states it in the new request. The refused
answer is kept. If no later answer is valid, it is the result of the call,
and the proposal meets the compiler exactly as it would have without the
check, on the first execution, after a restart and on every replay. The check
applies each change in its own fresh directory that holds only that one file,
refuses a diff that does anything other than change that file's content (no
new-file, delete, rename, link or mode sections), follows nothing a diff
creates, repeats no text from the diff, and grants nothing.

**The surfaces of a recipe parameter are stated.** A recipe that adds a
parameter under an operator's extension namespace must declare every surface
the operator binds to that namespace, whether or not its patch changes each of
them; the compiler refuses a narrower list. Nothing told the roles so: in a
blind validation run both the release and this branch lost a recipe to it
after critique and planning. The rule is now in the shared instructions, and a
proposal that omits a bound surface is told which ones to add and may answer
again within the same call. Like every correction in the call, this needs a
provider that permits another answer (`research.llm_schema_validation_retries`
of one or more); the last permitted answer is taken as it is.

**The source evidence a proposal must cite is checked in the call.** A proposal
that changes source, or a setting that is not publicly searchable, must cite
the source record of every file it changes and a source record on every
surface its settings are bound to, including every surface of the parameter
namespace it uses. The instructions say so, and with one training file that
covers every surface the rule is met without thinking about it. On a trainer
whose optimizer, loss and data loading live in different files it is not: in
the first rehearsal on such a trainer a recipe that changed only the optimizer
was refused at the evidence gate, after critique, planning and compilation. A
research answer is now checked with the gate's own rule (one implementation,
`evidence_coverage`), and a proposal that falls short is told which surfaces
no cited record is on and which records it was shown are on them, and may
answer again within the same call. Only records the call's own prompt carried
are named (with `research.static_evidence_projection` a role sees part of the
evidence, and a record it was not shown is refused when cited), and a
shortfall is raised only when records in the prompt can cover all of it: one
the role could not fully correct would spend an answer and still end at the
gate, which decides as before.

**A follow-up can change a file its parent already changed.** A refinement
carries its parent's source changes exactly and adds its own. When its own
change touches a file the parent changed, it applies to the parent's result,
which no evidence record holds. The parent's view therefore lists, under
`source_after_changes`, the text of each such file after the parent's changes
and its SHA-256 (derived by the controller from the supplied file and the
parent's own changes; only for files shown in full). The refinement writes its
diff against that text and copies that digest. A recipe that adds a parameter
may change one file more than once on the condition that every change after
the first states its base digest, so the sequence has one possible result. A
new file and a change to the same path remain refused, and so does a second
change to one file in a composition of several parents, whose changes each
start from the original file. (Found in the blind validation run: before this,
a refinement of a recipe that added a parameter could not add a code change to
the same file at all, and the roles kept such ideas as hypotheses.)

Three properties of that listing matter to an operator:

- The digest is always stated. The text is stated once per distinct result and
  within 200,000 characters per request for all parents together; past that an
  entry says the text is omitted and how it is obtained.
- What is listed depends on the inputs alone. If the check that derives the text
  cannot run (no `git`, no scratch space, a timeout), the stage fails and the
  campaign is resumed. Listing less would change the request, and a resumed
  campaign replays its stored answers by the identity of the request.
- A parameter cannot be consumed by a file whose inherited change states no
  base digest, because the parent's change must be repeated exactly. The role
  is told so in the same call and can consume the parameter elsewhere or make
  the further change with fixed settings. The roles are asked to state the
  digest on every change to a file whose evidence record is supplied, which
  avoids the case.

## Coverage of the kinds of experiment

Nine first-wave roles each choose from their own speciality (data, loss, model,
optimizer, task, literature, systems). A whole kind of experiment can therefore
go untried without anyone deciding against it. In a blind validation run on a
small neural network, ten exploratory first-wave proposals changed the data,
the update rule, the structure and the starting point, and none varied anything
over training, although the shared method's inventory asks about it.

Every new proposal is asked to declare two things about itself:

| field | values |
|---|---|
| `changed_choice` | `data`, `objective`, `optimization`, `trained_parts`, `starting_point`, `duration_and_stages`, `other`: which settled choice of the current recipe the experiment mainly changes (the headings of the method's inventory) |
| `variation_scope` | `uniform` (the same throughout), `over_training`, `across_examples`, `across_parts` (the method's own three ways in which a choice can vary) |

From these declarations and each proposal's status the research engine builds
`exploration_coverage`: per pair, how many experiments were measured (screened
or promoted, so a result exists), are pending (proposed and not yet decided or
run), or never ran (rejected, cut or failed); the scopes and the choices with
neither a measured nor a pending experiment; and the number of experiments
without a declaration. A proposal that never ran does not close the kind it
names. The table is shown in two places: to the exploratory investigator, which
is called last in the first wave and so sees what the rest of its wave
proposed, and to the high-novelty step of later waves, which sees earlier waves
with their outcomes and the proposals made before it in its own wave.

The method tells those roles to read the table as a fourth inventory: for each
listed scope, write down the cheapest informative experiment of that kind that
could run here, or that none could; then choose among all candidates, those
included, by the method's own rule (what an experiment would teach for what it
costs); and report in a finding which listed kinds were considered and why each
was or was not chosen. The table states what has been tried, not what is worth
trying, and names no technique.

What it does not do:

- Declarations are the proposers' own and are not checked. A wrong label makes
  the table wrong. The two fields are read in one other place, the rule that
  fills an oversubscribed first wave (above): there a label that no admitted
  candidate carries moves a candidate ahead of the calling order, as declaring
  an extra surface always could. The label is stored with the proposal, the
  critic sees it beside the experiment it describes, and admission to the wave
  is not acceptance.
- The response contract requires the fields; an answer that omits them is still
  accepted, and the experiment is counted as undeclared. Records written before
  this version are undeclared too. An undeclared experiment may belong to a
  kind that the lists show as open.
- The two axes overlap (a staged change is both about duration and about
  variation over training), `other` is never listed as open, and some values
  do not apply to every learner. The lists are a prompt for a thought, not a
  measure.
- A kind that cannot be run on a system stays listed; the role is asked to say
  so each time.
- In an evidence follow-up round the table is not rebuilt.
- Only recipe parameter namespaces are checked for their surfaces before critique; surfaces
  bound to a configuration mutation or to a declared search parameter are still checked
  by the compiler alone.
- Nothing makes a role choose an open kind. The table makes the omission
  visible and asks for a stated reason.

## Answering research requests through files

`MailboxResearchProvider` is an ordinary research provider whose model answers
through request folders. The engine's prompts, typed decoding, leakage guards,
critic independence and audit apply unchanged. It lets any agent that can read
and write files act as the research model: an interactive assistant session, a
person, or a batch tool.

```yaml
automl:
  research:
    mailbox: discovery-workspace/mailbox
    mailbox_timeout_seconds: 21600
```

Each request folder holds `instructions.txt`, `context_readable.txt` and
`response_schema.json`. The answering agent writes `response.json` and runs:

```bash
python -m tao_automl.discovery.research_mailbox submit discovery-workspace/mailbox/0003
```

`submit` decodes the answer with the engine's own typed schema and confirms
that every citation is one the request made visible, which gives a file the
structural guarantee a structured-output endpoint gives a model. The engine
still validates every submitted answer itself. When the engine rejects an
answer and asks again, the new request states why. A controller that is
restarted waits on the request it already published instead of publishing it
again, reads an answer that was submitted while it was down, and does not count
an interrupted wait as a used answer, however often it is interrupted. A
request that timed out or was aborted is marked `CANCELLED` and can no longer
be answered; when an answer and a cancellation coincide, either the answer is
read or the submitter is told it was cancelled.

## What the defaults cost

| Addition | Cost |
| --- | --- |
| Baseline repeats | Four baseline trainings per campaign, before any research call |
| Replication of candidates | Four trainings per candidate, at most two candidates per generation; about 1.5 trainings per generation when nothing differs from the baseline |
| Exploratory investigator | One research call in the first wave |
| Follow-up category | At most one more category call in a wave that follows a lead |
| Patch correction | At most the configured validation retries per proposing call, only when a diff fails |
| Full-length screening of exploratory recipes | None in phases that already use full-length trials; a quarter of the trial cap, at full length, in promotion-based phases |

## What this does and does not establish

These mechanisms make a class of experiment admissible, give it capacity, judge
its result against measured noise, record when it beats both the baseline and
its author's expectation, and keep it from being cut early. They do not make any
particular discovery certain. Whether a campaign finds something depends on the
research model, the evidence it is given, the maturity and extension points the
operator allows, and the budget. Proposing the idea, accepting it and writing a
patch that works remain the model's judgment. What the agent still cannot do is
run a measurement that is not a training recipe, design a matched control arm
that separates a mechanism from its tuned parameters, measure noise or
replicate a result under scheduler-managed execution, follow up a lead found in
the last generation, or carry what it learned into another campaign. Blind
validation runs on scenarios with hidden improvements are described in
[`examples/open_exploration_validation`](../../examples/open_exploration_validation/README.md).
