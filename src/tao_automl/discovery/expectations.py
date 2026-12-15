# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare measured results with the predictions registered before they ran.

A research loop that only asks "which recipe scored best?" cannot notice that
an experiment behaved differently from what its author predicted. This module
computes, deterministically and from controller-owned measurements only, one
record per screened recipe: the measured change against the baseline, the
interval its proposal predicted, and whether the two disagree by more than
run-to-run noise allows.

Four things keep the comparison honest:

* The noise scale is measured, by training the unchanged baseline again under
  other seeds, or declared by the operator. Without either, records are still
  written but none of them reserves an experiment. Repeats that come out
  identical measure nothing and are treated as no measurement.
* The measured value of a recipe is the best of several tuned runs, so every
  single-run margin is taken at a rate divided by that number of runs.
* A result that passes a loose first screen is trained again under the seeds
  of the baseline repeats. Fresh runs of one fixed configuration carry no
  selection, and pairing each with the baseline run of its seed removes what
  the seed alone explains. What decides is the lower bound of that paired
  improvement.
* Only an improvement that exceeds its own prediction, the baseline, and the
  best recipe it was derived from is a lead. A result that is merely less bad
  than a pessimistic prediction, or a refinement that matches what it refines,
  is reported and spends nothing.

Nothing here promotes, rejects or re-scores a recipe.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
import math
from statistics import NormalDist

from .schema import (
    ExpectationOutcome,
    ExpectationRecord,
    ExperimentResult,
    LearningCurvePoint,
    MetricDirection,
    ResearchProposal,
    effective_research_intent,
)


EXPECTATION_LEDGER_METHOD = "prediction-interval-vs-replicated-baseline-v3"
# Upper bound on the one-sided chance, per record, of calling a recipe whose
# expected result equals the baseline a lead. A lead costs a few experiments
# and one generation of patience, so the rate is set low but not at
# confirmation strength.
LEAD_FALSE_POSITIVE_RATE = 0.01
# Upper bound on the chance, per record, that such a recipe passes the first
# screen and is trained again. Looser on purpose: the screen only decides what
# is worth replicating.
LEAD_SCREEN_RATE = 0.10
# An interim difference must persist over this many consecutive shared curve
# points before it is reported as a temporary loss.
INTERIM_CONSECUTIVE_POINTS = 2
# Fewest paired differences that can decide a replication. With two, the
# Student-t bound is so wide that replication would overrule every result.
MINIMUM_REPLICATION_PAIRS = 3


def oriented_change(value: float, baseline: float, direction: MetricDirection) -> float:
    """Return ``value - baseline`` signed so that a positive number is better."""
    difference = float(value) - float(baseline)
    return difference if direction == MetricDirection.MAXIMIZE else -difference


def _log_beta(a: float, b: float) -> float:
    return math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)


def _regularized_incomplete_beta(x: float, a: float, b: float) -> float:
    """Regularized incomplete beta function by Lentz's continued fraction."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    if x > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _regularized_incomplete_beta(1.0 - x, b, a)
    front = math.exp(a * math.log(x) + b * math.log1p(-x) - _log_beta(a, b)) / a
    tiny = 1e-300
    f, c, d = 1.0, 1.0, 0.0
    for index in range(0, 400):
        m = index // 2
        if index == 0:
            numerator = 1.0
        elif index % 2 == 0:
            numerator = (m * (b - m) * x) / ((a + 2 * m - 1) * (a + 2 * m))
        else:
            numerator = -((a + m) * (a + b + m) * x) / ((a + 2 * m) * (a + 2 * m + 1))
        d = 1.0 + numerator * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + numerator / (c if abs(c) > tiny else tiny)
        delta = c * d
        f *= delta
        if abs(1.0 - delta) < 1e-14:
            break
    return front * (f - 1.0)


def student_t_cdf(value: float, degrees_of_freedom: int) -> float:
    """Cumulative distribution of Student's t."""
    if degrees_of_freedom < 1:
        raise ValueError("degrees of freedom must be positive")
    x = degrees_of_freedom / (degrees_of_freedom + value * value)
    tail = 0.5 * _regularized_incomplete_beta(x, degrees_of_freedom / 2.0, 0.5)
    return 1.0 - tail if value >= 0 else tail


@lru_cache(maxsize=512)
def student_t_quantile(probability: float, degrees_of_freedom: int) -> float:
    """Quantile of Student's t for a probability above one half, by bisection."""
    if not 0.5 < probability < 1.0:
        raise ValueError("probability must lie strictly between 0.5 and 1")
    low, high = 0.0, 1.0
    while student_t_cdf(high, degrees_of_freedom) < probability:
        high *= 2.0
        if high > 1e12:
            raise ValueError("quantile is not representable")
    for _ in range(200):
        middle = 0.5 * (low + high)
        if student_t_cdf(middle, degrees_of_freedom) < probability:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def expected_maximum_of_standard_normals(count: int) -> float:
    """Expected largest of ``count`` independent standard normal draws (Blom)."""
    if count < 1:
        raise ValueError("count must be positive")
    if count == 1:
        return 0.0
    return NormalDist().inv_cdf((count - 0.375) / (count + 0.25))


@dataclass(frozen=True, slots=True)
class BaselineReference:
    """What a recipe is compared with, and how much repeated runs differ.

    ``value`` and ``curve`` are means over ``runs`` trainings of the unchanged
    baseline. ``noise_standard_deviation`` is the run-to-run standard deviation
    of the end-point metric: the sample value over those runs when
    ``noise_is_measured``, otherwise an operator declaration, otherwise None.
    """

    value: float | None
    curve: Mapping[int, float] = field(default_factory=dict)
    noise_standard_deviation: float | None = None
    step_noise: Mapping[int, float] = field(default_factory=dict)
    runs: int = 1
    noise_is_measured: bool = False
    source: str = "single baseline run"
    # End-point value of each baseline run by its training seed, when known;
    # a replicated recipe run is paired with the baseline run of its seed.
    seed_values: Mapping[int, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Require finite values and a consistent description of the noise."""
        if self.runs < 1:
            raise ValueError("a baseline reference rests on at least one run")
        for value in (self.value, self.noise_standard_deviation):
            if value is not None and not math.isfinite(float(value)):
                raise ValueError("baseline reference values must be finite")
        if self.noise_standard_deviation is not None and self.noise_standard_deviation <= 0:
            raise ValueError("a noise standard deviation must be positive to be usable")
        if self.noise_is_measured and (self.runs < 2 or self.noise_standard_deviation is None):
            raise ValueError("measured noise requires at least two baseline runs")

    def margin(
        self, false_positive_rate: float = LEAD_FALSE_POSITIVE_RATE, comparisons: int = 1,
    ) -> float | None:
        """Smallest difference from the reference that noise rarely produces.

        Measured noise uses Student's t with ``runs - 1`` degrees of freedom on
        the difference between one new run and the mean of ``runs`` baseline
        runs. Declared noise is taken as known and compares one run with one.
        ``comparisons`` is the number of runs the compared value was chosen
        from; the rate is divided by it, which bounds the chance that the best
        of them exceeds the margin by ``false_positive_rate``.
        """
        if self.noise_standard_deviation is None:
            return None
        return self._margin(self.noise_standard_deviation, false_positive_rate / max(1, comparisons))

    def step_margin(self, step: int, false_positive_rate: float = LEAD_FALSE_POSITIVE_RATE) -> float | None:
        """Margin for one interim curve point; never below the end-point noise."""
        if not self.noise_is_measured or step not in self.step_noise:
            return None
        return self._margin(
            max(self.step_noise[step], self.noise_standard_deviation or 0.0), false_positive_rate
        )

    def paired_margin(
        self, differences: Sequence[float], false_positive_rate: float = LEAD_FALSE_POSITIVE_RATE,
    ) -> float | None:
        """Half-width below the mean of paired differences that noise rarely exceeds.

        The differences are fresh runs of one configuration minus the baseline
        run of the same seed. Their spread is never taken below the measured
        single-run noise: pairing may remove variance, but four numbers that
        happen to agree are not evidence of none.
        """
        count = len(differences)
        if count < MINIMUM_REPLICATION_PAIRS or self.noise_standard_deviation is None:
            return None
        center = sum(differences) / count
        spread = math.sqrt(sum((item - center) ** 2 for item in differences) / (count - 1))
        spread = max(spread, self.noise_standard_deviation)
        return student_t_quantile(1.0 - false_positive_rate, count - 1) * spread / math.sqrt(count)

    def _margin(self, deviation: float, false_positive_rate: float) -> float:
        if self.noise_is_measured:
            critical = student_t_quantile(1.0 - false_positive_rate, self.runs - 1)
            return critical * deviation * math.sqrt(1.0 + 1.0 / self.runs)
        return NormalDist().inv_cdf(1.0 - false_positive_rate) * deviation * math.sqrt(2.0)

    def basis(self, false_positive_rate: float = LEAD_FALSE_POSITIVE_RATE) -> str:
        """State in words what the margin rests on."""
        if self.noise_standard_deviation is None:
            return (
                "no measured or declared run-to-run noise; a single run is compared with a "
                "single run, so the outcome is reported and reserves no experiment"
                + ("" if self.runs < 2 else " (the repeated baseline runs were identical)")
            )
        if self.noise_is_measured:
            return (
                f"Student-t margin at one-sided rate {false_positive_rate:g} from the sample "
                f"standard deviation of {self.runs} baseline runs under different seeds; "
                "compared with their mean"
            )
        return (
            f"normal margin at one-sided rate {false_positive_rate:g} from the operator-declared "
            "run-to-run standard deviation; one run compared with one run"
        )


def baseline_reference(
    metric: str,
    direction: MetricDirection,
    runs: Sequence[tuple[Mapping[str, float], Sequence[LearningCurvePoint]]],
    *,
    declared_noise_standard_deviation: float | None = None,
    source: str = "",
    seeds: Sequence[int] | None = None,
) -> BaselineReference:
    """Summarize one or more trainings of the unchanged baseline.

    ``runs`` holds ``(metrics, learning_curve)`` per training, the verified
    baseline first, and ``seeds`` the training seed of each when known. Runs
    that lack the metric are ignored. Curve steps are summarized only where
    every run reports the metric. Repeats whose end-point values are all
    identical measure no noise (a trainer that ignores its seed produces
    exactly that), so they are summarized as a mean with no measured noise and
    any declared value is used instead.
    """
    del direction  # the reference is direction-free; changes are oriented by the caller
    if seeds is not None and len(seeds) != len(runs):
        raise ValueError("one seed per baseline run is required when seeds are given")
    indexed = [
        (index, metrics, curve) for index, (metrics, curve) in enumerate(runs) if metric in metrics
    ]
    usable = [(metrics, curve) for _, metrics, curve in indexed]
    if not usable:
        return BaselineReference(value=None, source=source or "no baseline run carries the metric")
    values = [float(metrics[metric]) for metrics, _ in usable]
    seed_values = (
        {} if seeds is None
        else {int(seeds[index]): float(metrics[metric]) for index, metrics, _ in indexed}
    )
    count = len(values)
    mean = sum(values) / count
    per_run = [
        {point.step: float(point.metrics[metric]) for point in curve if metric in point.metrics}
        for _, curve in usable
    ]
    # A step is summarized where every run that has a curve reports it; a run
    # without any curve does not erase the others' trajectory.
    with_curves = [item for item in per_run if item]
    shared = set(with_curves[0]) if with_curves else set()
    for item in with_curves[1:]:
        shared &= set(item)
    curve_mean = {
        step: sum(item[step] for item in with_curves) / len(with_curves) for step in sorted(shared)
    }

    def deviation(samples: Sequence[float]) -> float:
        center = sum(samples) / len(samples)
        return math.sqrt(sum((sample - center) ** 2 for sample in samples) / (len(samples) - 1))

    spread = deviation(values) if count >= 2 else 0.0
    if count >= 2 and spread > 0:
        return BaselineReference(
            value=mean,
            curve=curve_mean,
            noise_standard_deviation=spread,
            step_noise=(
                {step: deviation([item[step] for item in with_curves]) for step in curve_mean}
                if len(with_curves) >= 2 else {}
            ),
            runs=count,
            noise_is_measured=True,
            source=source or f"mean of {count} baseline runs under different seeds",
            seed_values=seed_values,
        )
    declared = declared_noise_standard_deviation
    if declared is not None and (
        isinstance(declared, bool) or not math.isfinite(float(declared)) or declared <= 0
    ):
        raise ValueError("declared noise standard deviation must be finite and positive")
    label = source or ("single baseline run" if count == 1 else f"mean of {count} baseline runs")
    if count >= 2:
        label += "; the repeated runs were identical, so they measure no run-to-run noise"
    return BaselineReference(
        value=mean,
        curve=curve_mean,
        noise_standard_deviation=None if declared is None else float(declared),
        runs=count,
        noise_is_measured=False,
        source=label,
        seed_values=seed_values,
    )


def _interim_shortfall(
    candidate: Sequence[LearningCurvePoint],
    reference: BaselineReference,
    metric: str,
    direction: MetricDirection,
    false_positive_rate: float,
) -> tuple[float, int, bool | None] | None:
    """Describe how far the candidate trailed the baseline before its last step.

    Returns ``(largest shortfall, its step, persisted)``. ``persisted`` is True
    when the shortfall exceeded the per-step noise margin on consecutive shared
    points, False when it did not, and None when the per-step noise was not
    measured. ``None`` overall means no interim step is shared with the
    baseline curve. Steps are matched by number, without interpolation: a
    recipe that changes how steps relate to training progress shares none.
    """
    points = [point for point in candidate if metric in point.metrics]
    if len(points) < 2:
        return None
    last_step = points[-1].step
    shared = [point for point in points if point.step < last_step and point.step in reference.curve]
    if not shared:
        return None
    worst: tuple[float, int] | None = None
    run, longest, judged = 0, 0, True
    for point in shared:
        shortfall = -oriented_change(point.metrics[metric], reference.curve[point.step], direction)
        if worst is None or shortfall > worst[0]:
            worst = (shortfall, point.step)
        margin = reference.step_margin(point.step, false_positive_rate)
        if margin is None:
            judged = False
            continue
        run = run + 1 if shortfall > margin else 0
        longest = max(longest, run)
    assert worst is not None
    # Fewer shared points than the rule needs cannot show persistence.
    if len(shared) < INTERIM_CONSECUTIVE_POINTS:
        judged = False
    return worst[0], worst[1], (longest >= INTERIM_CONSECUTIVE_POINTS) if judged else None


def build_expectation_ledger(
    *,
    metric: str,
    direction: MetricDirection,
    reference: BaselineReference,
    proposals_by_recipe: Mapping[str, ResearchProposal],
    representatives: Mapping[str, ExperimentResult],
    trial_counts: Mapping[str, int] | None = None,
    replications: Mapping[str, Mapping[int, float]] | None = None,
    replication_attempts: Mapping[str, int] | None = None,
    false_positive_rate: float = LEAD_FALSE_POSITIVE_RATE,
    screen_rate: float = LEAD_SCREEN_RATE,
) -> tuple[ExpectationRecord, ...]:
    """Build one record per recipe that has a proposal, in recipe-id order.

    ``representatives`` holds each recipe's faithful representative screening
    result, exactly the one whose metrics the evidence packet reports, and
    ``trial_counts`` the number of faithful runs it was chosen from.
    ``replications`` holds, per recipe, the primary metric of fresh runs of
    that representative configuration by training seed; only seeds for which
    the reference holds a baseline run are used. ``replication_attempts``
    holds how many such runs were planned, so a record can say when too few of
    them were usable. A recipe without a
    representative, without a registered prediction, or measured without a
    baseline value is recorded as not comparable with the reason; it is never
    dropped, so the ledger shows what could not be judged.
    """
    if not 0.0 < false_positive_rate < 0.5 or not 0.0 < screen_rate < 0.5:
        raise ValueError("false-positive and screen rates must lie strictly between 0 and 0.5")
    margin = reference.margin(false_positive_rate)
    tolerance = 0.0 if margin is None else margin
    basis = reference.basis(false_positive_rate)
    counts = dict(trial_counts or {})
    repeated = dict(replications or {})
    records: list[ExpectationRecord] = []
    for recipe_id in sorted(proposals_by_recipe):
        proposal = proposals_by_recipe[recipe_id]
        prediction = proposal.predicted_effect
        result = representatives.get(recipe_id)
        selected_from = max(1, int(counts.get(recipe_id, 1)))
        strict = reference.margin(false_positive_rate, selected_from)
        allowance = 0.0 if strict is None or margin is None else strict - margin
        # What is already known to be reachable: the baseline, and the best
        # measured recipe this one was derived from.
        incumbent = 0.0
        if reference.value is not None:
            for parent_id in proposal.parent_recipe_ids:
                parent = representatives.get(parent_id)
                if parent is not None and metric in parent.metrics:
                    incumbent = max(incumbent, oriented_change(
                        float(parent.metrics[metric]), reference.value, direction))
        common = {
            "record_id": f"expectation:{recipe_id}",
            "recipe_id": recipe_id,
            "proposal_id": proposal.proposal_id,
            "research_intent": effective_research_intent(proposal.research_intent),
            "metric": metric,
            "tolerance": tolerance,
            "tolerance_basis": basis,
            "baseline_value": reference.value,
            "predicted_change_low": None if prediction is None else prediction.expected_change_low,
            "predicted_change_high": None if prediction is None else prediction.expected_change_high,
            "transient_degradation_predicted": (
                None if prediction is None else prediction.transient_degradation_expected
            ),
            "generation_number": proposal.generation_number,
            "noise_standard_deviation": reference.noise_standard_deviation,
            "noise_runs": reference.runs,
            "selection_allowance": allowance,
            "selected_from_trials": selected_from,
            "baseline_source": reference.source,
            "method": EXPECTATION_LEDGER_METHOD,
            "incumbent_change": incumbent,
        }
        reason = None
        if result is None or metric not in result.metrics:
            reason = "no faithful completed result carries the primary metric"
        elif reference.value is None:
            reason = "no baseline value exists for the primary metric"
        elif prediction is None:
            reason = "the proposal registered no typed prediction"
        if reason is not None:
            observed = None if result is None else result.metrics.get(metric)
            records.append(ExpectationRecord(
                **common,
                outcome=ExpectationOutcome.NOT_COMPARABLE,
                observed_value=observed,
                observed_change=(
                    None if observed is None or reference.value is None
                    else oriented_change(observed, reference.value, direction)
                ),
                experiment_id=None if result is None else result.experiment_id,
                note=reason,
            ))
            continue
        observed = float(result.metrics[metric])
        change = oriented_change(observed, reference.value, direction)
        if change > prediction.expected_change_high + tolerance + allowance:
            outcome = ExpectationOutcome.UNEXPECTED_IMPROVEMENT
        elif change < prediction.expected_change_low - tolerance:
            outcome = ExpectationOutcome.UNEXPECTED_DEGRADATION
        else:
            outcome = ExpectationOutcome.AS_PREDICTED
        # A lead must exceed everything that would make it unsurprising.
        bar = max(prediction.expected_change_high, incumbent, 0.0)
        screen = reference.margin(screen_rate, selected_from)
        candidate = bool(screen is not None and change > bar + screen)
        lead = bool(strict is not None and change > bar + strict)
        differences = [
            oriented_change(float(value), reference.seed_values[seed], direction)
            for seed, value in sorted(repeated.get(recipe_id, {}).items())
            if seed in reference.seed_values
        ]
        paired = reference.paired_margin(differences, false_positive_rate)
        replication: dict[str, float | int] = {}
        if paired is not None:
            replicated_change = sum(differences) / len(differences)
            replication = {
                "replication_runs": len(differences),
                "replicated_change": replicated_change,
                "replication_margin": paired,
            }
            # Fresh runs of one fixed configuration decide; the selected
            # screening run no longer does.
            lead = bool(replicated_change - paired > bar)
        if lead:
            outcome = ExpectationOutcome.UNEXPECTED_IMPROVEMENT
        shortfall = _interim_shortfall(
            result.learning_curve, reference, metric, direction, false_positive_rate,
        )
        transient: bool | None = None
        notes: list[str] = []
        if shortfall is None:
            notes.append("no interim step is shared with the baseline curve; the trajectory was not compared")
        elif shortfall[2] is None:
            notes.append(
                "the interim trajectory is reported without a verdict: its point-by-point "
                "noise was not measured"
            )
        else:
            # A temporary loss is one that persisted beyond interim noise during
            # the run and was no longer present at the measured end point.
            transient = bool(shortfall[2] and change >= -tolerance)
            if transient and not prediction.transient_degradation_expected:
                notes.append(
                    "the run fell behind the baseline during training and recovered; "
                    "this was not predicted"
                )
            if prediction.transient_degradation_expected and not transient:
                notes.append("a temporary loss was predicted and was not observed")
        planned = int((replication_attempts or {}).get(recipe_id, 0))
        if planned and paired is None:
            notes.append(
                f"{planned} further trainings of this configuration were planned but fewer than "
                f"{MINIMUM_REPLICATION_PAIRS} were usable; judged by the single screening run"
            )
        if paired is not None and not lead:
            notes.append(
                f"trained again under {len(differences)} other seeds: the paired improvement "
                "is not shown to exceed the prediction, the baseline and the incumbent"
            )
        elif candidate and paired is None and not lead:
            notes.append(
                "passed the first screen but was not trained again; a single screening run "
                "does not show it beyond the stricter single-run margin"
            )
        elif outcome == ExpectationOutcome.UNEXPECTED_IMPROVEMENT and not lead:
            notes.append(
                "better than predicted, but not shown to exceed the baseline and the incumbent "
                "beyond noise; reported, reserves no experiment"
            )
        records.append(ExpectationRecord(
            **common,
            **replication,
            outcome=outcome,
            lead=lead,
            candidate=candidate,
            observed_value=observed,
            observed_change=change,
            transient_degradation_observed=transient,
            largest_interim_shortfall=None if shortfall is None else shortfall[0],
            largest_interim_shortfall_step=None if shortfall is None else shortfall[1],
            experiment_id=result.experiment_id,
            note="; ".join(notes),
        ))
    return tuple(records)


def replication_candidates(
    ledger: Sequence[ExpectationRecord], generation_number: int, limit: int,
) -> tuple[ExpectationRecord, ...]:
    """Return the results of one generation worth training again, largest first.

    A candidate passed the loose first screen and has not been replicated. At
    most ``limit`` are returned, so the cost of replication is bounded per
    generation whatever the screen lets through.
    """
    eligible = [
        record for record in ledger
        if record.candidate and record.replication_runs is None
        and record.generation_number == generation_number and record.observed_change is not None
    ]
    eligible.sort(key=lambda record: (-(record.observed_change - max(
        record.predicted_change_high or 0.0, record.incumbent_change, 0.0)), record.recipe_id))
    return tuple(eligible[:max(0, limit)])


def unexpected_records(ledger: Sequence[ExpectationRecord]) -> tuple[ExpectationRecord, ...]:
    """Return the records whose measured end point left the predicted interval.

    These are what the result analyst must account for and what a follow-up
    proposal may cite. They do not by themselves reserve experiments; see
    :func:`open_leads`.
    """
    return tuple(record for record in ledger if record.outcome.is_unexpected)


def open_leads(
    ledger: Sequence[ExpectationRecord], generation_number: int,
) -> tuple[ExpectationRecord, ...]:
    """Return the leads produced by the given generation.

    A lead reserves follow-up capacity in the generation after the one that
    produced it, and withholds a plateau verdict for that one generation. It
    then expires whether or not anything pursued it, so one surprising result
    can neither hold a campaign open nor claim capacity indefinitely.
    """
    return tuple(
        record for record in ledger
        if record.lead and record.generation_number == generation_number
    )


__all__ = [
    "EXPECTATION_LEDGER_METHOD",
    "LEAD_FALSE_POSITIVE_RATE",
    "LEAD_SCREEN_RATE",
    "MINIMUM_REPLICATION_PAIRS",
    "replication_candidates",
    "BaselineReference",
    "baseline_reference",
    "build_expectation_ledger",
    "expected_maximum_of_standard_normals",
    "open_leads",
    "oriented_change",
    "student_t_cdf",
    "student_t_quantile",
    "unexpected_records",
]
