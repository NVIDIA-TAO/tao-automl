# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The layout of the ``propose_trial`` step: the search space is resolved and checked before any
trial; the ``build`` list is the trial proposer's Job, which gives the round's train step the
``hyperparameters`` slot.

The cases of tao-khai's ``test_cv_gear_hpo_steps.py`` (``prepare_propose_trial`` and
``propose_trial`` on a stand-in plan), on the pure layout decision: the plan fields the builders
read arrive as the layout's ``state``, and what they did to the plan is the ``build`` list and
the gear's ``state`` the layout returns. ``resolved`` stands in for the engine: it reads the
request's references from the returned state and the stand-in binding.
"""

import unittest
from copy import deepcopy

from fixture_model import MODEL, configuration
from gear_files import component, gear_defaults
from khai.core.cv.validation import check_json
from khai.core.cv.workflows.steps import BuildEntry
from khai.core.errors import KhaiError
from khai.op.decisions import DecisionCall
from khai_automl.gear.decisions.layout import (
    COMPONENT,
    decide_layout,
    layout_propose_trial,
)
from khai_automl.gear.decisions.propose import propose

OPTIONS = {"method": "random", "seed": 0, "default_first": True, "space": None}
BINDING = {"model": MODEL, "config": {"seed": 7}}


def toy_state(**overrides):
    """The plan state of round 1 of a run on the fixture model: enough for the layout, which
    reads the configuration, the round, the workflow's steps and the gear's defaults and state.
    """
    state = {
        "model": MODEL,
        "configuration": configuration(),
        "round": 1,
        "rounds": 4,
        "kpi": None,
        "steps": [],
        "sources": {},
        "defaults": gear_defaults(),
        "trial_history": [],
        "hpo_space": None,
    }
    state.update(overrides)
    return state


def layout(options, state):
    """The layout of one step, its input and output checked against the component's schemas."""
    request = {"schema_version": 1, "step_id": "trial", "options": options, "state": state}
    check_json(request, component(COMPONENT)["request"], "layout request")
    result = layout_propose_trial(request)
    check_json(result, component(COMPONENT)["result"], "layout result")
    return result


def next_round(state, laid_out):
    """The state of the round after ``state``'s: the layout's state stored, and the steps that
    gave the round's proposal and evaluation as the slots' sources.
    """
    done = state["round"]
    sources = {"hyperparameters": f"i{done}_trial", "evaluation": f"i{done}_evaluate"}
    return {**state, **deepcopy(laid_out["state"]), "round": done + 1, "sources": sources}


def resolved(laid_out, state):
    """The proposer's request as the engine would send it: ``{$state: name}`` read from the
    layout's state (the gear's names) or the plan state, ``{$context: path}`` the member of the
    run's context document (``model``/``configuration``/``binding`` here).
    """
    values = {**state, **laid_out["state"]}
    context = {
        "model": MODEL,
        "configuration": state["configuration"],
        "binding": BINDING,
        "methods": (state.get("defaults") or {}).get("methods"),
    }
    request = {}
    for key, value in laid_out["build"][0]["request"].items():
        if isinstance(value, dict) and set(value) == {"$state"}:
            value = values[value["$state"]]
        elif isinstance(value, dict) and set(value) == {"$context"}:
            member = context
            for part in value["$context"].split("."):
                member = member[part]
            value = member
        request[key] = deepcopy(value)
    return request


class PrepareProposeTrialTests(unittest.TestCase):
    def test_the_models_default_space_is_resolved(self):
        params = layout(OPTIONS, toy_state())["state"]["hpo_space"]["params"]
        self.assertEqual(
            sorted(params), ["train.epochs", "train.learning_rate", "train.optimizer"]
        )
        self.assertEqual(params["train.learning_rate"]["scale"], "log")
        self.assertEqual(params["train.optimizer"]["choices"], ["adamw", "sgd"])

    def test_the_workflows_space_changes_merge_over_the_default(self):
        options = {**OPTIONS, "space": {"params": {"train.learning_rate": None}}}
        params = layout(options, toy_state())["state"]["hpo_space"]["params"]
        self.assertNotIn("train.learning_rate", params)
        self.assertIn("train.epochs", params)

    def test_a_space_change_may_name_choices(self):
        """The ``space`` option is read as the JSON it travels as: a ``choices`` list narrows a
        param."""
        options = {**OPTIONS, "space": {"params": {"train.optimizer": {"choices": ["sgd"]}}}}
        params = layout(options, toy_state())["state"]["hpo_space"]["params"]
        self.assertEqual(params["train.optimizer"]["choices"], ["sgd"])

    def test_a_model_without_a_configuration_schema_fails(self):
        for missing in (None, {}):
            with self.assertRaisesRegex(KhaiError, "configuration schema"):
                layout(OPTIONS, toy_state(configuration=missing))

    def test_an_unknown_or_invalid_space_fails_before_any_job(self):
        """A param no tunable field owns is ``hpo_field_not_tunable``; a domain outside the
        field's declared range is ``hpo_domain_widened``."""
        cases = {
            "hpo_field_not_tunable": {"train.nope": {"low": 0, "high": 1}},
            "hpo_domain_widened": {"train.learning_rate": {"low": 0.0, "high": 1.0}},
        }
        for code, params in cases.items():
            with self.assertRaises(KhaiError) as ctx:
                layout({**OPTIONS, "space": {"params": params}}, toy_state())
            self.assertEqual(ctx.exception.code, code)

    def test_fixed_epochs_conflicting_with_a_searched_epochs_fails(self):
        steps = [{"step": "train", "options": {"tuning": "hyperparameters", "epochs": 5}}]
        with self.assertRaisesRegex(KhaiError, "epochs"):
            layout(OPTIONS, toy_state(steps=steps))
        # the same workflow without the epochs fix lays out fine
        steps = [{"step": "train", "options": {"tuning": "hyperparameters"}}]
        layout(OPTIONS, toy_state(steps=steps))

    def test_a_grid_the_trials_do_not_cover_fails_at_build(self):
        # the fixture grid has 3 (lr) x 10 (epochs) x 2 (optimizer) = 60 points; the trials
        # must cover it exactly — fewer leaves points untried, more has no point left
        for rounds in (4, 80):
            with self.assertRaises(KhaiError) as ctx:
                layout({**OPTIONS, "method": "grid"}, toy_state(rounds=rounds))
            self.assertIn("60", str(ctx.exception))
            self.assertIn(str(rounds - 1), str(ctx.exception))
        # 60 grid trials plus the default-first trial cover the grid
        layout({**OPTIONS, "method": "grid"}, toy_state(rounds=61))
        # without default_first the 60 rounds themselves are the grid trials
        layout({**OPTIONS, "method": "grid", "default_first": False}, toy_state(rounds=60))

    def test_bayesian_without_a_kpi_objective_fails_at_build(self):
        # bayesian optimizes the KPI's first objective; a plan with no KPI has none to optimize
        with self.assertRaisesRegex(KhaiError, "bayesian"):
            layout({**OPTIONS, "method": "bayesian"}, toy_state())
        # a KPI objective lets it lay out
        kpi = {"objectives": [{"metric": "iou", "direction": "maximize"}]}
        layout({**OPTIONS, "method": "bayesian"}, toy_state(kpi=kpi))

    def test_the_resolved_space_is_kept_not_resolved_again(self):
        """Once the gear's state holds the space, a later round reuses it: the space is resolved
        and checked once, before the first trial."""
        first = layout(OPTIONS, toy_state())
        later = next_round(toy_state(), first)
        later["configuration"] = None  # nothing left to resolve a space from
        self.assertEqual(layout(OPTIONS, later)["state"]["hpo_space"], first["state"]["hpo_space"])


class ProposeTrialTests(unittest.TestCase):
    def test_the_request_carries_the_space_method_seed_and_gives_the_slot(self):
        state = toy_state()
        second = next_round(state, layout(OPTIONS, state))
        laid_out = layout(OPTIONS, second)
        self.assertEqual(len(laid_out["build"]), 1)
        entry = laid_out["build"][0]
        self.assertEqual(entry["component"], "hpo.propose")
        self.assertEqual(entry["give"], {"hyperparameters": ["hyperparameters"]})
        request = resolved(laid_out, second)
        self.assertEqual(request["model"], "hpo-fixture")
        self.assertEqual(request["trial"], 2)
        self.assertEqual(request["trials"], 4)
        self.assertEqual(request["method"], "random")
        self.assertEqual(request["seed"], 0)
        self.assertTrue(request["default_first"])
        self.assertEqual(request["base_config"], {"seed": 7})
        self.assertEqual(sorted(request["space"]["params"]),
                         ["train.epochs", "train.learning_rate", "train.optimizer"])
        self.assertEqual(request["grid_points"], 3)
        self.assertEqual(request["sample_attempts"], 20)
        self.assertEqual(len(request["history"]), 1)
        self.assertEqual(request["history"][0]["hyperparameters"]["$from"], "i1_trial")

    def test_later_rounds_reference_the_finished_trials_with_null_fallbacks(self):
        state = toy_state()
        second = next_round(state, layout(OPTIONS, state))
        history = resolved(layout(OPTIONS, second), second)["history"]
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["hyperparameters"]["$from"], "i1_trial")
        self.assertEqual(history[0]["hyperparameters"]["path"], ["hyperparameters"])
        self.assertIsNone(history[0]["hyperparameters"]["else"])
        self.assertEqual(history[0]["evaluation"]["$from"], "i1_evaluate")
        self.assertEqual(history[0]["evaluation"]["path"], [])
        self.assertIsNone(history[0]["evaluation"]["else"])

    def test_bayesian_carries_the_kpi_objective_and_its_settings(self):
        """Method ``bayesian`` adds ``objective`` (the KPI's first objective's metric and
        direction) and ``bayesian`` (the gear's defaults) to the request; ``random`` and ``grid``
        carry neither."""
        kpi = {"objectives": [{"metric": "mean_expression_iou", "direction": "maximize"}]}
        options = {**OPTIONS, "method": "bayesian"}
        state = toy_state(kpi=kpi)
        request = resolved(layout(options, state), state)
        self.assertEqual(
            request["objective"],
            {"metric": "mean_expression_iou", "direction": "maximize"},
        )
        self.assertEqual(
            request["bayesian"],
            {"initial_trials": 2, "candidates": 512, "xi": 0.01},
        )
        # a missing direction defaults to maximize (a hand-built plan; a built one is resolved)
        state = toy_state(kpi={"objectives": [{"metric": "iou"}]})
        self.assertEqual(resolved(layout(options, state), state)["objective"]["direction"], "maximize")
        for method in ("random", "grid"):
            # the fixture grid has 60 points: grid needs 60 trials plus the default-first one
            state = toy_state(rounds=61 if method == "grid" else 4, kpi=kpi)
            request = resolved(layout({**OPTIONS, "method": method}, state), state)
            self.assertNotIn("objective", request)
            self.assertNotIn("bayesian", request)

    def test_the_spaces_own_grid_points_and_attempts_win_over_the_gears_defaults(self):
        space = {"params": {"train.optimizer": None, "train.epochs": None}, "grid_points": 5, "sample_attempts": 7}
        state = toy_state(rounds=6)
        request = resolved(layout({**OPTIONS, "method": "grid", "space": space}, state), state)
        self.assertEqual((request["grid_points"], request["sample_attempts"]), (5, 7))

    def test_the_history_grows_by_one_record_per_round(self):
        state, sizes = toy_state(), []
        for _ in range(4):
            laid_out = layout(OPTIONS, state)
            sizes.append(len(laid_out["state"]["trial_history"]))
            state = next_round(state, laid_out)
        self.assertEqual(sizes, [0, 1, 2, 3])
        sources = [record["hyperparameters"]["$from"] for record in state["trial_history"]]
        self.assertEqual(sources, ["i1_trial", "i2_trial", "i3_trial"])

    def test_a_later_round_without_the_slots_sources_fails(self):
        state = {**next_round(toy_state(), layout(OPTIONS, toy_state())), "sources": {"hyperparameters": "i1_trial"}}
        with self.assertRaisesRegex(KhaiError, "evaluation") as ctx:
            layout(OPTIONS, state)
        self.assertEqual(ctx.exception.code, "invalid_workflow")

    def test_an_unknown_method_fails(self):
        request = {"schema_version": 1, "options": {**OPTIONS, "method": "annealing"}, "state": toy_state()}
        with self.assertRaisesRegex(KhaiError, "annealing"):
            layout_propose_trial(request)


class LayoutContractTests(unittest.TestCase):
    def test_every_build_entry_has_tao_khais_build_entry_shape(self):
        for options in (OPTIONS, {**OPTIONS, "method": "bayesian"}):
            state = toy_state(kpi={"objectives": [{"metric": "iou"}]})
            for entry in layout(options, state)["build"]:
                BuildEntry.check(entry, "build entry")

    def test_the_laid_out_request_is_one_the_proposer_takes(self):
        """Round 1's request, resolved, meets the proposer's request schema and gives the default
        trial; round 2's, its history links read from round 1's results, gives a draw."""
        state = toy_state()
        first = layout(OPTIONS, state)
        request = resolved(first, state)
        check_json(request, component("hpo.propose")["request"], "proposer request")
        default = propose(request)
        self.assertTrue(default["default"])
        second = next_round(state, first)
        request = resolved(layout(OPTIONS, second), second)
        results = {"i1_trial": default, "i1_evaluate": {"metrics": {"score": 0.5}}}
        request["history"] = [
            {"hyperparameters": results["i1_trial"]["hyperparameters"], "evaluation": results["i1_evaluate"]}
        ]
        check_json(request, component("hpo.propose")["request"], "proposer request")
        proposal = propose(request)
        self.assertEqual((proposal["trial"], proposal["default"]), (2, False))
        self.assertEqual(sorted(proposal["hyperparameters"]), sorted(request["space"]["params"]))

    def test_the_decision_wraps_the_layout_with_its_reason(self):
        request = {"schema_version": 1, "options": OPTIONS, "state": toy_state()}
        decided = decide_layout(DecisionCall(input=request, answer=None, ask=False))
        self.assertEqual(set(decided), {"decision", "reason"})
        self.assertEqual(decided["decision"], layout_propose_trial(request))
        self.assertTrue(decided["reason"])


if __name__ == "__main__":
    unittest.main()
