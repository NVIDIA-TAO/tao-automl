# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gear's declarations (``gear/``: ``gear.yaml``, ``steps.yaml``, ``components.yaml``,
``workflows/``): they pass tao-khai's declaration checks for the keys tao-khai knows, they say
what the gear's rules do, and the copies of one shape in several files agree.

``REFUSED`` records the keys the gear writes that tao-khai's checker does not know yet; they are
taken out before its checks run. The record is exact: when tao-khai learns a key, the test that
compares it fails, and the key leaves the record.
"""

import unittest
from copy import deepcopy

from gear_files import GEAR, PACKAGE, declared, workflows
from khai.core.cv.workflows.declarations import (
    Declarations,
    GearDeclaration,
    GearEntry,
    builtin,
    installed,
)
from khai.core.cv.workflows.steps import (
    OptionSpec,
    StepType,
    step_gives,
    step_type,
    steps,
)
from khai.core.cv.workflows.validate import check_workflow
from khai.core.validation import validate_json, validate_schema
from khai_automl.gear.decisions import layout, methods, propose

NAME = "hpo_gear"
# The keys the gear writes that tao-khai's checker does not know yet: none — the integrated
# checker takes every key the gear declares (the test below fails when it learns a new one, so
# this record only ever shrinks).
REFUSED = {
    "gear.yaml": [],
    "steps.yaml, a step type": [],
    "steps.yaml, an option": [],
    "the gear's entry": [],
}
WAS_TAO_KHAIS = {  # tao-khai's defaults.py when the values moved: the gear's split, ``Runner.hpo``
    "budget_splits": {"search": 0.9, "reserve": 0.1},
    "grid_points": 3,
    "sample_attempts": 20,
    "bayesian": {"initial_trials": 2, "candidates": 512, "xi": 0.01},
}


def entry():
    """The gear's whole entry, as its files declare it."""
    return {
        "gear": declared("gear.yaml"),
        "steps": declared("steps.yaml"),
        "workflows": workflows(),
        "components": declared("components.yaml"),
    }


def without(document, keys):
    """``document`` without ``keys``."""
    return {key: value for key, value in document.items() if key not in keys}


def known_step(step):
    """A step type with the keys tao-khai's checker refuses taken out."""
    options = {
        name: without(option, REFUSED["steps.yaml, an option"])
        for name, option in step.get("options", {}).items()
    }
    return {**without(step, REFUSED["steps.yaml, a step type"]), "options": options}


def known_entry():
    """The gear's entry with the keys tao-khai's checker refuses taken out."""
    whole = without(entry(), REFUSED["the gear's entry"])
    whole["gear"] = without(whole["gear"], REFUSED["gear.yaml"])
    whole["steps"] = {name: known_step(step) for name, step in whole["steps"].items()}
    return whole


def catalog():
    """The declarations a host would install: tao-khai's bundled ones with this gear's entry in
    place of the bundled copy of it.
    """
    others = {name: gear for name, gear in builtin().gears.items() if name != NAME}
    return Declarations.model_validate({"gears": {**others, NAME: known_entry()}})


def unknown_to(model, document):
    """The keys of ``document`` that ``model`` (a tao-khai declaration shape) does not have (a
    field is known by its alias when it has one: ``schema``)."""
    known = {field.alias or name for name, field in model.model_fields.items()}
    return sorted(set(document) - known)


class CheckerTests(unittest.TestCase):
    def test_the_declarations_pass_tao_khais_checks_for_the_keys_it_knows(self):
        with installed(catalog()):
            self.assertIn("propose_trial", steps())
            step = step_type("propose_trial")
            self.assertEqual(step.gear, NAME)
            self.assertEqual(step_gives({"step": "propose_trial"}), ["hyperparameters"])
            for workflow_id, config in workflows().items():
                self.assertEqual(config["id"], workflow_id)
                self.assertIn(workflow_id, catalog().gears[NAME].workflows)
                # the model's base steps (evaluate, train, keep_best) are another image's
                # declarations, so the whole workflow is checked where every gear is installed
                kept = ("id", "version", "title", "description", "settings")
                own = {**{key: config[key] for key in kept}, "baseline": [], "round": config["round"][:1],
                       "rounds": 1}
                check_workflow(deepcopy(own), f"workflow {workflow_id}")

    def test_the_checker_refuses_exactly_the_recorded_keys(self):
        whole = entry()
        step_keys, option_keys = set(), set()
        for step in whole["steps"].values():
            step_keys.update(unknown_to(StepType, step))
            for option in step.get("options", {}).values():
                option_keys.update(unknown_to(OptionSpec, option))
        refused = {
            "gear.yaml": unknown_to(GearDeclaration, whole["gear"]),
            "steps.yaml, a step type": sorted(step_keys),
            "steps.yaml, an option": sorted(option_keys),
            "the gear's entry": unknown_to(GearEntry, whole),
        }
        self.assertEqual(refused, REFUSED)

    def test_the_whole_entry_passes_now_the_checker_knows_the_keys(self):
        Declarations.model_validate({"gears": {NAME: entry()}})


class GearYamlTests(unittest.TestCase):
    def setUp(self):
        self.gear = declared("gear.yaml")

    def test_the_gear_says_what_it_is_and_what_it_works_on(self):
        self.assertEqual(self.gear["name"], NAME)
        self.assertEqual(self.gear["addresses"], ["task"])
        self.assertEqual(self.gear["state"], ["trial_history", "hpo_space"])
        self.assertIn(self.gear["workflow"], workflows())
        self.assertTrue(self.gear["title"] and self.gear["guide"])
        self.assertTrue((PACKAGE / self.gear["skill"] / "SKILL.md").is_file())

    def test_the_defaults_are_what_tao_khai_held_and_fit_their_schema(self):
        defaults = self.gear["defaults"]
        self.assertEqual(defaults["values"], WAS_TAO_KHAIS)
        validate_schema(defaults["schema"])
        validate_json(defaults["values"], defaults["schema"])
        with self.assertRaises(ValueError):
            validate_json({**defaults["values"], "grid_points": 1}, defaults["schema"])

    def test_the_budget_split_names_the_gears_parts_and_its_shares_sum_to_one(self):
        """tao-khai checks the declared schema only: that the shares sum to 1 is checked here."""
        defaults = self.gear["defaults"]
        split = defaults["values"]["budget_splits"]
        self.assertEqual(set(split), {"search", "reserve"})
        self.assertAlmostEqual(sum(split.values()), 1.0, places=9)
        for broken in ({"search": 1.0}, {"search": 0.5, "reserve": 0.5, "teacher": 0.0}, {"search": 1.5, "reserve": 0.1}):
            with self.assertRaises(ValueError, msg=broken):
                validate_json({**defaults["values"], "budget_splits": broken}, defaults["schema"])

    def test_the_result_schema_holds_the_winning_configuration(self):
        validate_schema(self.gear["result"])
        validate_json({"hyperparameters": {"train.learning_rate": 1e-4}}, self.gear["result"])
        validate_json({}, self.gear["result"])

    def test_each_decision_names_a_declared_component_with_a_summary(self):
        components = declared("components.yaml")
        for point, decision in self.gear["decisions"].items():
            self.assertIn(decision["component"], components, point)
            self.assertTrue(decision["summary"], point)
        # a layout is no decision point: steps.yaml names it, gear.yaml does not
        self.assertEqual(list(self.gear["decisions"]), ["next_trial"])


class StepsAndComponentsTests(unittest.TestCase):
    def setUp(self):
        self.step = declared("steps.yaml")["propose_trial"]
        self.components = declared("components.yaml")

    def test_propose_trial_is_laid_out_by_the_gears_layout_decision(self):
        self.assertEqual(self.step["gear"], NAME)
        self.assertNotIn("build", self.step)
        self.assertEqual(self.step["layout"], layout.COMPONENT)
        self.assertIn(layout.COMPONENT, self.components)
        # the layout's input bounds ``round`` below by 1: the step stands in a round only
        self.assertEqual(self.step["sections"], ["round"])

    def test_every_component_is_answered_by_a_decide_job_with_valid_schemas(self):
        self.assertEqual(set(self.components), {propose.COMPONENT, layout.COMPONENT})
        for name, component in self.components.items():
            self.assertEqual(set(component), {"operation", "summary", "request", "result"}, name)
            self.assertIsNone(component["operation"], name)
            validate_schema(component["request"])
            validate_schema(component["result"])

    def test_the_method_names_are_the_same_everywhere(self):
        names = list(methods.METHODS)
        self.assertEqual(self.step["options"]["method"]["choices"], names)
        self.assertEqual(workflows()["hpo"]["settings"]["method"]["enum"], names)
        for name in (propose.COMPONENT, layout.COMPONENT):
            request = self.components[name]["request"]["properties"]
            method = request.get("method") or request["options"]["properties"]["method"]
            self.assertEqual(method["enum"], names, name)

    def test_the_search_space_shape_is_the_same_everywhere(self):
        space = self.step["options"]["space"]["schema"]
        validate_schema(space)
        setting = without(workflows()["hpo"]["settings"]["space"], ["description"])
        self.assertEqual(setting, space)
        for name in (propose.COMPONENT, layout.COMPONENT):
            self.assertEqual(self.components[name]["request"]["$defs"]["space"], space, name)
        self.assertEqual(self.components[layout.COMPONENT]["result"]["$defs"]["space"], space)

    def test_the_layout_reads_the_gears_defaults_and_returns_its_state_names(self):
        gear = declared("gear.yaml")
        request = self.components[layout.COMPONENT]["request"]
        defaults = without(request["$defs"]["defaults"], ["description"])
        # the engine adds the site's resolved method defaults under ``methods``
        defaults["properties"] = without(defaults["properties"], ["methods"])
        self.assertEqual(defaults, gear["defaults"]["schema"])
        state = self.components[layout.COMPONENT]["result"]["properties"]["state"]
        self.assertEqual(sorted(state["properties"]), sorted(gear["state"]))
        self.assertEqual(sorted(state["required"]), sorted(gear["state"]))

    def test_the_workflow_proposes_trains_evaluates_and_keeps_the_best(self):
        config = workflows()["hpo"]
        self.assertEqual([step["step"] for step in config["round"]], ["propose_trial", "train", "evaluate", "keep_best"])
        self.assertEqual(config["round"][1]["tuning"], "hyperparameters")
        self.assertEqual(sorted(path.name for path in (GEAR / "workflows").iterdir()), ["hpo.yaml"])


if __name__ == "__main__":
    unittest.main()
