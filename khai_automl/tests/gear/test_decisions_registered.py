# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The hpo gear's decisions as the plug-in registers them: exactly the components ``gear.yaml``
names, each with valid JSON Schemas (those of ``components.yaml``), offered through the one
operation ``decide`` and run by tao-khai's ``decide`` flow.
"""

import os
import unittest
from unittest import mock

from fixture_model import MODEL, configuration
from gear_files import GEAR, declared, gear_defaults
from khai.core.cv.vocab import Operation
from khai.core.cv.workflows.engine import ENGINE_ENTRY
from khai.core.errors import KhaiError, ValidationError
from khai.core.validation import validate_schema
from khai.op import plugins
from khai.op.container import describe
from khai.op.decisions import decide
from khai.op.plugins import Registries
from khai_automl.gear.decisions import DECISIONS
from khai_automl.ops import plugin
from khai_automl.ops.plugin import PLUGIN

POINTS = {"next_trial": "hpo.propose"}  # the decision points of gear.yaml
LAYOUTS = {"propose_trial": "hpo.propose_trial.layout"}  # step type -> its layout (steps.yaml)
PROPOSE = {
    "schema_version": 1, "model": "any-model", "method": "random", "seed": 0, "trial": 2, "trials": 4,
    "default_first": True, "base_config": {}, "grid_points": 3, "sample_attempts": 20, "history": [],
    "space": {"params": {"lr": {"low": 1e-6, "high": 1e-3, "scale": "log", "type": "number"}}},
}
LAYOUT = {
    "schema_version": 1,
    "step_id": "i1_trial",
    "options": {"method": "random", "seed": 0, "default_first": True, "space": None},
    "state": {
        "model": MODEL, "configuration": configuration(), "round": 1, "rounds": 4, "kpi": None, "steps": [],
        "sources": {}, "defaults": gear_defaults(), "trial_history": [], "hpo_space": None,
    },
}
INPUTS = {"hpo.propose": PROPOSE, "hpo.propose_trial.layout": LAYOUT}  # component -> a valid input


def registered():
    """The decisions the plug-in registers, by component."""
    tables = Registries()
    PLUGIN.register(tables)
    return tables.decisions


def described():
    """The describe document of an image that runs only the hpo stack."""
    with plugins.installed(PLUGIN), mock.patch.dict(os.environ, {plugins.KHAI_STACK_ENV: PLUGIN.name}):
        plugins.reset()
        try:
            return describe()
        finally:
            plugins.reset()


class RegisteredDecisionsTests(unittest.TestCase):
    def test_the_plug_in_registers_exactly_the_decisions_gear_yaml_names(self):
        named = {point: entry["component"] for point, entry in declared("gear.yaml")["decisions"].items()}
        self.assertEqual(named, POINTS)
        layouts = {name: step["layout"] for name, step in declared("steps.yaml").items() if "layout" in step}
        self.assertEqual(layouts, LAYOUTS)
        self.assertEqual(set(registered()), {*POINTS.values(), *LAYOUTS.values()})
        self.assertEqual(set(registered()), set(DECISIONS))

    def test_every_registered_decision_has_the_declared_valid_json_schemas(self):
        components = declared("components.yaml")
        for component, decision in registered().items():
            with self.subTest(component=component):
                validate_schema(decision.input_schema)
                validate_schema(decision.output_schema)
                self.assertEqual(decision.component, component)
                self.assertEqual(decision.input_schema, components[component]["request"])
                self.assertEqual(decision.output_schema, components[component]["result"])
                self.assertIs(decision.decide, DECISIONS[component])
                # neither rule asks: it answers no decision point of its own
                self.assertIsNone(decision.point)

    def test_a_component_registers_once(self):
        tables = Registries()
        PLUGIN.register(tables)
        with self.assertRaises(ValidationError):
            PLUGIN.register(tables)

    def test_a_decision_named_without_a_function_is_the_gears_error(self):
        unnamed = mock.patch.dict(plugin.DECISIONS, {"hpo.unnamed": lambda call: {}})
        with unnamed, self.assertRaisesRegex(KhaiError, "hpo.unnamed"):
            plugin.decisions()


class PlugInTests(unittest.TestCase):
    def test_the_plug_in_is_the_hpo_stack_with_only_decide_and_the_gears_folder(self):
        self.assertEqual(PLUGIN.name, "hpo")
        self.assertEqual(PLUGIN.operations, frozenset({Operation.DECIDE}))
        self.assertIsNone(PLUGIN.packs_root)
        self.assertIsNone(PLUGIN.config_package)
        self.assertEqual(PLUGIN.gear_root, GEAR)
        for name in ("gear.yaml", "steps.yaml", "components.yaml", "workflows/hpo.yaml"):
            self.assertTrue((PLUGIN.gear_root / name).is_file(), name)

    def test_the_describe_document_carries_the_gear_and_its_decisions(self):
        document = described()
        # the stack's decide plus the engine's own operations every image runs
        engine = {step["operation"]: 1 for step in ENGINE_ENTRY["steps"].values()}
        self.assertEqual(document["operations"], {"decide": 1, **engine})
        gear = document["capabilities"]["gears"]["hpo_gear"]
        self.assertEqual(gear["gear"], declared("gear.yaml"))
        self.assertEqual(gear["steps"], declared("steps.yaml"))
        self.assertEqual(list(gear["workflows"]), ["hpo"])
        self.assertEqual({point: entry["component"] for point, entry in gear["decisions"].items()}, POINTS)
        for point, entry in gear["decisions"].items():
            self.assertEqual(entry["input_schema"], dict(registered()[entry["component"]].input_schema), point)
            self.assertEqual(entry["output_schema"], dict(registered()[entry["component"]].output_schema), point)


class DecideFlowTests(unittest.TestCase):
    def test_a_decide_request_runs_each_rule_and_its_result_passes_the_output_schema(self):
        for component, valid in INPUTS.items():
            request = {"component": component, "input": valid, "answer": None}
            for ask in (True, False):
                with self.subTest(component=component, ask=ask):
                    result = decide({**request, "ask": ask}, registered())
                    self.assertEqual(set(result), {"decision", "reason"})
                    self.assertEqual(result["decision"]["schema_version"], 1)
                    self.assertTrue(result["reason"])

    def test_the_proposer_gets_the_models_configuration_in_the_input(self):
        space = {"params": {"train.optimizer": {"choices": ["adamw", "sgd"], "type": "string"}}}
        declared_model = {**PROPOSE, "model": MODEL, "space": space, "configuration": configuration()}
        request = {"component": "hpo.propose", "input": declared_model, "ask": False}
        decision = decide(request, registered())["decision"]
        self.assertIn(decision["hyperparameters"]["train.optimizer"], ("adamw", "sgd"))
        # a value the configuration does not declare tunable is no valid proposal
        untunable = {**declared_model, "space": {"params": {"train.nope": {"low": 0.0, "high": 1.0, "type": "number"}}}}
        with self.assertRaisesRegex(ValueError, "not a tunable field"):
            decide({**request, "input": untunable}, registered())

    def test_an_input_outside_the_schema_is_refused_before_the_rule_runs(self):
        cases = {
            "an unknown method": {**PROPOSE, "method": "annealing"},
            "bayesian without its objective": {**PROPOSE, "method": "bayesian"},
            "an unknown field": {**PROPOSE, "extra": 1},
            "no schema_version": {key: value for key, value in PROPOSE.items() if key != "schema_version"},
        }
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ValidationError):
                decide({"component": "hpo.propose", "input": bad, "ask": False}, registered())
        bad_layout = {**LAYOUT, "state": {**LAYOUT["state"], "round": 0}}
        with self.assertRaises(ValidationError):
            decide({"component": "hpo.propose_trial.layout", "input": bad_layout, "ask": False}, registered())

    def test_the_layout_takes_the_engines_whole_state(self):
        """The engine passes more state than the rule reads, and the gear's own state is null
        until a step sets it."""
        more = {"binding": {"model": MODEL}, "slots": {}, "datasets": {}, "settings": {}, "part": "round",
                "answerer": "policy", "scoring": None, "trained": [], "kept": [], "trial_history": None}
        defaults = {**gear_defaults(), "methods": {"mining": {"default": "knn_embedding"}}}
        whole = {**LAYOUT, "state": {**LAYOUT["state"], **more, "defaults": defaults}}
        request = {"component": "hpo.propose_trial.layout", "input": whole, "ask": False}
        decision = decide(request, registered())["decision"]
        self.assertEqual(decision["state"]["trial_history"], [])
        self.assertEqual(decision["build"][0]["component"], "hpo.propose")

    def test_the_rules_guard_their_own_input_too(self):
        """Called without the decide flow's schema check, a rule still fails explicitly."""
        call = mock.Mock(input={**PROPOSE, "method": "annealing"})
        with self.assertRaisesRegex(ValueError, "annealing"):
            DECISIONS["hpo.propose"](call)
        call = mock.Mock(input={**PROPOSE, "method": "bayesian"})
        with self.assertRaisesRegex(ValueError, "objective and bayesian"):
            DECISIONS["hpo.propose"](call)


if __name__ == "__main__":
    unittest.main()
