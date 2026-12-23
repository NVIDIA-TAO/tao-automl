# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The trial proposer: the default trial first, then deterministic ``random`` draws (deduplicated,
validated, bounded by ``sample_attempts``) or the ``grid`` point of the trial's index.

The cases of tao-khai's ``test_cv_gear_hpo_propose.py``, on the pure function: a declared model's
request carries its configuration (``with_configuration``) where the host looked the model up, and
the request and result contracts are the ``hpo.propose`` schemas of ``components.yaml``."""

import unittest
from itertools import product

from fixture_model import with_configuration
from gear_files import component
from khai.core.cv.validation import check_json
from khai.core.errors import ValidationError
from khai_automl.gear.decisions.propose import propose
from khai_automl.gear.decisions.sampler import (
    check_values,
    draw,
    grid_at,
    grid_size,
)

SPACE = {
    "params": {
        "lr": {"low": 1e-6, "high": 1e-3, "scale": "log", "type": "number"},
        "epochs": {"low": 1, "high": 5, "step": 1, "type": "integer"},
        "opt": {"choices": ["a", "b"], "type": "string"},
    }
}
REQUEST = {
    "schema_version": 1,
    "model": "unknown-model",
    "space": SPACE,
    "method": "random",
    "seed": 0,
    "trial": 2,
    "trials": 4,
    "default_first": True,
    "base_config": {},
    "grid_points": 3,
    "sample_attempts": 20,
    "history": [],
}


class ProposeTests(unittest.TestCase):
    def test_the_default_trial_is_the_empty_config(self):
        request = {**REQUEST, "trial": 1}
        self.assertEqual(
            propose(request),
            {
                "schema_version": 1,
                "trial": 1,
                "hyperparameters": {},
                "default": True,
                "attempts": 1,
            },
        )

    def test_every_proposal_is_a_valid_trial_proposal(self):
        """Each proposal passes the result check the decide flow applies to ``hpo.propose``:
        ``check_json`` against the component's result schema."""
        output = component("hpo.propose")["result"]
        proposals = [
            propose({**REQUEST, "trial": 1}),  # the default trial
            propose(REQUEST),  # random
            propose({**REQUEST, "method": "grid"}),  # grid
        ]
        for proposal in proposals:
            check_json(proposal, output, "component result")

    def test_a_failed_trials_null_history_still_proposes(self):
        """A history entry's ``null`` is a value the trial did not produce (its proposal failed,
        its evaluation never ran): the request passes the component's request check and the
        proposer still answers a valid proposal."""
        request = {
            **REQUEST,
            "history": [
                {"hyperparameters": None, "evaluation": None},
                {"hyperparameters": {"lr": 0.01}, "evaluation": None},
            ],
        }
        input_schema, output_schema = (component("hpo.propose")[key] for key in ("request", "result"))
        check_json(request, input_schema, "component request")
        proposal = propose(request)
        check_json(proposal, output_schema, "component result")
        self.assertEqual(proposal["trial"], request["trial"])

    def test_random_proposals_are_deterministic_and_seed_sensitive(self):
        one = propose(REQUEST)
        again = propose({**REQUEST})
        self.assertEqual(one, again)
        self.assertNotEqual(one["hyperparameters"], propose({**REQUEST, "seed": 1})["hyperparameters"])
        values = one["hyperparameters"]
        check_values(SPACE, values)
        self.assertIsInstance(values["epochs"], int)
        self.assertIn(values["opt"], ("a", "b"))
        self.assertGreaterEqual(values["lr"], 1e-6)

    def test_repeated_history_is_not_proposed_again(self):
        repeated = propose(REQUEST)["hyperparameters"]
        request = {**REQUEST, "history": [{"hyperparameters": repeated, "evaluation": None}]}
        second = propose(request)
        self.assertNotEqual(second["hyperparameters"], repeated)
        self.assertGreaterEqual(second["attempts"], 2)

    def test_exhausted_attempts_fail_the_trial(self):
        repeated = propose(REQUEST)["hyperparameters"]
        request = {
            **REQUEST,
            "sample_attempts": 1,
            "history": [{"hyperparameters": repeated, "evaluation": None}],
        }
        with self.assertRaisesRegex(ValueError, "attempts"):
            propose(request)

    def test_a_broken_base_config_fails_with_the_validators_message(self):
        """``base_config`` is validated once before sampling: a broken base fails on the first
        attempt with the validator's message, not after ``sample_attempts`` silent retries."""
        request = {
            **REQUEST,
            "model": "hpo-fixture",
            "space": {
                "params": {
                    "train.learning_rate": {
                        "low": 1e-5,
                        "high": 1e-2,
                        "scale": "log",
                        "type": "number",
                    },
                }
            },
            "base_config": {"train": {"epochs": 0}},
            "sample_attempts": 5,
        }
        with self.assertRaises(ValidationError) as ctx:
            propose(with_configuration(request))
        error = ctx.exception
        self.assertEqual(error.code, "schema_violation")
        self.assertIn("epochs", error.detail["path"])
        self.assertNotIn("No valid proposal", str(error))

    def test_the_final_error_is_raised_from_the_last_validation_error(self):
        """Attempts that all fail validation raise the summary ``from`` the last validator
        error, its message appended — the cause is not swallowed."""
        request = {
            **REQUEST,
            "model": "hpo-fixture",
            "space": {
                "params": {"train.nope": {"low": 0.0, "high": 1.0, "type": "number"}}
            },
            "sample_attempts": 3,
        }
        with self.assertRaises(ValueError) as ctx:
            propose(with_configuration(request))
        error = ctx.exception
        self.assertIn("No valid proposal for trial 2 in 3 attempts", str(error))
        self.assertIsNotNone(error.__cause__)
        self.assertIn(str(error.__cause__), str(error))

    def test_grid_enumerates_the_product_in_sorted_path_order(self):
        request = {**REQUEST, "method": "grid"}
        self.assertEqual(grid_size(SPACE, 3), 2 * 5 * 3)
        first = propose({**request, "trial": 2})
        self.assertEqual(
            first["hyperparameters"],
            grid_at(SPACE, 3, 0),
        )
        with self.assertRaises(ValueError):
            propose({**request, "trial": grid_size(SPACE, 3) + 2})

    def test_grid_at_returns_the_enumerated_points(self):
        """Mixed radix returns the cartesian product's points in sorted path order, the last
        path varying fastest — the same points the enumeration produced for every index."""
        space = {
            "params": {
                "x": {"choices": ["p", "q"], "type": "string"},
                "y": {"low": 0, "high": 4, "step": 2, "type": "integer"},
                "z": {"low": 1.0, "high": 2.0, "type": "number"},
            }
        }
        paths = ("x", "y", "z")
        expected = [
            dict(zip(paths, point))
            for point in product(("p", "q"), (0, 2, 4), (1.0, 2.0))
        ]
        self.assertEqual(len(expected), grid_size(space, 2))
        for index, point in enumerate(expected):
            self.assertEqual(grid_at(space, 2, index), point)

    def test_draws_take_indices_on_the_value_ladder(self):
        """Step and integer params draw a ladder index: every value is on the ladder and each is
        equally likely — no off-ladder clamp, no half-probability end values."""
        space = {"params": {
            "rungs": {"low": 0, "high": 14.4, "step": 4, "type": "number"},   # ladder 0, 4, 8, 12; 14.4 is off it
            "count": {"low": 1, "high": 3, "type": "integer"},
        }}
        draws = [draw(space, 7, trial, attempt) for trial in range(25) for attempt in range(40)]
        rungs = [values["rungs"] for values in draws]
        counts = [values["count"] for values in draws]
        self.assertEqual(set(rungs), {0.0, 4.0, 8.0, 12.0})
        self.assertEqual(set(counts), {1, 2, 3})
        for values, low, high in ((rungs, 0.17, 0.34), (counts, 0.28, 0.40)):
            shares = [values.count(value) / len(values) for value in set(values)]
            self.assertTrue(all(low <= share <= high for share in shares), shares)

    def test_an_invalid_proposal_is_rejected(self):
        request = {
            **REQUEST,
            "space": {
                "params": {
                    "x": {"low": -2.0, "high": -1.0, "type": "number"}  # int would fail: not
                }
            },
            "sample_attempts": 3,
        }
        values = draw(request["space"], 0, 2, 1)
        self.assertIn("x", values)

    def test_a_declared_models_values_validate_as_a_trial_config(self):
        """``hpo-fixture`` is a declared model: its proposals are checked as a full trial config
        (its configuration's defaults, tunable fields and schema), not only against the space's
        types."""
        request = {
            **REQUEST,
            "model": "hpo-fixture",
            "space": {
                "params": {
                    "train.optimizer": {"choices": ["adamw", "sgd"], "type": "string"},
                }
            },
        }
        proposal = propose(with_configuration(request))
        self.assertEqual(proposal["hyperparameters"].keys(), {"train.optimizer"})
        self.assertIn(proposal["hyperparameters"]["train.optimizer"], ("adamw", "sgd"))


if __name__ == "__main__":
    unittest.main()
