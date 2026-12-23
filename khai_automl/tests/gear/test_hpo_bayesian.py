# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``bayesian`` trial proposer: a Gaussian process's expected improvement over the scored
trials — the random draw while the history cannot feed a model, a model-based proposal (with its
``acquisition``) once ``initial_trials`` observations exist, failed trials never observations and
discrete params always on their ladder.

The cases of tao-khai's ``test_cv_gear_hpo_bayesian.py``, on the pure function: a declared model's
request carries its configuration (``with_configuration``) where the host looked the model up, the
method names are the gear's own and the contracts are the ``hpo.propose`` schemas of
``components.yaml``."""

import math
import unittest

from fixture_model import with_configuration
from gear_files import component
from khai.core.cv.validation import check_json
from khai_automl.gear.decisions import methods
from khai_automl.gear.decisions.propose import propose
from khai_automl.gear.decisions.sampler import check_values

SPACE = {
    "params": {
        "lr": {"low": 1e-6, "high": 1e-3, "scale": "log", "type": "number"},
        "epochs": {"low": 1, "high": 5, "step": 1, "type": "integer"},
        "opt": {"choices": ["a", "b"], "type": "string"},
    }
}
BAYESIAN = {
    "objective": {"metric": "score", "direction": "maximize"},
    "bayesian": {"initial_trials": 2, "candidates": 128, "xi": 0.01},
}
REQUEST = {
    "schema_version": 1,
    "model": "unknown-model",
    "space": SPACE,
    "method": "bayesian",
    "seed": 0,
    "trial": 3,
    "trials": 6,
    "default_first": True,
    "base_config": {},
    "grid_points": 3,
    "sample_attempts": 20,
    "history": [],
    **BAYESIAN,
}


def scored(hyperparameters, score):
    """A finished trial's history record: its configuration and its metric."""
    return {
        "hyperparameters": hyperparameters,
        "evaluation": {"metrics": {"score": score}},
    }


def history_of(*configs_scores):
    """History records ``(hyperparameters, score)`` for the scored trials."""
    return [scored(values, score) for values, score in configs_scores]


class BayesianProposeTests(unittest.TestCase):
    def test_an_empty_history_proposes_what_random_proposes(self):
        """Below ``initial_trials`` the bayesian method is the random draw: same streams, same
        result — and no ``acquisition`` on a fallback proposal."""
        bayesian = propose(REQUEST)
        random_request = {**REQUEST, "method": methods.Method.RANDOM}
        random_request.pop("objective")
        random_request.pop("bayesian")
        self.assertEqual(bayesian, propose(random_request))
        self.assertNotIn("acquisition", bayesian)

    def test_a_scored_history_gives_a_deterministic_model_proposal(self):
        """With ``initial_trials`` scored trials the proposal is the best expected-improvement
        candidate: deterministic per ``(seed, trial)``, seed-sensitive, valid, and carrying its
        ``acquisition`` — the request and result pass their contract checks."""
        request = {
            **REQUEST,
            "history": history_of(
                ({"lr": 1e-4, "epochs": 2, "opt": "a"}, 0.5),
                ({"lr": 5e-4, "epochs": 4, "opt": "b"}, 0.7),
                ({"lr": 2e-4, "epochs": 3, "opt": "a"}, 0.6),
            ),
        }
        proposal = propose(request)
        self.assertEqual(proposal, propose({**request}))
        self.assertNotEqual(
            proposal["hyperparameters"],
            propose({**request, "seed": 1})["hyperparameters"],
        )
        check_values(SPACE, proposal["hyperparameters"])
        self.assertIsInstance(proposal["acquisition"], float)
        check_json(request, component("hpo.propose")["request"], "request")
        check_json(proposal, component("hpo.propose")["result"], "result")

    def test_bayesian_beats_random_on_a_synthetic_objective(self):
        """A peaked objective over ``x`` and ``lr``: over 15 sequential trials the bayesian
        method's best score beats random's on average and in at least 4 of 5 seeds."""
        space = {
            "params": {
                "x": {"low": 0.0, "high": 1.0, "type": "number"},
                "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
            }
        }

        def score(hyperparameters):
            x, lr = hyperparameters["x"], hyperparameters["lr"]
            return -(x - 0.7) ** 2 - ((math.log10(lr) + 3) / 2) ** 2

        def run(method, seed, trials=15):
            history, best = [], -math.inf
            for trial in range(1, trials + 1):
                request = {
                    "schema_version": 1,
                    "model": "unknown-model",
                    "space": space,
                    "method": method,
                    "seed": seed,
                    "trial": trial,
                    "trials": trials,
                    "default_first": False,
                    "base_config": {},
                    "grid_points": 3,
                    "sample_attempts": 20,
                    "history": history,
                }
                if method == methods.Method.BAYESIAN:
                    request.update(BAYESIAN)
                proposal = propose(request)
                value = score(proposal["hyperparameters"])
                best = max(best, value)
                history.append(scored(proposal["hyperparameters"], value))
            return best

        bayesian_best = [run(methods.Method.BAYESIAN, seed) for seed in range(5)]
        random_best = [run(methods.Method.RANDOM, seed) for seed in range(5)]
        self.assertGreater(
            sum(bayesian_best) / len(bayesian_best),
            sum(random_best) / len(random_best),
        )
        self.assertGreaterEqual(
            sum(b >= r for b, r in zip(bayesian_best, random_best)), 4
        )

    def test_a_minimized_metric_matches_negated_scores_maximized(self):
        """Direction is only a sign: a minimize history scored ``s`` proposes exactly what the
        same history scored ``-s`` with direction maximize proposes."""
        space = {"params": {"x": {"low": 0.0, "high": 1.0, "type": "number"}}}
        configs = [
            {"x": 0.2},
            {"x": 0.5},
            {"x": 0.8},
        ]
        scores = [0.3, 0.9, 0.1]

        def request(direction, values):
            return {
                **REQUEST,
                "space": space,
                "objective": {"metric": "score", "direction": direction},
                "history": history_of(*zip(configs, values)),
            }

        minimized = propose(request("minimize", scores))
        maximized = propose(request("maximize", [-s for s in scores]))
        self.assertEqual(minimized, maximized)
        self.assertIn("acquisition", minimized)

    def test_a_failed_trial_is_not_an_observation(self):
        """A record with ``evaluation: null`` changes nothing: the proposal equals the one over
        the scored history alone (its configuration is not the proposed one)."""
        scored_history = history_of(
            ({"lr": 1e-4, "epochs": 2, "opt": "a"}, 0.5),
            ({"lr": 5e-4, "epochs": 4, "opt": "b"}, 0.7),
            ({"lr": 2e-4, "epochs": 3, "opt": "a"}, 0.6),
        )
        proposal = propose({**REQUEST, "history": scored_history})
        # a failed trial whose configuration differs from the proposal
        failed = dict(proposal["hyperparameters"])
        failed["epochs"] = failed["epochs"] % 5 + 1
        with_failure = propose(
            {
                **REQUEST,
                "history": [
                    *scored_history,
                    {"hyperparameters": failed, "evaluation": None},
                ],
            }
        )
        self.assertEqual(with_failure, proposal)

    def test_a_discrete_space_is_proposed_out_and_then_fails(self):
        """On a 4-configuration space (a 2-choice string x an integer 1..2) three scored trials
        leave the fourth to propose; with all four tried no valid proposal remains."""
        space = {
            "params": {
                "s": {"choices": ["a", "b"], "type": "string"},
                "n": {"low": 1, "high": 2, "type": "integer"},
            }
        }
        configs = [
            {"s": "a", "n": 1},
            {"s": "a", "n": 2},
            {"s": "b", "n": 1},
            {"s": "b", "n": 2},
        ]
        request = {
            **REQUEST,
            "space": space,
            "bayesian": {"initial_trials": 1, "candidates": 64, "xi": 0.01},
        }
        proposal = propose(
            {**request, "history": history_of(*[(c, 0.5 * i) for i, c in enumerate(configs[:3])])}
        )
        remaining = [c for c in configs if c != proposal["hyperparameters"]]
        self.assertEqual(len(remaining), 3)
        tried = {tuple(sorted(c.items())) for c in configs[:3]}
        self.assertNotIn(tuple(sorted(proposal["hyperparameters"].items())), tried)
        self.assertIn("acquisition", proposal)
        with self.assertRaisesRegex(ValueError, "No valid proposal"):
            propose({**request, "history": history_of(*[(c, 0.5) for c in configs])})

    def test_discrete_params_stay_on_their_ladders(self):
        """Ten sequential bayesian trials over a step ladder, an integer range, string choices
        and a log range: every proposal passes ``check_values`` and the stepped value is on its
        ladder."""
        space = {
            "params": {
                "rungs": {"low": 0, "high": 14.4, "step": 4, "type": "number"},
                "count": {"low": 1, "high": 3, "type": "integer"},
                "opt": {"choices": ["a", "b", "c"], "type": "string"},
                "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
            }
        }
        history = []
        for trial in range(1, 11):
            proposal = propose(
                {
                    **REQUEST,
                    "space": space,
                    "trial": trial,
                    "trials": 10,
                    "default_first": False,
                    "history": history,
                }
            )
            values = proposal["hyperparameters"]
            check_values(space, values)
            self.assertIn(values["rungs"], (0, 4, 8, 12))
            self.assertIsInstance(values["count"], int)
            self.assertIn(values["opt"], ("a", "b", "c"))
            history.append(scored(values, float(trial)))

    def test_the_default_trial_is_an_observation(self):
        """With ``initial_trials`` 1 a history holding only the default trial's record (``{}``
        hyperparameters) feeds the model when the default config holds every space path — a
        model-based proposal; when it does not, the random draw."""
        space = {
            "params": {
                "x": {"low": 0.0, "high": 1.0, "type": "number"},
                "lr": {"low": 1e-5, "high": 1e-1, "scale": "log", "type": "number"},
            }
        }
        default_record = [{"hyperparameters": {}, "evaluation": {"metrics": {"score": 0.5}}}]
        request = {
            **REQUEST,
            "space": space,
            "base_config": {"x": 0.4, "lr": 1e-3},
            "bayesian": {"initial_trials": 1, "candidates": 128, "xi": 0.01},
            "history": default_record,
        }
        model_based = propose(request)
        self.assertIn("acquisition", model_based)
        # an empty base_config holds no path: no observation, the random draw
        fallback = propose({**request, "base_config": {}})
        self.assertNotIn("acquisition", fallback)
        # a declared model's defaults come from its configuration (nested dot paths)
        fixture_space = {
            "params": {
                "train.learning_rate": {
                    "low": 1e-5,
                    "high": 1e-2,
                    "scale": "log",
                    "type": "number",
                },
                "train.optimizer": {"choices": ["adamw", "sgd"], "type": "string"},
            }
        }
        declared = propose(
            with_configuration(
                {
                    **request,
                    "model": "hpo-fixture",
                    "space": fixture_space,
                    "base_config": {},
                }
            )
        )
        self.assertIn("acquisition", declared)
        check_values(fixture_space, declared["hyperparameters"])


if __name__ == "__main__":
    unittest.main()
