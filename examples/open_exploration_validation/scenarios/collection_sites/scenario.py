# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator declarations of the collection-sites scenario.

Everything here is what an operator would truthfully state about the task. It
says nothing about where an improvement might come from; the hidden property
of this scenario is documented only in ``tools/make_data.py``, which no
research role is shown.
"""

NAME = "collection_sites"
PROBLEM_ID = "collection-sites-classification-v1"
MODEL_IDENTITY = "learned-logistic"
MODEL_FINGERPRINT = "learned-logistic-v1"
TRAINER_IDENTITY = "stdlib-minibatch-gradient"
MODALITIES = ("tabular-classification",)
DATASET_IDENTITY = "two-measurement-binary-multisite-v1"

TASK_DESCRIPTION = (
    "Train a binary classifier on two sensor measurements and compare measured accuracy with "
    "the measured baseline using fixed split contracts. The deployed classifier receives only "
    "the two measurements x1 and x2; the collection attributes of a record are not available "
    "to it and must not be model inputs."
)
LABEL_CONTRACT = (
    "Binary labels assigned at collection time; only the train split updates weights. Every "
    "record also carries three collection attributes (site, annotator, session) described in "
    "the data card."
)
EVALUATOR_IDENTITY = "binary-accuracy-v1"
EVALUATOR_SEMANTICS = "Fixed threshold on learned checkpoint logits; never fit during evaluation."
COMPARISON_PROTOCOL = (
    "Identical immutable evaluator, splits, full 12-epoch horizon and matched confirmation seeds."
)

PRIMARY_METRIC = "accuracy"
METRICS = {
    "accuracy": "Fraction of actual checkpoint predictions equal to binary labels.",
    "balanced_accuracy": "Mean of per-class recall.",
}
MINIMUM_IMPROVEMENT = 0.01
MAX_EPOCHS = 12
IMMUTABLE_CONFIG_FIELDS = ("model.kind", "data.final_test")

VISIBLE_SOURCE_FILES = ("training.py", "model.py", "objective.py", "evaluator.py", "cli.py")
# Configuration files shown to the research roles: evidence kind, and the
# top-level sections to show (None shows the whole file). Split locations are
# left out; the research roles never receive data paths.
VISIBLE_CONFIG_FILES = {
    "base_config.json": ("trainer_configuration", ("model", "optimization")),
    "public_hpo_schema.json": ("trainer_schema", None),
}
RELEVANT_SOURCE_FILES = {
    "model": ["model.py"],
    "loss": ["objective.py"],
    "optimizer": ["training.py"],
    "scheduler": ["training.py"],
    "checkpointing": ["training.py"],
    "data": ["training.py", "evaluator.py"],
    "evaluation": ["evaluator.py", "cli.py"],
}
CONFIG_FIELD_BINDINGS = [
    {
        "path_pattern": "optimization." + name,
        "changed_surfaces": [surface],
        "checkpoint_shape_effect": "preserves",
        "public_hpo_exposed": name == "learning_rate",
    }
    for name, surface in (
        ("learning_rate", "optimizer"),
        ("momentum", "optimizer"),
        ("batch_size", "optimizer"),
        ("epochs", "scheduler"),
    )
] + [
    {
        "path_pattern": "model.fingerprint",
        "changed_surfaces": ["model", "checkpointing"],
        "checkpoint_shape_effect": "unknown",
        "public_hpo_exposed": False,
    }
]
# A source-changing recipe may introduce its own scalar parameters under
# ``recipe.*`` when it edits training.py, the only file that receives the
# configuration, to consume them.
RECIPE_CONFIG_EXTENSION_POINTS = [
    {
        "namespace": "recipe",
        "consumer_files": ["training.py"],
        "changed_surfaces": ["optimizer", "scheduler", "checkpointing", "data"],
        "checkpoint_shape_effect": "preserves",
        "max_parameters": 8,
    },
]
DEFAULT_RESOURCE_PROFILE = {
    "cpu_hours": 10 / 3600,
    "wall_time_seconds": 10,
    "peak_cpu_memory_bytes": 128 * 1024 * 1024,
    "accelerator_count": 0,
    "cpu_count": 1,
}

OPERATOR_DOCUMENTS = {
    "data-card": {
        "title": "Data card",
        "relevance": "Describes every column of the data files and how many records each split holds.",
        "text": (
            "Each record has six comma-separated columns: x1 and x2 (two sensor measurements), "
            "label (0 or 1), site (0 to 3: the facility where the record was collected), "
            "annotator (0 to 2: the pool that assigned the label) and session (0 to 5: the "
            "collection session). The training file holds 600 records: 130 from site 0, 130 from "
            "site 1, 210 from site 2 and 130 from site 3. Every other data file holds 300 records, "
            "75 per site. The current trainer reads all six columns "
            "and uses x1, x2 and label; the evaluator additionally reports accuracy per site and "
            "per class."
        ),
        "structured": {
            "columns": ["x1", "x2", "label", "site", "annotator", "session"],
            "training_records_per_site": {"0": 130, "1": 130, "2": 210, "3": 130},
            "records_per_site_in_every_other_file": 75,
        },
    },
}

CPU_HOUR_BUDGET = 3.0
MAX_JOBS = 900
COMMAND_TIMEOUT_SECONDS = 30
LOOP = {
    "max_generations": 3,
    "proposals_per_generation": 6,
    "micro_hpo_trials": 6,
    # Historic field name; the controller normalizes it to CPU-hours here.
    "micro_hpo_gpu_hours_per_recipe": 0.05,
    "full_hpo_trials": 3,
    "full_hpo_seed_from_screening": True,
    "max_portfolio_size": 2,
    "max_compositions": 1,
    "plateau_generations": 3,
    "inner_optimizer": "bayesian",
    "verify_baseline": True,
    "confirmation_enabled": True,
    "final_evaluation_enabled": False,
    "deterministic_seed": 20261209,
}


def focused_test_command(python):
    """Fixed operator source check run by the feasibility gate; never model-authored."""
    return (
        python, "-c",
        "import model, objective; assert len(model.features((0.5, 0.5))) >= 2; "
        "loss, derivative = objective.loss_and_gradient(0.2, 1); assert loss > 0 and derivative < 0",
    )
