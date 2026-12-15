# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Operator declarations of the glyph-grid scenario.

Everything here is what an operator would truthfully state about the task. It
says nothing about where an improvement might come from; what is known about
this scenario beyond these declarations is documented only in
``tools/make_data.py``, which no research role is shown.
"""

NAME = "glyph_grid"
PROBLEM_ID = "glyph-grid-classification-v1"
MODEL_IDENTITY = "two-layer-classifier"
MODEL_FINGERPRINT = "two-layer-classifier-v1"
TRAINER_IDENTITY = "numpy-minibatch-gradient"
MODALITIES = ("image-classification",)
DATASET_IDENTITY = "glyph-8x8-ten-class-v1"

TASK_DESCRIPTION = (
    "Train a ten-class classifier of 8 by 8 scans of handwritten glyphs and compare measured "
    "accuracy with the measured baseline using fixed split contracts. The deployed classifier "
    "receives only the 64 intensities of one scan and keeps the declared shape of the model "
    "(64 inputs, 64 hidden units, 10 classes): one forward pass of that model per scan."
)
LABEL_CONTRACT = "One class label (0 to 9) per scan; only the train split updates weights."
EVALUATOR_IDENTITY = "ten-class-accuracy-v1"
EVALUATOR_SEMANTICS = "Class of the largest learned checkpoint logit; never fit during evaluation."
COMPARISON_PROTOCOL = (
    "Identical immutable evaluator, splits, full 30-epoch horizon and matched confirmation seeds."
)

PRIMARY_METRIC = "accuracy"
METRICS = {
    "accuracy": "Fraction of actual checkpoint predictions equal to the class labels.",
    "balanced_accuracy": "Mean of per-class recall.",
}
MINIMUM_IMPROVEMENT = 0.01
MAX_EPOCHS = 30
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
    "cpu_hours": 20 / 3600,
    "wall_time_seconds": 20,
    "peak_cpu_memory_bytes": 200 * 1024 * 1024,
    "accelerator_count": 0,
    "cpu_count": 1,
}

OPERATOR_DOCUMENTS = {
    "data-card": {
        "title": "Data card",
        "relevance": "Describes every column of the data files and how many records each split holds.",
        "text": (
            "Each record has 65 comma-separated columns: 64 intensities (integers 0 to 16) of an "
            "8 by 8 scan of one handwritten glyph, row by row from the top left, and then the "
            "label (0 to 9). The training file holds 400 records, and so do the exploration and "
            "the confirmation file. The trainer scales the intensities to the range 0 to 1; the "
            "evaluator reports accuracy overall and per class."
        ),
        "structured": {
            "columns": ["p00 ... p63 (intensities 0 to 16, row by row)", "label"],
            "training_records": 400,
            "exploration_records": 400,
            "confirmation_records": 400,
        },
    },
}

CPU_HOUR_BUDGET = 6.0
MAX_JOBS = 900
COMMAND_TIMEOUT_SECONDS = 90
LOOP = {
    "max_generations": 2,
    "proposals_per_generation": 6,
    "micro_hpo_trials": 6,
    # Historic field name; the controller normalizes it to CPU-hours here.
    "micro_hpo_gpu_hours_per_recipe": 0.1,
    "full_hpo_trials": 3,
    "full_hpo_seed_from_screening": True,
    "max_portfolio_size": 2,
    "max_compositions": 1,
    "plateau_generations": 3,
    "inner_optimizer": "bayesian",
    "verify_baseline": True,
    "confirmation_enabled": True,
    "final_evaluation_enabled": False,
    "deterministic_seed": 20261210,
}


def focused_test_command(python):
    """Fixed operator source check run by the feasibility gate; never model-authored."""
    return (
        python, "-c",
        "import model, objective; np = model.np; "
        "weights = model.arrays({name: np.zeros(shape).tolist() for name, shape in model.shapes().items()}); "
        "logits = model.forward(weights, np.zeros((2, model.INPUTS)))[0]; "
        "assert logits.shape == (2, model.CLASSES); "
        "loss, derivative = objective.loss_and_gradient(logits, np.array([0, 1])); "
        "assert loss > 0 and derivative.shape == logits.shape",
    )
