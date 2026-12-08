# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bayesian AutoML algorithm modules"""
import numpy as np
import math
import logging
from tao_automl._shared.bayesian import make_gp, negative_expected_improvement, optimize_acquisition
import itertools
import json

from tao_automl.brain import network_utils
from tao_automl.utils.math_utils import (
    JobStates, get_valid_range, clamp_value,
    get_valid_options, get_option_weights, fix_input_dimension
)
from tao_automl.brain.base import AutoMLAlgorithmBase, is_nan_value
from tao_automl.brain.initial_point import (
    copy_initial_point, initial_design_point, validate_restored_initial_point,
)
from tao_automl.utils.spec_utils import get_flatten_specs

logger = logging.getLogger(__name__)


def _get_total_epochs_from_specs(specs):
    """Extract total epochs from spec dict"""
    max_epoch = 100.0
    for key1 in specs:
        if key1 in ("training_config", "train_config", "train"):
            for key2 in specs[key1]:
                if key2 in ("num_epochs", "epochs", "n_epochs", "max_iters", "epoch"):
                    max_epoch = int(specs[key1][key2])
                elif key2 == "train_config":
                    for key3 in specs[key1][key2]:
                        if key3 == "runner":
                            for key4 in specs[key1][key2][key3]:
                                if key4 == "max_epochs":
                                    max_epoch = int(specs[key1][key2][key3][key4])
        elif key1 == "num_epochs":
            max_epoch = int(specs[key1])
    return max_epoch


class Bayesian(AutoMLAlgorithmBase):
    """Bayesian AutoML algorithm class"""

    def __init__(self, context, state_store, network, parameters, metric="",
                 llm_params=None, enable_llm_range_narrowing=False,
                 llm_analysis_interval=5, initial_recommendation=None):
        """Initialize the Bayesian algorithm class

        Args:
            context: AutoMLContext instance
            state_store: StateStore instance
            network: model we are running AutoML on
            parameters: automl sweepable parameters
        """
        super().__init__(context, state_store, network, parameters)
        self.initial_recommendation = copy_initial_point(initial_recommendation)
        self.gp = make_gp(len(self.parameters))
        # The following 2 need to be stored
        self.Xs = []
        self.ys = []
        self.init_llm_range_narrowing(
            llm_params=llm_params, enabled=enable_llm_range_narrowing,
            analysis_interval=llm_analysis_interval)
        # Direction handling: EI acquisition below is maximize-form. Fit the GP
        # on _y_sign * y so maximize == requested direction ('loss' => minimize).
        self.metric = metric or ""
        self._y_sign = -1.0 if "loss" in self.metric.lower() else 1.0
        logger.info("Bayesian direction: %s (metric=%r, y_sign=%+d)",
                    "minimize" if self._y_sign < 0 else "maximize",
                    self.metric, int(self._y_sign))

        self.xi = 0.01
        self.num_restarts = 5

        self.num_epochs_per_experiment = _get_total_epochs_from_specs(self.default_train_spec)

    def generate_automl_param_rec_value(self, parameter_config, suggestion):
        """Convert 0 to 1 GP prediction into a possible value"""
        parameter_name = parameter_config.get("parameter")
        # Apply custom overrides if provided
        if self.custom_ranges and parameter_name in self.custom_ranges:
            for override_key, override_value in self.custom_ranges[parameter_name].items():
                if override_value is not None:
                    parameter_config[override_key] = override_value

        data_type = parameter_config.get("value_type")
        default_value = parameter_config.get("default_value", None)
        math_cond = parameter_config.get("math_cond", None)
        parent_param = parameter_config.get("parent_param", None)

        if data_type == "float":
            v_min = parameter_config.get("valid_min", "")
            v_max = parameter_config.get("valid_max", "")

            # If no valid range, generate values around default using suggestion
            if v_min == "" or v_max == "":
                if default_value is not None and default_value != "":
                    default_val = float(default_value)
                    # Use suggestion to vary around default
                    if default_val > 0:
                        v_min = default_val / 10.0
                        v_max = default_val * 10.0
                    elif default_val < 0:
                        v_min = default_val * 10.0
                        v_max = default_val / 10.0
                    else:  # default is 0
                        v_min = -1.0
                        v_max = 1.0
                    # Use suggestion to pick value in range
                    quantized = suggestion * (v_max - v_min) + v_min
                    logger.info(
                        f"Generated float for {parameter_name} (no range): "
                        f"{quantized} from suggestion {suggestion}"
                    )
                    return quantized
                # No default, use suggestion in [0, 1]
                return float(suggestion)

            # Check for NaN ranges (skip if v_min/v_max are lists - handled by network-specific logic)
            if is_nan_value(v_min) or is_nan_value(v_max):
                # NaN ranges, use default-based range
                if default_value is not None:
                    default_val = float(default_value)
                    if default_val > 0:
                        v_min = default_val / 10.0
                        v_max = default_val * 10.0
                    else:
                        v_min = 0.0
                        v_max = 1.0
                    quantized = suggestion * (v_max - v_min) + v_min
                    return quantized
                return float(suggestion)

            # Handle list-based ranges (e.g., per-model-part learning rates)
            # Generate a base value and let network-specific handler convert to list
            if isinstance(v_min, list) or isinstance(v_max, list):
                # Use first element of list for base range, or default if available
                if isinstance(v_min, list) and isinstance(v_max, list):
                    base_min = float(v_min[0]) if v_min else 0.0
                    base_max = float(v_max[0]) if v_max else 1.0
                elif isinstance(v_min, list):
                    base_min = float(v_min[0]) if v_min else 0.0
                    base_max = float(v_max) if v_max not in (None, '', "") else base_min * 10
                else:
                    base_min = float(v_min) if v_min not in (None, '', "") else 0.0
                    base_max = float(v_max[0]) if v_max else 1.0

                # Generate base value using log-uniform sampling (better for LR)
                if base_min > 0 and base_max > 0:
                    log_min = np.log10(base_min)
                    log_max = np.log10(base_max)
                    base_value = float(10 ** (suggestion * (log_max - log_min) + log_min))
                else:
                    base_value = float(suggestion * (base_max - base_min) + base_min)

                # Check for disable_list option - if True, skip network-specific logic
                # and return pure float value for Bayesian optimization
                disable_list = parameter_config.get("disable_list", False)
                if disable_list:
                    logger.info(
                        f"disable_list=True for {parameter_name}: "
                        f"returning pure float {base_value} (skipping network-specific logic)"
                    )
                    return base_value

                # Let network-specific handler convert to list format
                return network_utils.apply_network_specific_param_logic(
                    network=self.network,
                    data_type=data_type,
                    parameter_name=parameter_name,
                    value=base_value,
                    v_max=v_max,
                    default_train_spec=self.default_train_spec,
                    parent_params=self.parent_params
                )

            v_min, v_max = get_valid_range(parameter_config, self.parent_params, self.custom_ranges)

            # Check for disable_list option early - log the parameter config for debugging
            disable_list = parameter_config.get("disable_list", False)
            logger.debug(
                f"[BAYESIAN] Parameter {parameter_name}: v_min={v_min}, v_max={v_max}, "
                f"disable_list={disable_list}, parameter_config keys={list(parameter_config.keys())}"
            )

            # Apply math condition if specified
            # Skip relational constraints (like "> depends_on") as they're handled in base class
            if math_cond and type(math_cond) is str and "depends_on" not in math_cond:
                parts = math_cond.split(" ")
                if len(parts) >= 2:
                    operator = parts[0]
                    factor = int(float(parts[1]))
                    if operator == "^":
                        # Use helper function for power constraints with equal priority
                        normalized = suggestion * (v_max - v_min) + v_min
                        fallback = clamp_value(normalized, v_min, v_max)
                        quantized = float(self._apply_power_constraint_with_equal_priority(
                            v_min, v_max, factor, fallback))
                    else:
                        # Regular sampling for non-power constraints
                        normalized = suggestion * (v_max - v_min) + v_min
                        quantized = clamp_value(normalized, v_min, v_max)
                else:
                    # Invalid math condition format, fall back to regular sampling
                    normalized = suggestion * (v_max - v_min) + v_min
                    quantized = clamp_value(normalized, v_min, v_max)
            else:
                # No math condition, regular sampling
                normalized = suggestion * (v_max - v_min) + v_min
                quantized = clamp_value(normalized, v_min, v_max)

            if not (type(parent_param) is float and math.isnan(parent_param)):
                if (isinstance(parent_param, str) and parent_param != "nan" and parent_param == "TRUE") or (
                    isinstance(parent_param, bool) and parent_param
                ):
                    self.parent_params[parameter_name] = quantized

            # Check for disable_list option - if True, skip network-specific logic
            # and return pure float value (works for both scalar and list ranges)
            if disable_list:
                logger.info(
                    f"disable_list=True for {parameter_name}: "
                    f"returning pure float {quantized} (skipping network-specific logic)"
                )
                return quantized

            # Apply network-specific parameter logic
            return network_utils.apply_network_specific_param_logic(
                network=self.network,
                data_type=data_type,
                parameter_name=parameter_name,
                value=quantized,
                v_max=v_max,
                default_train_spec=self.default_train_spec,
                parent_params=self.parent_params
            )

        if data_type in ("int", "integer"):
            v_min = parameter_config.get("valid_min", "")
            v_max = parameter_config.get("valid_max", "")

            # If no valid range, generate values around default using suggestion
            if v_min == "" or v_max == "":
                if default_value is not None and default_value != "":
                    default_val = int(default_value)
                    # Use suggestion to vary around default
                    if default_val > 0:
                        v_min = max(1, default_val // 2)
                        v_max = default_val * 2
                    else:
                        v_min = 1
                        v_max = 100
                    # Use suggestion to pick value in range
                    continuous_value = suggestion * (v_max - v_min) + v_min
                    quantized_int = int(round(continuous_value))
                    logger.info(
                        f"Generated int for {parameter_name} (no range): "
                        f"{quantized_int} from suggestion {suggestion}"
                    )
                    return quantized_int
                # No default, use suggestion in [1, 100]
                return int(round(suggestion * 99 + 1))

            if is_nan_value(v_min) or is_nan_value(v_max):
                # NaN ranges, use default-based range
                if default_value is not None:
                    default_val = int(default_value)
                    v_min = max(1, default_val // 2)
                    v_max = default_val * 2
                    continuous_value = suggestion * (v_max - v_min) + v_min
                    return int(round(continuous_value))
                return int(round(suggestion * 99 + 1))

            v_min, v_max = get_valid_range(parameter_config, self.parent_params, self.custom_ranges)

            # Map GP suggestion to discrete integer
            continuous_value = suggestion * (v_max - v_min) + v_min
            quantized_int = int(round(continuous_value))

            # Apply math condition if specified
            # Skip relational constraints (like "> depends_on") as they're handled later
            if math_cond and type(math_cond) is str and "depends_on" not in math_cond:
                parts = math_cond.split(" ")
                if len(parts) >= 2:
                    operator = parts[0]
                    factor = int(float(parts[1]))
                    if operator == "^":
                        quantized_int = int(self._apply_power_constraint_with_equal_priority(
                            v_min, v_max, factor, quantized_int))
                    elif operator == "/":
                        quantized_int = fix_input_dimension(quantized_int, factor)

            if not (type(parent_param) is float and math.isnan(parent_param)):
                if ((type(parent_param) is str and parent_param != "nan" and parent_param == "TRUE") or
                        (type(parent_param) is bool and parent_param)):
                    self.parent_params[parameter_name] = quantized_int

            return network_utils.apply_network_specific_param_logic(
                network=self.network,
                data_type=data_type,
                parameter_name=parameter_name,
                value=quantized_int,
                default_train_spec=self.default_train_spec,
                parent_params=self.parent_params
            )

        if data_type in ("categorical", "ordered"):
            valid_options = get_valid_options(parameter_config, self.custom_ranges)
            if not valid_options or valid_options == "":
                return default_value

            # Map GP suggestion to discrete index
            idx = int(suggestion * len(valid_options))
            idx = min(idx, len(valid_options) - 1)

            # Handle weighted options
            weights = get_option_weights(parameter_config, self.custom_ranges)
            if weights and len(weights) == len(valid_options):
                sorted_pairs = sorted(zip(valid_options, weights), key=lambda x: x[1], reverse=True)
                cumulative = 0
                total_weight = sum(weights)
                for option, weight in sorted_pairs:
                    cumulative += weight / total_weight
                    if suggestion <= cumulative:
                        return option
                return sorted_pairs[0][0]

            return valid_options[idx]

        if data_type == "ordered_int":
            valid_options = get_valid_options(parameter_config, self.custom_ranges)
            if not valid_options or valid_options == "":
                return int(default_value) if default_value else 0

            idx = int(suggestion * len(valid_options))
            idx = min(idx, len(valid_options) - 1)

            weights = get_option_weights(parameter_config, self.custom_ranges)
            if weights and len(weights) == len(valid_options):
                sorted_pairs = sorted(zip(valid_options, weights), key=lambda x: x[1], reverse=True)
                cumulative = 0
                total_weight = sum(weights)
                for option, weight in sorted_pairs:
                    cumulative += weight / total_weight
                    if suggestion <= cumulative:
                        return int(option)
                return int(sorted_pairs[0][0])

            return int(valid_options[idx])

        return super().generate_automl_param_rec_value(parameter_config)

    def save_state(self):
        """Save the Bayesian algorithm related variables to brain metadata"""
        state_dict = {}
        if self.initial_recommendation is not None:
            state_dict["initial_recommendation"] = self.initial_recommendation
        state_dict["Xs"] = np.array(self.Xs).tolist()  # List of np arrays
        state_dict["ys"] = np.array(self.ys).tolist()  # List

        self.state_store.save_brain_info(self.context.id, state_dict)

    @staticmethod
    def load_state(context, state_store, network, parameters, metric="",
                   llm_params=None, enable_llm_range_narrowing=False,
                   llm_analysis_interval=5, initial_recommendation=None):
        """Load the Bayesian algorithm related variables to brain metadata"""
        json_loaded = state_store.get_brain_info(context.id)
        if json_loaded:
            validate_restored_initial_point(
                json_loaded.get("initial_recommendation"), initial_recommendation,
            )
        _narrow_kwargs = {
            "initial_recommendation": initial_recommendation,
            "llm_params": llm_params,
            "enable_llm_range_narrowing": enable_llm_range_narrowing,
            "llm_analysis_interval": llm_analysis_interval,
        }
        if not json_loaded:
            return Bayesian(context, state_store, network, parameters, metric=metric,
                            **_narrow_kwargs)

        Xs = []
        for x in json_loaded["Xs"]:
            Xs.append(np.array(x))
        ys = json_loaded["ys"]
        bayesian = Bayesian(context, state_store, network, parameters, metric=metric,
                            **_narrow_kwargs)
        # Load state (Remember everything)
        bayesian.Xs = Xs
        bayesian.ys = ys

        len_y = len(ys)
        if Xs and ys:
            Xs_npy = np.array(Xs[:len_y])
            ys_npy = np.array(ys)

            # Validate data before fitting - check for inf/nan values
            if np.any(np.isinf(ys_npy)) or np.any(np.isnan(ys_npy)):
                logger.warning(
                    "Detected inf/nan values in loaded training data. "
                    "Replacing inf with large finite values and nan with 0."
                )
                ys_npy = np.nan_to_num(ys_npy, nan=0.0, posinf=1e7, neginf=-1e7)
                # Update the loaded ys with cleaned values
                bayesian.ys = ys_npy.tolist()

            bayesian.gp.fit(Xs_npy, bayesian._y_sign * ys_npy)

        return bayesian

    def generate_recommendations(self, history):
        """Generates parameter values and appends to recommendations"""
        get_flatten_specs(self.default_train_spec, self.default_train_spec_flattened)
        if history == []:
            initial = initial_design_point(self, self.initial_recommendation)
            if initial is not None:
                self.Xs.append(np.asarray(initial, dtype=float))
                return [dict(self.initial_recommendation)]
            # default recommendation => random points
            # TODO: In production, this must be default values for a baseline
            suggestions = np.random.rand(len(self.parameters))
            self.Xs.append(suggestions)
            recommendations = []
            for param_dict, suggestion in zip(self.parameters, suggestions):
                recommendation_value = self.generate_automl_param_rec_value(param_dict, suggestion)
                logger.info(f"Recommendation param: {param_dict['parameter']} value: {recommendation_value}")
                recommendations.append(recommendation_value)
            return [dict(zip([param["parameter"] for param in self.parameters], recommendations))]
        # This function will be called every 5 seconds or so.
        # If no change in history, dont give a recommendation
        # ie - wait for previous recommendation to finish
        if history[-1].status not in [JobStates.success, JobStates.failure]:
            return []

        if history[-1].status == JobStates.failure:
            # A failed trial carries no trustworthy metric — its 0.0 result is
            # synthesized by the runner, not measured. Feeding it to the GP
            # teaches the search that this design point is bad when the job may
            # have died for reasons unrelated to the hyperparameters (image
            # pull, PTM staging, node failure). Drop the pending design point
            # and propose the next one from the uncontaminated observations.
            if len(self.Xs) > len(self.ys):
                self.Xs.pop()
            if not self.ys:
                suggestions = np.random.rand(len(self.parameters))
            else:
                suggestions = self.optimize_ei()
            self.Xs.append(suggestions)
        else:
            # Update the GP based on results
            self.ys.append(history[-1].result)
            # LLM-guided range narrowing: renormalize stored design points
            # into the narrowed coordinate system BEFORE the refit so the GP
            # keeps every observation at its true real-world location.
            direction = "minimize" if "loss" in self.metric.lower() else "maximize"
            narrowed = self.propose_llm_range_narrowing(history, direction)
            if narrowed:
                self.renormalize_design_points(self.Xs, narrowed)
                self.apply_llm_range_narrowing(narrowed)
            self.update_gp()

            # Generate one recommendation
            # Generate "suggestions" which are in [0.0, 1.0] by optimizing EI
            suggestions = self.optimize_ei()  # length = len(self.parameters), np.array type
            self.Xs.append(suggestions)
        # Convert the suggestions to recommendations based on parameter type
        # Assume one:one mapping between self.parameters and suggestions
        recommendations = []
        assert len(self.parameters) == len(suggestions), (
            f"Number of parameters ({len(self.parameters)}) does not match "
            f"number of suggestions ({len(suggestions)})"
        )
        for param_dict, suggestion in zip(self.parameters, suggestions):
            recommendation_value = self.generate_automl_param_rec_value(param_dict, suggestion)
            logger.info(f"Recommendation param: {param_dict['parameter']} value: {recommendation_value}")
            recommendations.append(recommendation_value)

        proposal = dict(zip([param["parameter"] for param in self.parameters], recommendations))
        replacement = self.unseen_finite_configuration(history, proposal)
        if replacement is not None:
            proposal, coordinates = replacement
            # The observation must be fitted at the configuration actually run,
            # not at the continuous EI point which decoded to a duplicate.
            self.Xs[-1] = np.asarray(coordinates, dtype=float)
            logger.info("Replaced duplicate categorical proposal with an unseen EI candidate")
        return [proposal]

    def unseen_finite_configuration(self, history, proposal, *, maximum_points=4096):
        """Prefer untried points when continuous EI quantizes to a seen category.

        This is the existing GP's acquisition function evaluated on a bounded
        finite domain, not a second search algorithm. Continuous/mixed domains,
        conditional parameters and exhausted domains retain their behavior.
        Repeated observations remain possible after initial finite coverage.
        The method is pure with respect to persisted state and random streams;
        callers must retain its returned coordinates alongside the proposal.
        """
        def identity(values):
            return json.dumps(values, sort_keys=True, separators=(",", ":"), allow_nan=False)

        names = [parameter["parameter"] for parameter in self.parameters]
        seen = {identity({name: item.specs[name] for name in names})
                for item in history if all(name in item.specs for name in names)}
        if identity(proposal) not in seen:
            return None
        domains = []
        count = 1
        for parameter in self.parameters:
            if parameter.get("value_type") not in {"categorical", "ordered", "ordered_int"}:
                return None
            if parameter.get("depends_on") or parameter.get("conditional"):
                return None
            choices = get_valid_options(parameter, self.custom_ranges)
            if not isinstance(choices, (list, tuple)) or not choices:
                return None
            count *= len(choices)
            if count > maximum_points:
                return None
            domains.append(choices)
        candidates = []
        for values in itertools.product(*domains):
            point = dict(zip(names, values))
            key = identity(point)
            if key in seen:
                continue
            try:
                coordinates = initial_design_point(self, point)
            except ValueError:
                # Zero-weight or non-round-tripping categories are not legal
                # alternatives in the current sampler domain.
                continue
            score = (float(self._expected_improvement(np.asarray(coordinates, dtype=float)))
                     if self.ys else 0.0)
            if math.isfinite(score):
                candidates.append((score, key, point, coordinates))
        if not candidates:
            return None
        _, _, point, coordinates = min(candidates, key=lambda candidate: candidate[:2])
        return point, coordinates

    def update_gp(self):
        """Update gaussian regressor parameters"""
        Xs_npy = np.array(self.Xs)
        ys_npy = np.array(self.ys)

        # Validate data before fitting - check for inf/nan values
        if np.any(np.isinf(ys_npy)) or np.any(np.isnan(ys_npy)):
            logger.warning(
                f"Detected inf/nan values in training data. "
                f"ys_npy: {ys_npy}. "
                f"Replacing inf with large finite values and nan with 0."
            )
            # Replace inf with large finite value (1e7) and nan with 0
            ys_npy = np.nan_to_num(ys_npy, nan=0.0, posinf=1e7, neginf=-1e7)
            logger.info(f"Cleaned ys_npy: {ys_npy}")

        if len(Xs_npy) > 0 and len(ys_npy) > 0:
            self.gp.fit(Xs_npy, self._y_sign * ys_npy)
        else:
            logger.warning("No valid training data available for Gaussian Process")

    def optimize_ei(self):
        """Optimize the shared numerical acquisition with TAO's parameter mapping."""
        return optimize_acquisition(
            self._expected_improvement, len(self.parameters), np.random.rand, self.num_restarts
        )

    """
    Used from:
    http://krasserm.github.io/2018/03/21/bayesian-optimization/
    """
    def _expected_improvement(self, X, xi=0.01):
        """Calculate the expected improvement at points X based on existing samples.

        Args:
            X: Points at which EI shall be calculated (m x d)
            xi: Exploitation-exploration trade-off parameter

        Returns:
            float: Expected improvements at points X
        """
        return negative_expected_improvement(self.gp, self.Xs, X, self.xi)
