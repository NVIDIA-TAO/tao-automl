# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real CPU training across an operator execution revision; no mocked metrics."""
import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

CORE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CORE / 'src'))
spec = importlib.util.spec_from_file_location('learned_demo', CORE / 'examples/learned_classification_discovery/demo.py')
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)

from tao_automl.discovery.compiler import RecipeCompiler
from tao_automl.discovery.execution_revision import ExecutionRevisionPolicy, ExecutionRevisionRoute, ExecutionRevisionRuntime
from tao_automl.discovery.gates import FeasibilityGateRunner
from tao_automl.discovery.hpo_bridge import CommandRecipeTrialEvaluator, CommandRecipePhaseEvaluator, RetryableTrialError
from tao_automl.discovery.schema import ConfigMutation, ConfigMutationKind, ExperimentPlan, canonical_hash, canonical_json


class PauseBeforeSecondFull(CommandRecipeTrialEvaluator):
    def evaluate_recommendation(self, bundle, config, context):
        if context.phase == 'full_hpo' and context.rec_id == 1:
            raise RetryableTrialError('intentional controller interruption before the second full-HPO fit')
        return super().evaluate_recommendation(bundle, config, context)


def main(output):
    output.mkdir(mode=0o700)
    workspace = output / 'campaign'
    controller, _ = demo.controller(workspace)
    runner = controller.trial_evaluator.command_runner
    controller.trial_evaluator = PauseBeforeSecondFull(controller.adapter, timeout_seconds=10, command_runner=runner)
    controller.phase_evaluator.command_runner = runner
    try:
        controller.execute()
    except RetryableTrialError:
        pass
    else:
        raise AssertionError('controller did not stop at the intended unfinished HPO boundary')
    # Normal controller accounting recovery, not deletion or mutation of trial state.
    controller._reconcile_orphaned_local_allocations(resume=True)
    controller.store.reconcile_expired_claims()
    promotion = controller.store.get_promotion_payload(controller.problem.problem_id, 'final-discovery-portfolio')
    original = [controller.store.get_recipe(controller.problem.problem_id, item['recipe_id']) for item in promotion['selected']]
    original.append(controller._baseline_bundle())
    journals = list(workspace.glob('automl-state/*/full_hpo/*/discovery_trial_journal.json'))
    prior = {str(path.relative_to(workspace)): json.loads(path.read_text()) for path in journals}
    assert any(len(record['trials']) == 1 and record['pending']['context']['rec_id'] == 1 for record in prior.values())
    base = json.loads(canonical_json(controller.adapter.resolve_base_config()))
    base['optimization']['batch_size'] = 16
    revised_problem = replace(controller.problem, base_configuration=base)
    compiler = RecipeCompiler(output / 'revised-recipes', controller.adapter, revised_problem)
    gates = FeasibilityGateRunner(revised_problem, controller.adapter, policy=controller.gate_runner.policy)
    routes, evaluators = [], {}
    for bundle in original:
        baseline = bundle.recipe_id == 'baseline'
        plan = (controller._baseline_plan() if baseline else ExperimentPlan.from_dict(
            json.loads((Path(bundle.isolated_source_path).parent / 'experiment_plan.json').read_text())))
        plan = replace(plan, plan_id=plan.plan_id + '-batch-revision')
        proposal = None if baseline else controller.store.get_recipe_proposal(controller.problem.problem_id, bundle.recipe_id)
        revised = compiler.compile(plan, proposal=proposal, _baseline_projection=baseline)
        allocation_id = 'revision-verification-' + revised.recipe_id
        # Gates are real processes under a fixed, conservatively charged envelope.
        controller.budget.propose(allocation_id, 'static_checks', {'cpu_hours': 60 / 3600}, job_count=3)
        controller.budget.reserve(allocation_id)
        controller._persist_budget()
        try:
            report = gates.run_execution_revision(plan, revised, original=bundle,
                configuration_mutations=(ConfigMutation(('optimization', 'batch_size'),
                    ConfigMutationKind.SET, 16, canonical_hash(8)),))
        finally:
            controller.budget.settle(allocation_id, {'cpu_hours': 60 / 3600},
                                     reason='conservative full verification reservation charged')
            controller._persist_budget()
        if not report.eligible:
            raise RuntimeError(canonical_json(report.to_dict()))
        verification = {'bundle_hash': revised.content_hash, 'adapter_fingerprint': controller.adapter.spec.canonical_fingerprint,
            'eligible': report.eligible, 'gate_results': report.to_dict(),
            'resource_receipts': {'allocation_id': allocation_id, 'report_hash': canonical_hash(report.to_dict())}}
        controller.store.put_artifact(controller.problem.problem_id, 'execution_revision_verification', revised.recipe_id, verification)
        routes.append(ExecutionRevisionRoute(bundle, revised,
            (ConfigMutation(('optimization', 'batch_size'), ConfigMutationKind.SET, 16, canonical_hash(8)),),
            controller.adapter.spec.canonical_fingerprint, canonical_hash(verification)))
        evaluators[bundle.recipe_id] = (
            CommandRecipeTrialEvaluator(controller.adapter, problem=controller.problem, timeout_seconds=10, command_runner=runner),
            CommandRecipePhaseEvaluator(controller.adapter, problem=controller.problem, timeout_seconds=10, command_runner=runner))
    runtime_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    policy = ExecutionRevisionPolicy(controller.problem.canonical_fingerprint,
        canonical_hash(controller._run_input_payload()), canonical_hash(controller.store.get_latest_budget_snapshot(controller.problem.problem_id)),
        runtime_hash, tuple(routes), 'Functional actual-training demonstration: batch eight to sixteen; prior trials remain historical.')
    runtime = ExecutionRevisionRuntime(policy, evaluators, runtime_fingerprint=runtime_hash)
    controller.execution_revision = runtime
    # Reuse the original runner/deadline, not the intentionally stopping evaluator.
    original_trial = CommandRecipeTrialEvaluator(controller.adapter, timeout_seconds=10, command_runner=runner)
    controller.trial_evaluator, controller.phase_evaluator = runtime.wrap(original_trial, controller.phase_evaluator)
    summary = controller.execute(resume=True)
    assert set(summary.full_hpo_recipe_ids) == set(promotion_item['recipe_id'] for promotion_item in promotion['selected']), 'revised full HPO did not complete'
    assert summary.confirmation_decisions, 'revised confirmation did not execute'
    after = {str(path.relative_to(workspace)): json.loads(path.read_text()) for path in journals}
    for key, before in prior.items():
        assert after[key]['trials'][:len(before['trials'])] == before['trials'], 'historical HPO row changed'
    for recipe_id in summary.full_hpo_recipe_ids:
        winner = controller.store.get_artifact(controller.problem.problem_id, 'full_hpo', recipe_id)['winner']
        chosen = next(trial for trial in winner['trials'] if trial['rec_id'] == winner['best_rec_id'])
        assert runtime.authenticate_trial(recipe_id, chosen)
        checkpoint = json.loads(Path(chosen['checkpoint_latest']).read_text())
        assert checkpoint['config']['optimization']['batch_size'] == 16
        assert chosen['configuration']['optimization']['batch_size'] == 8
    counts = {str(path): len(json.loads(path.read_text())['trials']) for path in journals}
    again = controller.execute(resume=True)
    assert summary == again
    assert counts == {str(path): len(json.loads(path.read_text())['trials']) for path in journals}
    result = {'status': 'passed', 'summary': summary.to_dict(), 'revision': runtime.revision,
        'real_training': True, 'historical_trials_preserved': True, 'logical_batch_size': 8,
        'effective_batch_size': 16, 'resume_idempotent': True, 'native_checkpoint_transition_test': False}
    (output / 'REPORT.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output.resolve())
