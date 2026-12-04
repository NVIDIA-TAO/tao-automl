# TAO Toolkit AutoML

TAO AutoML is the hyperparameter optimization backend for TAO Toolkit models. It
packages the search algorithms, controller, search spaces, experiment state and
runner as the `nvidia-tao-automl` Python package, and runs training jobs through
the TAO SDK (`nvidia-tao-sdk`).

The repository-neutral search controller lives in
[packages/automl-core](packages/automl-core/README.md) as `nvidia-automl-core`.
The KHAI HPO gear lives in [khai_automl](khai_automl/README.md).

## Quick Start

Set up the source checkout:

```sh
source scripts/envsetup.sh
```

Install the package and the AutoML core in the active Python environment:

```sh
bash scripts/install_dev.sh
```

Run the tests:

```sh
python -m pytest tests
```

Run the virtualenv smoke test against scikit-learn's Iris dataset:

```sh
cat examples/virtualenv_random_forest/README.md
```

Install only the platform handler you need, for example Lepton or Slurm:

```sh
pip install -e '.[lepton]'
pip install -e '.[slurm]'
```

## Documentation Map

| Start here | Use it for |
| :--- | :--- |
| [Build summary](docs/AutoML_Build_Summary.md) | What the package is, its wheels and how it depends on the TAO SDK. |
| [Interface definitions](docs/AutoML_Complete_Interface_Definitions.md) | Runner, controller and brain interfaces. |
| [End-to-end proof](docs/AutoML_E2E_Proof_Report.md) | An end-to-end run and its results. |
| [Virtualenv execution](docs/virtualenv-execution.md) | Running training actions directly in a virtual environment. |
| [Resume compatibility](docs/resume-compatibility.md) | Resuming interrupted searches. |
| [GEPA AutoPrompter](docs/GEPA_AutoPrompter.md) | Prompt optimization with GEPA. |
| [Multi-objective literature review](docs/Multi_Objective_AutoML_Literature_Review.md) | Background on multi-objective AutoML. |
| [AutoML core](packages/automl-core/README.md) | The repository-neutral controller and its `automl` CLI. |
| [KHAI HPO gear](khai_automl/README.md) | The KHAI HPO gear skill and its make targets. |

## Source Map

| Path | Responsibility |
| :--- | :--- |
| `pyproject.toml` | Package metadata, platform extras and the shared core packaging. |
| `src/tao_automl/` | Search algorithms (`brain/`), controller, search spaces, state, schema and runner. |
| `packages/automl-core/` | The `nvidia-automl-core` package: repository-neutral controller, CLI and tests. |
| `khai_automl/` | The KHAI HPO gear skill and its build targets. |
| `scripts/` | Environment setup, development install and skill-based model validation. |
| `examples/` | Runnable examples, such as the virtualenv random forest smoke test. |
| `tests/` | Pytest coverage for the controller, brains, runner and settings. |
| `docs/` | Design notes, interfaces and results. |
| `tao-core/` | The `tao-core` submodule used by the KHAI HPO gear. |

## License

This project is licensed under the [Apache-2.0](LICENSE) License.
