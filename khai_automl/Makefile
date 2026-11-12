# khai-automl: the HPO gear — gear rules for the host (the hpo workflow's trial proposer).
# tao-core is a sibling checkout until its commits are pushed and pinned: TAO_CORE names it
# (this folder sits one level below the repository root, so the default is ../../tao-khai); the
# khai/ folder is the `khai` project.
TAO_CORE ?= ../../tao-khai
KHAI = $(TAO_CORE)/khai
PY ?= python3.12

.PHONY: dev test lint wheels
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE is not a checkout of tao-khai (default ../../tao-khai)'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

test:
	.venv/bin/python -m pytest tests/gear tests/test_no_cross_gear_imports.py

lint:
	.venv/bin/lint-imports --config pyproject.toml

wheels:
	@mkdir -p dist
	uv build --wheel --out-dir dist .
	uv build --wheel --out-dir dist $(KHAI)
