# khai-automl: the HPO gear's skill. The gear's rules (the hpo workflow's trial proposer) are khai's,
# khai.harness.cv.runner.gears.hpo_gear in tao-khai.
# tao-core is this repository's tao-core submodule (khai/tao-khai, pinned): TAO_CORE names it; its khai/
# folder is the `khai` project.
TAO_CORE ?= ../tao-core
KHAI = $(TAO_CORE)/khai
PY ?= python3.12

.PHONY: dev test wheels
dev:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python -e "$(KHAI)[op]" -e ".[dev]"

test:
	.venv/bin/python -m pytest tests/test_no_cross_gear_imports.py

wheels:
	@test -d $(KHAI) || { echo 'TAO_CORE has no khai/ folder (default ../tao-core): run git submodule update --init tao-core'; exit 1; }
	@mkdir -p dist
	uv build --wheel --out-dir dist .
	uv build --wheel --out-dir dist $(KHAI)
