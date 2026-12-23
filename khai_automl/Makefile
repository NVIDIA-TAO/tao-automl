# khai-automl: the HPO gear — its declarations and its rules (the hpo workflow's trial proposer and
# the propose_trial layout), run by decide Jobs in the hpo image.
# tao-core is this repository's pinned submodule: TAO_KHAI names
# the checkout; its khai/ folder is the `khai` project.
ifdef TAO_CORE
$(warning TAO_CORE is deprecated: use TAO_KHAI to name the tao-core checkout)
TAO_KHAI ?= $(TAO_CORE)
endif
TAO_KHAI ?= ../tao-core
KHAI = $(TAO_KHAI)/khai
# Where dev/dev-ops get `khai` from: the editable sibling when its project file is there, else
# the pinned git revision (KHAI_REF). KHAI_SPEC overrides both, e.g. a built wheel
# 'dist/khai-<version>-py3-none-any.whl[op]'; KHAI_INDEX_URL adds an --extra-index-url.
KHAI_REF ?= khai/refactor-v0.2
KHAI_SPEC ?= $(if $(wildcard $(KHAI)/pyproject.toml),-e $(KHAI)[op],khai[op]@git+https://github.com/NVIDIA-TAO/tao-core.git@$(KHAI_REF)\#subdirectory=khai)
KHAI_INDEX = $(if $(KHAI_INDEX_URL),--extra-index-url $(KHAI_INDEX_URL),)
PY ?= python3.12
VERSION_OF = sed -n 's/^version = "\(.*\)"/\1/p'
CONTRACT_OF = sed -n 's/^CONTRACT_VERSION = \([0-9][0-9]*\).*/\1/p'

.PHONY: dev test wheels image
dev:
	uv venv --python 3.12 .venv
	uv pip install --python .venv/bin/python $(KHAI_SPEC) $(KHAI_INDEX) -e ".[dev]"

test:
	.venv/bin/python -m pytest tests

wheels:
	@test -d $(KHAI) || { echo 'TAO_KHAI has no khai/ folder (default ../tao-core, the submodule): run git submodule update --init tao-core'; exit 1; }
	@mkdir -p dist
	uv build --wheel --out-dir dist .
	uv build --wheel --out-dir dist $(KHAI)

image: wheels
	docker build --platform linux/$${ARCH:-amd64} -f docker/Dockerfile \
		--build-arg KHAI_AUTOML_VERSION=$$($(VERSION_OF) pyproject.toml) \
		--build-arg KHAI_CORE_VERSION=$$(unzip -p dist/khai-*.whl '*/METADATA' | sed -n 's/^Version: //p') \
		--build-arg KHAI_CONTAINER_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/container.py' | $(CONTRACT_OF)) \
		--build-arg KHAI_CV_CONTRACT=$$(unzip -p dist/khai-*.whl 'khai/core/cv/schema/packs.py' | $(CONTRACT_OF)) \
		-t khai-automl:dev .
