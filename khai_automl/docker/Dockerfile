# HPO container: the operation container (khai.core.cv.container) for the hpo gear's decisions.
# It runs only `decide` Jobs (the trial proposer, the propose_trial layout): no model pack, no GPU.
# A trial's train and evaluate Jobs run in the model's container.
ARG BASE=python:3.12-slim-bookworm
FROM ${BASE}

ARG KHAI_AUTOML_VERSION=0.1.0.dev0
ARG KHAI_CORE_VERSION=0.1.0.dev5
ARG KHAI_CONTAINER_CONTRACT
ARG KHAI_CV_CONTRACT
LABEL ai.nvidia.khai.container-contract="${KHAI_CONTAINER_CONTRACT}" \
      ai.nvidia.khai.domain="cv" \
      ai.nvidia.khai.stack="hpo" \
      ai.nvidia.khai.entrypoint="khai-op" \
      ai.nvidia.khai.domain.version="${KHAI_AUTOML_VERSION}" \
      ai.nvidia.khai.core.version="${KHAI_CORE_VERSION}" \
      ai.nvidia.khai.cv.contract="${KHAI_CV_CONTRACT}"

WORKDIR /opt/khai
COPY dist/*.whl /wheels/
RUN pip install --no-cache-dir --find-links /wheels "khai-automl[ops]"

# KHAI_STACK: the stack whose operations this image runs; KHAI_DECLARES: the stack whose gear
# declarations its describe document carries.
ENV KHAI_STACK=hpo \
    KHAI_DECLARES=hpo

ARG KHAI_UID=1000
RUN (id -u ${KHAI_UID} >/dev/null 2>&1 || useradd --create-home --uid ${KHAI_UID} khai) \
 && mkdir -p /khai/jobs /khai/data /khai/models /khai/cache /khai/sealed \
 && chown -R ${KHAI_UID} /khai
USER ${KHAI_UID}

ENTRYPOINT ["khai-op"]
CMD ["idle"]
