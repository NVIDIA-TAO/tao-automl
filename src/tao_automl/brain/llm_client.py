# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""LLM Client abstraction for AutoML brain capabilities.

Supports OpenAI-compatible APIs (OpenAI, NVIDIA NIM, vLLM, Ollama, etc.)
with configurable endpoint, model, API key, retry logic, and token tracking.
"""
import hashlib
import json
import logging
import math
import os
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol

logger = logging.getLogger(__name__)


LLM_TRANSPORT_FRAMING_TOKEN_BOUND = 1024


def _optional_metadata_attribute(value: Any, name: str) -> Any:
    """Ignore unavailable diagnostic fields without changing transport behavior."""
    try:
        return getattr(value, name, None)
    except Exception:
        return None


def _failure_identifier(value: Any, configured_secret: str = "") -> Optional[str]:
    """Omit malformed, unbounded or credential-shaped diagnostic identifiers."""
    if not isinstance(value, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,254}", value) is None:
        return None
    if configured_secret and configured_secret in value:
        return None
    if re.search(r"(?i)(?:sk-|nvapi-|hf_|gh[pousr]_|github_pat_|AKIA|AIza|bearer|password|secret|api[_-]?key)", value):
        return None
    return value


def canonical_chat_request_token_bound(request_kwargs: Dict[str, Any]) -> int:
    """Conservatively bound a complete chat request plus its completion.

    OpenAI-compatible providers may account the structured-output schema as
    prompt input.  Count every byte in the exact transport payload so the
    response format can never bypass Discovery's fail-closed token preflight.
    """
    maximum_completion_tokens = request_kwargs.get("max_tokens")
    if (
        isinstance(maximum_completion_tokens, bool)
        or not isinstance(maximum_completion_tokens, int)
        or maximum_completion_tokens <= 0
    ):
        raise ValueError("max_tokens must be a positive integer")
    request_bytes = len(json.dumps(
        request_kwargs,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8"))
    return (
        request_bytes
        + LLM_TRANSPORT_FRAMING_TOKEN_BOUND
        + maximum_completion_tokens
    )


class LLMResponseLimitError(RuntimeError):
    """A provider response exceeded a caller-declared byte ceiling."""


class LLMCompletionTruncatedError(RuntimeError):
    """A provider reported that generation stopped at its token limit."""


def _config_bool(value: Any, *, name: str) -> bool:
    """Parse a boolean configuration value without truthy-string surprises."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
    raise ValueError(f"{name} must be a boolean")


def _config_temperature(value: Any) -> Optional[float]:
    """Resolve explicit omission or a finite OpenAI-compatible sampling value."""
    if value is None or isinstance(value, str) and value.strip().casefold() in {"none", "null"}:
        return None
    if isinstance(value, bool):
        raise ValueError("llm_temperature must be null or a finite number between 0 and 2")
    try:
        resolved = float(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError("llm_temperature must be null or a finite number between 0 and 2") from None
    if not math.isfinite(resolved) or not 0 <= resolved <= 2:
        raise ValueError("llm_temperature must be null or a finite number between 0 and 2")
    return resolved


class LLMAttemptAuthorizationError(RuntimeError):
    """An explicit policy decision denied a physical LLM request."""


class LLMAttemptLifecycleError(RuntimeError):
    """A durable LLM accounting hook failed for a retryable reason."""

    def __init__(
        self,
        context: "LLMAttemptContext",
        succeeded: bool | None,
        *,
        phase: str = "after",
        failed_attempts: tuple["LLMFailureEvidence", ...] = (),
    ):
        if phase == "before":
            message = (
                "accounting persistence failed before a physical LLM attempt "
                f"({context.attempt_id})"
            )
        else:
            state = "successful" if succeeded else "failed"
            message = (
                f"accounting reconciliation failed after a {state} physical LLM "
                f"attempt ({context.attempt_id})"
            )
        super().__init__(message)
        self.context = context
        self.phase = phase
        self.provider_request_completed = phase != "before"
        self.failed_attempts = failed_attempts


def first_json_object(value: Any) -> Optional[Dict[str, Any]]:
    """Return an object from normal or list-wrapped JSON model output."""
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        return next((item for item in value if isinstance(item, dict)), None)
    return None


@dataclass
class LLMConfig:
    """Configuration for LLM client, resolved from params -> env -> defaults."""

    endpoint: str = ""
    model: str = ""
    api_key: str = ""
    temperature: Optional[float] = 0.7
    max_tokens: int = 4096
    timeout: int = 120
    max_retries: int = 3
    retry_delay: float = 2.0
    structured_output_mode: str = "json_schema"
    max_response_bytes: int = 131_072
    stream_responses: bool = True

    def __post_init__(self) -> None:
        """Normalize sampling configuration, including direct dataclass construction."""
        self.temperature = _config_temperature(self.temperature)

    @classmethod
    def from_params(cls, params: Optional[Dict[str, Any]] = None) -> "LLMConfig":
        """Build config from algorithm_specific_params, falling back to env vars."""
        params = params or {}
        return cls(
            endpoint=params.get(
                "llm_endpoint",
                params.get(
                    "base_url",
                    os.getenv("AUTOML_LLM_ENDPOINT", "https://inference-api.nvidia.com"),
                ),
            ),
            model=params.get(
                "llm_model",
                params.get(
                    "model",
                    os.getenv("AUTOML_LLM_MODEL", "gcp/google/gemini-3.1-pro-preview"),
                ),
            ),
            api_key=params.get(
                "llm_api_key",
                params.get(
                    "api_key",
                    os.getenv("AUTOML_LLM_API_KEY", os.getenv("NVIDIA_API_KEY", "")),
                ),
            ),
            temperature=_config_temperature(params.get(
                "llm_temperature",
                os.getenv("AUTOML_LLM_TEMPERATURE", "0.7")
            )),
            max_tokens=int(params.get(
                "llm_max_tokens",
                os.getenv("AUTOML_LLM_MAX_TOKENS", "4096")
            )),
            timeout=int(params.get(
                "llm_timeout",
                os.getenv("AUTOML_LLM_TIMEOUT", "120")
            )),
            max_retries=int(params.get(
                "llm_max_retries",
                os.getenv("AUTOML_LLM_MAX_RETRIES", "3")
            )),
            retry_delay=float(params.get(
                "llm_retry_delay",
                os.getenv("AUTOML_LLM_RETRY_DELAY", "2.0")
            )),
            structured_output_mode=str(params.get(
                "llm_structured_output_mode",
                os.getenv("AUTOML_LLM_STRUCTURED_OUTPUT_MODE", "json_schema"),
            )).strip().casefold(),
            max_response_bytes=int(params.get(
                "llm_max_response_bytes",
                os.getenv("AUTOML_LLM_MAX_RESPONSE_BYTES", "131072"),
            )),
            stream_responses=_config_bool(
                params.get(
                    "llm_stream_responses",
                    os.getenv("AUTOML_LLM_STREAM_RESPONSES", "true"),
                ),
                name="llm_stream_responses",
            ),
        )


@dataclass
class LLMUsage:
    """Tracks cumulative token usage across calls."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    num_calls: int = 0
    total_latency_ms: float = 0.0
    errors: int = 0
    num_attempts: int = 0

    def record(self, prompt_tok: int, completion_tok: int, latency_ms: float):
        """Record one successful physical LLM attempt."""
        self.prompt_tokens += prompt_tok
        self.completion_tokens += completion_tok
        self.total_tokens += prompt_tok + completion_tok
        self.num_calls += 1
        self.num_attempts += 1
        self.total_latency_ms += latency_ms

    def record_error(self, latency_ms: float) -> None:
        """Record one failed physical LLM attempt."""
        self.errors += 1
        self.num_attempts += 1
        self.total_latency_ms += latency_ms

    @classmethod
    def from_dict(cls, value: Optional[Dict[str, Any]]) -> "LLMUsage":
        """Restore a cumulative snapshot, including legacy snapshots."""
        value = value or {}
        num_calls = int(value.get("num_calls", 0))
        errors = int(value.get("errors", 0))
        usage = cls(
            prompt_tokens=int(value.get("prompt_tokens", 0)),
            completion_tokens=int(value.get("completion_tokens", 0)),
            total_tokens=int(value.get("total_tokens", 0)),
            num_calls=num_calls,
            total_latency_ms=float(value.get("total_latency_ms", 0.0)),
            errors=errors,
            num_attempts=int(value.get("num_attempts", num_calls + errors)),
        )
        if any(
            value < 0
            for value in (
                usage.prompt_tokens,
                usage.completion_tokens,
                usage.total_tokens,
                usage.num_calls,
                usage.total_latency_ms,
                usage.errors,
                usage.num_attempts,
            )
        ):
            raise ValueError("LLM usage fields must be non-negative")
        if usage.num_attempts < usage.num_calls + usage.errors:
            raise ValueError("LLM num_attempts cannot be smaller than calls plus errors")
        return usage

    def to_dict(self) -> Dict[str, Any]:
        """Serialize usage stats to dict."""
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "num_calls": self.num_calls,
            "total_latency_ms": round(self.total_latency_ms, 1),
            "errors": self.errors,
            "num_attempts": self.num_attempts,
        }


@dataclass(frozen=True)
class LLMAttemptContext:
    """Non-secret identity for one physical model transport attempt."""

    logical_call_id: str
    attempt_id: str
    attempt_number: int
    maximum_attempts: int
    model: str
    request_fingerprint: str = ""
    maximum_request_tokens: int | None = None


@dataclass(frozen=True)
class LLMFailureEvidence:
    """Observed failure diagnostics, never accounting usage or replay content."""

    logical_call_id: str
    attempt_id: str
    attempt_number: int
    provider_response_id: Optional[str] = None
    provider_request_id: Optional[str] = None
    finish_reason: Optional[str] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    usage_status: str = "unavailable"
    reported_usage_exceeds_request_bound: bool = False

    def __post_init__(self):
        """Constrain provider-owned observations to small non-secret scalars."""
        for name in ("logical_call_id", "attempt_id"):
            if _failure_identifier(getattr(self, name)) is None:
                raise ValueError("failed-attempt identity must be a bounded non-secret identifier")
        if type(self.attempt_number) is not int or not 1 <= self.attempt_number <= 2**31 - 1:
            raise ValueError("failed-attempt ordinal must be a positive bounded integer")
        for name in ("provider_response_id", "provider_request_id"):
            object.__setattr__(self, name, _failure_identifier(getattr(self, name)))
        if self.finish_reason not in {None, "stop", "length", "tool_calls", "content_filter", "function_call"}:
            raise ValueError("unsupported failure finish reason")
        values = (self.prompt_tokens, self.completion_tokens, self.total_tokens, self.reasoning_tokens)
        if any(value is not None and (type(value) is not int or not 0 <= value <= 2**63 - 1) for value in values):
            raise ValueError("observed failure usage must contain bounded nonnegative integers")
        if self.usage_status not in {"unavailable", "invalid_or_incomplete", "provider_reported"}:
            raise ValueError("unsupported failure usage status")
        if self.usage_status == "provider_reported":
            if self.prompt_tokens is None or self.completion_tokens is None:
                raise ValueError("observed failure usage is incomplete or inconsistent")
            if ((self.total_tokens is not None and self.total_tokens != self.prompt_tokens + self.completion_tokens)
                    or (self.reasoning_tokens is not None and self.reasoning_tokens > self.completion_tokens)):
                raise ValueError("observed failure usage is incomplete or inconsistent")
        elif any(value is not None for value in values):
            raise ValueError("unavailable failure usage must not contain fabricated counters")
        if type(self.reported_usage_exceeds_request_bound) is not bool:
            raise ValueError("observed bound discrepancy must be boolean")

    def to_dict(self) -> Dict[str, Any]:
        """Project only explicitly observed fields, without inferred zero usage."""
        fields = {
            "logical_call_id": self.logical_call_id,
            "attempt_id": self.attempt_id,
            "attempt_number": self.attempt_number,
            "provider_response_id": self.provider_response_id,
            "provider_request_id": self.provider_request_id,
            "finish_reason": self.finish_reason,
        }
        usage = {
            name: getattr(self, name)
            for name in ("prompt_tokens", "completion_tokens", "total_tokens", "reasoning_tokens")
            if getattr(self, name) is not None
        }
        return {
            **{name: value for name, value in fields.items() if value is not None},
            "observed_usage": usage,
            "usage_status": self.usage_status,
            "accounting_effect": "none; failed-attempt reservation retained",
            **({"reported_usage_exceeds_request_bound": True}
               if self.reported_usage_exceeds_request_bound else {}),
        }


@dataclass(frozen=True)
class LLMAttemptOutcome:
    """Minimal result supplied to an attempt-accounting lifecycle."""

    succeeded: bool
    latency_ms: float
    error_type: Optional[str] = None
    response_content: Optional[str] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    failure_evidence: Optional[LLMFailureEvidence] = None


@dataclass(frozen=True)
class LLMAttemptReplay:
    """Authenticated response from a prior, not-yet-adopted physical attempt."""

    response_receipt_id: str
    request_fingerprint: str
    model: str
    content: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    maximum_request_tokens: int | None = None


class LLMAttemptLifecycle(Protocol):
    """Fail-closed hooks bracketing every physical model request."""

    def before_llm_attempt(self, context: LLMAttemptContext) -> None:
        """Durably reserve one physical request before the transport is called."""
        raise NotImplementedError

    def after_llm_attempt(
        self, context: LLMAttemptContext, outcome: LLMAttemptOutcome
    ) -> None:
        """Durably reconcile the request, whether it succeeded or failed."""
        raise NotImplementedError

    def replay_llm_response(
        self, context: LLMAttemptContext
    ) -> Optional[LLMAttemptReplay]:
        """Return a matching durable response instead of authorizing transport."""
        raise NotImplementedError

    def acknowledge_llm_responses(self) -> None:
        """Mark delivered responses adopted after caller state is durable."""
        raise NotImplementedError


@dataclass
class LLMResponse:
    """Parsed LLM response."""

    content: str = ""
    json_content: Optional[Any] = None
    usage: Optional[Dict[str, int]] = None
    latency_ms: float = 0.0
    error: Optional[str] = None
    finish_reason: Optional[str] = None
    response_bytes: int = 0
    json_repair: Optional[str] = None
    failed_attempts: tuple[LLMFailureEvidence, ...] = ()

    @property
    def ok(self) -> bool:
        """Return True if no error occurred."""
        return self.error is None


class LLMClient:
    """OpenAI-compatible LLM client with retry logic, JSON extraction, and usage tracking."""

    def __init__(
        self,
        config: Optional[LLMConfig] = None,
        params: Optional[Dict[str, Any]] = None,
        attempt_lifecycle: Optional[LLMAttemptLifecycle] = None,
    ):
        """Initialize the LLMClient."""
        if config is None:
            config = LLMConfig.from_params(params)
        if attempt_lifecycle is not None and (
            not callable(getattr(attempt_lifecycle, "before_llm_attempt", None))
            or not callable(getattr(attempt_lifecycle, "after_llm_attempt", None))
        ):
            raise TypeError(
                "LLM attempt lifecycle must implement before_llm_attempt and "
                "after_llm_attempt"
            )
        self.config = config
        self.usage = LLMUsage()
        self.attempt_lifecycle = attempt_lifecycle
        self._client = None

    def _get_client(self):
        """Lazy-initialize the OpenAI client."""
        if self._client is None:
            try:
                from openai import OpenAI
                logger.info(
                    "Initializing OpenAI client: endpoint=%s, model=%s, api_key_present=%s, timeout=%d",
                    self.config.endpoint,
                    self.config.model,
                    bool(self.config.api_key),
                    self.config.timeout,
                )
                self._client = OpenAI(
                    base_url=self.config.endpoint,
                    api_key=self.config.api_key or "not-set",
                    timeout=self.config.timeout,
                    # Every physical transport attempt must cross the
                    # lifecycle reservation hook. Hidden SDK retries would
                    # otherwise spend unreserved calls/tokens.
                    max_retries=0,
                )
            except ImportError:
                logger.warning(
                    "openai package not installed. Install with: pip install openai"
                )
                raise
        return self._client

    def _chat_request_kwargs(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        response_schema_name: str = "structured_response",
        stream: bool = False,
    ) -> Dict[str, Any]:
        """Build the exact provider payload used by transport and preflight."""
        temp = _config_temperature(temperature if temperature is not None else self.config.temperature)
        tokens = max_tokens if max_tokens is not None else self.config.max_tokens
        kwargs: Dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "max_tokens": tokens,
        }
        if temp is not None:
            kwargs["temperature"] = temp
        if response_schema is not None:
            if not json_mode:
                raise ValueError("response_schema requires json_mode")
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": response_schema_name,
                    # Discovery still validates through its own strict typed
                    # schemas. ``false`` permits portable mapping-valued fields
                    # that strict OpenAI schemas cannot represent.
                    "strict": False,
                    "schema": response_schema,
                },
            }
        elif json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if stream:
            kwargs["stream"] = True
            kwargs["stream_options"] = {"include_usage": True}
        # Validate max_tokens and prove the complete payload is serializable at
        # the same boundary used for fail-closed accounting.
        canonical_chat_request_token_bound(kwargs)
        return kwargs

    def maximum_request_tokens(
        self,
        messages: List[Dict[str, Any]],
        *,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        response_schema_name: str = "structured_response",
        stream: bool = False,
    ) -> int:
        """Return the canonical token bound for the exact chat transport."""
        kwargs = self._chat_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
            stream=stream,
        )
        return canonical_chat_request_token_bound(kwargs)

    def chat(
        self,
        messages: List[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
        response_schema: Optional[Dict[str, Any]] = None,
        response_schema_name: str = "structured_response",
        max_response_bytes: Optional[int] = None,
        stream: bool = False,
        strict_json: bool = False,
        repair_json: bool = False,
    ) -> LLMResponse:
        """Send a chat completion request with retry logic.

        Args:
            messages: List of {role, content} dicts.
            temperature: Override configured temperature; None uses configuration.
                A configured None omits the parameter from the provider request.
            max_tokens: Override default max_tokens.
            json_mode: If True, request JSON output and attempt to parse it.
            response_schema: Optional provider-enforced JSON Schema. Supplying
                this selects ``json_schema`` instead of generic ``json_object``.
            max_response_bytes: Hard UTF-8 response ceiling.
            stream: Stream the response so the byte ceiling can terminate a
                runaway generation before the provider finishes it.
            strict_json: Reject prose surrounding an otherwise valid object.
            repair_json: Permit syntax-only removal of trailing commas;
                missing containers and string contents are never repaired.

        Returns:
            LLMResponse with content and optional parsed json_content.
        """
        if max_response_bytes is not None and (
            isinstance(max_response_bytes, bool)
            or not isinstance(max_response_bytes, int)
            or max_response_bytes <= 0
        ):
            raise ValueError("max_response_bytes must be a positive integer")
        kwargs = self._chat_request_kwargs(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=json_mode,
            response_schema=response_schema,
            response_schema_name=response_schema_name,
            stream=stream,
        )

        last_error = None
        logical_call_id = uuid.uuid4().hex
        request_fingerprint = self._request_fingerprint(kwargs)
        # The same exact kwargs are transported below, including the response
        # schema, so an accounting lifecycle can reserve before any physical
        # request.
        maximum_request_tokens = canonical_chat_request_token_bound(kwargs)
        failed_attempts: list[LLMFailureEvidence] = []
        for attempt in range(1, self.config.max_retries + 1):
            attempt_context = LLMAttemptContext(
                logical_call_id=logical_call_id,
                attempt_id=f"{logical_call_id}-{attempt:04d}",
                attempt_number=attempt,
                maximum_attempts=self.config.max_retries,
                model=self.config.model,
                request_fingerprint=request_fingerprint,
                maximum_request_tokens=maximum_request_tokens,
            )
            replay_loader = getattr(
                self.attempt_lifecycle, "replay_llm_response", None
            )
            if callable(replay_loader):
                try:
                    replay = replay_loader(attempt_context)
                except LLMAttemptAuthorizationError:
                    raise
                except Exception as exc:
                    raise LLMAttemptLifecycleError(
                        attempt_context, None, phase="before"
                    ) from exc
                if replay is not None:
                    return self._response_from_replay(
                        replay,
                        request_fingerprint=request_fingerprint,
                        json_mode=json_mode,
                        max_response_bytes=max_response_bytes,
                        strict_json=strict_json,
                        repair_json=repair_json,
                    )
            # This hook deliberately sits outside the transport exception
            # handler. A failed reservation is not a model error and must not
            # trigger an unreserved retry.
            if self.attempt_lifecycle is not None:
                try:
                    self.attempt_lifecycle.before_llm_attempt(attempt_context)
                except LLMAttemptAuthorizationError:
                    raise
                except Exception as exc:
                    raise LLMAttemptLifecycleError(
                        attempt_context, None, phase="before"
                    ) from exc
            t0 = time.monotonic()
            transport_error: Exception | None = None
            content = ""
            usage: Dict[str, int] = {}
            usage_reported = False
            finish_reason: Optional[str] = None
            observation: Dict[str, Any] = {}
            try:
                client = self._get_client()
                response = client.chat.completions.create(**kwargs)
                observation["provider_response_id"] = _optional_metadata_attribute(response, "id")
                observation["provider_request_id"] = _optional_metadata_attribute(response, "_request_id")
                if stream:
                    content, response_usage, finish_reason = self._read_stream(
                        response, max_response_bytes=max_response_bytes,
                        observation=observation,
                    )
                else:
                    observation["usage"] = _optional_metadata_attribute(response, "usage")
                    content = response.choices[0].message.content or ""
                    response_usage = getattr(response, "usage", None)
                    finish_reason = getattr(response.choices[0], "finish_reason", None)
                    observation.update(usage=response_usage, finish_reason=finish_reason)
                    self._check_response_bytes(content, max_response_bytes)
                if finish_reason == "length":
                    raise LLMCompletionTruncatedError(
                        "provider stopped structured output at its token limit"
                    )
                usage = {
                    "prompt_tokens": getattr(response_usage, "prompt_tokens", 0) or 0,
                    "completion_tokens": getattr(response_usage, "completion_tokens", 0) or 0,
                }
                usage_reported = response_usage is not None
            except Exception as e:
                transport_error = e
                if observation.get("provider_request_id") is None:
                    observation["provider_request_id"] = _optional_metadata_attribute(e, "request_id")
            latency = (time.monotonic() - t0) * 1000

            if transport_error is not None:
                last_error = str(transport_error)
                failure_evidence = self._failure_evidence(attempt_context, observation)
                failed_attempts.append(failure_evidence)
                self.usage.record_error(latency)
                if self.attempt_lifecycle is not None:
                    try:
                        self.attempt_lifecycle.after_llm_attempt(
                            attempt_context,
                            LLMAttemptOutcome(
                                succeeded=False,
                                latency_ms=latency,
                                error_type=type(transport_error).__name__,
                                failure_evidence=failure_evidence,
                            ),
                        )
                    except Exception as exc:
                        raise LLMAttemptLifecycleError(
                            attempt_context, succeeded=False,
                            failed_attempts=tuple(failed_attempts),
                        ) from exc
                cause_chain = []
                exc: Optional[BaseException] = transport_error
                while exc is not None:
                    cause_chain.append(f"{type(exc).__name__}: {exc}")
                    exc = getattr(exc, "__cause__", None) or getattr(exc, "__context__", None)
                logger.warning(
                    "LLM call failed (attempt %d/%d): %s | cause chain: %s",
                    attempt, self.config.max_retries, last_error,
                    " -> ".join(cause_chain),
                )
                if failure_evidence.reported_usage_exceeds_request_bound:
                    # Preserve conservative accounting, but do not issue
                    # another attempt after an observed bound discrepancy.
                    break
                if attempt < self.config.max_retries:
                    time.sleep(self.config.retry_delay * attempt)
                continue

            self.usage.record(
                usage["prompt_tokens"],
                usage["completion_tokens"],
                latency,
            )
            if self.attempt_lifecycle is not None:
                # Like the pre-hook, reconciliation failures are control-plane
                # failures. Propagate them without issuing another request.
                try:
                    self.attempt_lifecycle.after_llm_attempt(
                        attempt_context,
                        LLMAttemptOutcome(
                            succeeded=True,
                            latency_ms=latency,
                            response_content=content,
                            prompt_tokens=usage["prompt_tokens"],
                            completion_tokens=usage["completion_tokens"],
                        ),
                    )
                except Exception as exc:
                    raise LLMAttemptLifecycleError(
                        attempt_context, succeeded=True,
                        failed_attempts=tuple(failed_attempts),
                    ) from exc

            result = LLMResponse(
                content=content,
                usage=usage if usage_reported else {},
                latency_ms=latency,
                finish_reason=finish_reason,
                response_bytes=len(content.encode("utf-8")),
                failed_attempts=tuple(failed_attempts),
            )

            if json_mode:
                result.json_content, result.json_repair = self._extract_json_result(
                    content,
                    strict=strict_json,
                    repair=repair_json,
                )

            logger.info(
                "LLM call succeeded (attempt %d/%d, %.0fms, %d tokens)",
                attempt, self.config.max_retries, latency,
                usage.get("completion_tokens", 0),
            )
            return result

        return LLMResponse(
            error=f"All {len(failed_attempts)} attempts failed: {last_error}",
            failed_attempts=tuple(failed_attempts),
        )

    def _failure_evidence(
        self, context: LLMAttemptContext, observation: Dict[str, Any]
    ) -> LLMFailureEvidence:
        """Retain bounded scalar observations without changing failure charges."""
        observed = observation.get("usage")
        usage = {}
        usage_status = "unavailable"
        exceeds_bound = False
        if observed is not None:
            usage_status = "invalid_or_incomplete"
            prompt = _optional_metadata_attribute(observed, "prompt_tokens")
            completion = _optional_metadata_attribute(observed, "completion_tokens")
            total = _optional_metadata_attribute(observed, "total_tokens")
            details = _optional_metadata_attribute(observed, "completion_tokens_details")
            reasoning = _optional_metadata_attribute(details, "reasoning_tokens")
            if (type(prompt) is int and prompt >= 0 and type(completion) is int and completion >= 0
                    and type(context.maximum_request_tokens) is int):
                exceeds_bound = prompt + completion > context.maximum_request_tokens
            values = (prompt, completion, total, reasoning)
            valid = all(value is None or (type(value) is int and 0 <= value <= 2**63 - 1) for value in values)
            if valid and prompt is not None and completion is not None:
                if ((total is None or total == prompt + completion)
                        and (reasoning is None or reasoning <= completion)):
                    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
                             "total_tokens": total, "reasoning_tokens": reasoning}
                    usage_status = "provider_reported"
        reason = observation.get("finish_reason")
        if not isinstance(reason, str) or reason not in {"stop", "length", "tool_calls", "content_filter", "function_call"}:
            reason = None
        return LLMFailureEvidence(
            logical_call_id=context.logical_call_id,
            attempt_id=context.attempt_id,
            attempt_number=context.attempt_number,
            provider_response_id=_failure_identifier(observation.get("provider_response_id"), self.config.api_key),
            provider_request_id=_failure_identifier(observation.get("provider_request_id"), self.config.api_key),
            finish_reason=reason,
            usage_status=usage_status,
            reported_usage_exceeds_request_bound=exceeds_bound,
            **usage,
        )

    def _request_fingerprint(self, kwargs: Dict[str, Any]) -> str:
        """Hash request semantics without persisting prompts or credentials."""
        payload = {
            "endpoint": self.config.endpoint,
            "request": kwargs,
        }
        encoded = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def _response_from_replay(
        self,
        replay: LLMAttemptReplay,
        *,
        request_fingerprint: str,
        json_mode: bool,
        max_response_bytes: int | None = None,
        strict_json: bool = False,
        repair_json: bool = False,
    ) -> LLMResponse:
        """Validate and return a durable response without a provider call."""
        if not isinstance(replay, LLMAttemptReplay):
            raise TypeError("LLM replay hook returned an invalid response object")
        if replay.request_fingerprint != request_fingerprint:
            raise ValueError("LLM replay request fingerprint does not match")
        if replay.model != self.config.model:
            raise ValueError("LLM replay model does not match")
        invalid_usage = any((
            replay.prompt_tokens < 0,
            replay.completion_tokens < 0,
            replay.latency_ms < 0,
        ))
        invalid_limit = (
            replay.maximum_request_tokens is not None
            and replay.maximum_request_tokens <= 0
        )
        if not replay.response_receipt_id or invalid_usage or invalid_limit:
            raise ValueError("LLM replay response fields are invalid")
        self._check_response_bytes(replay.content, max_response_bytes)
        self.usage.record(
            replay.prompt_tokens,
            replay.completion_tokens,
            replay.latency_ms,
        )
        response = LLMResponse(
            content=replay.content,
            usage={
                "prompt_tokens": replay.prompt_tokens,
                "completion_tokens": replay.completion_tokens,
            },
            latency_ms=replay.latency_ms,
            finish_reason="replay",
            response_bytes=len(replay.content.encode("utf-8")),
        )
        if json_mode:
            response.json_content, response.json_repair = self._extract_json_result(
                replay.content,
                strict=strict_json,
                repair=repair_json,
            )
        logger.info(
            "Adopted durable LLM response receipt %s without a provider call",
            replay.response_receipt_id,
        )
        return response

    @staticmethod
    def _check_response_bytes(text: str, maximum: int | None) -> None:
        if maximum is not None and len(text.encode("utf-8")) > maximum:
            raise LLMResponseLimitError(
                f"LLM response exceeded the {maximum}-byte ceiling"
            )

    @classmethod
    def _read_stream(cls, response, *, max_response_bytes: int | None, observation=None):
        """Collect a completion stream while enforcing its UTF-8 byte ceiling."""
        parts: list[str] = []
        size = 0
        usage = None
        finish_reason = None
        try:
            for chunk in response:
                chunk_usage = getattr(chunk, "usage", None)
                if chunk_usage is not None:
                    usage = chunk_usage
                    if observation is not None:
                        observation["usage"] = chunk_usage
                if observation is not None:
                    for attribute, name in (("id", "provider_response_id"), ("_request_id", "provider_request_id")):
                        value = _optional_metadata_attribute(chunk, attribute)
                        if value is not None and observation.get(name) is None:
                            observation[name] = value
                choices = getattr(chunk, "choices", ()) or ()
                if not choices:
                    continue
                choice = choices[0]
                reason = getattr(choice, "finish_reason", None)
                if reason is not None:
                    finish_reason = str(reason)
                    if observation is not None:
                        observation["finish_reason"] = finish_reason
                delta = getattr(choice, "delta", None)
                value = getattr(delta, "content", None)
                if value is None:
                    continue
                if not isinstance(value, str):
                    raise TypeError("streamed LLM text content must be a string")
                size += len(value.encode("utf-8"))
                if max_response_bytes is not None and size > max_response_bytes:
                    raise LLMResponseLimitError(
                        f"LLM response exceeded the {max_response_bytes}-byte ceiling"
                    )
                parts.append(value)
        finally:
            close = getattr(response, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:  # pragma: no cover - best-effort transport cleanup
                    logger.debug("Failed to close LLM response stream", exc_info=True)
        return "".join(parts), usage, finish_reason

    @staticmethod
    def _syntax_only_json_repair(text: str) -> tuple[str, str] | None:
        """Remove trailing commas; never synthesize or finish a JSON value."""
        if len(text.encode("utf-8")) > 131_072:
            return None
        stack: list[str] = []
        in_string = False
        escaped = False
        trailing_comma_positions: list[int] = []
        root_closed = False
        for index, character in enumerate(text):
            if in_string:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    in_string = False
                continue
            if character == '"':
                in_string = True
                continue
            if root_closed:
                if not character.isspace():
                    return None
                continue
            if character in "{[":
                stack.append("}" if character == "{" else "]")
            elif character in "}]":
                if not stack or stack.pop() != character:
                    return None
                if not stack:
                    root_closed = True
            elif character == ",":
                next_index = index + 1
                while next_index < len(text) and text[next_index].isspace():
                    next_index += 1
                if next_index < len(text) and text[next_index] in "}]":
                    trailing_comma_positions.append(index)
        if (
            in_string
            or escaped
            or stack
            or len(trailing_comma_positions) > 16
        ):
            return None
        repaired = text
        repair_kinds: list[str] = []
        if trailing_comma_positions:
            positions = set(trailing_comma_positions)
            repaired = "".join(
                character for index, character in enumerate(repaired)
                if index not in positions
            )
            repair_kinds.append("remove_trailing_commas")
        if not repair_kinds:
            return None
        try:
            json.loads(repaired)
        except json.JSONDecodeError:
            return None
        return repaired, "+".join(repair_kinds)

    @classmethod
    def _extract_json_result(
        cls,
        text: str,
        *,
        strict: bool = False,
        repair: bool = False,
    ) -> tuple[Optional[Any], Optional[str]]:
        """Extract JSON and report any bounded, syntax-only normalization."""
        text = text.strip()
        try:
            return json.loads(text), None
        except json.JSONDecodeError:
            pass

        fenced = re.fullmatch(
            r"```(?:json)?\s*(.*?)\s*```",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if fenced is not None:
            candidate = fenced.group(1).strip()
            try:
                return json.loads(candidate), "strip_markdown_fence"
            except json.JSONDecodeError:
                if repair:
                    repaired = cls._syntax_only_json_repair(candidate)
                    if repaired is not None:
                        value, kind = repaired
                        return json.loads(value), f"strip_markdown_fence+{kind}"
            return None, None

        if repair:
            repaired = cls._syntax_only_json_repair(text)
            if repaired is not None:
                value, kind = repaired
                return json.loads(value), kind

        if strict:
            logger.warning("Could not extract one strict JSON value from LLM response")
            return None, None

        for marker in ("```json", "```"):
            if marker in text:
                start = text.index(marker) + len(marker)
                end = text.index("```", start) if "```" in text[start:] else len(text)
                try:
                    return json.loads(text[start:end].strip()), "legacy_extract_fence"
                except (json.JSONDecodeError, ValueError):
                    pass

        for open_char, close_char in [("{", "}"), ("[", "]")]:
            start = text.find(open_char)
            if start != -1:
                depth = 0
                for i in range(start, len(text)):
                    if text[i] == open_char:
                        depth += 1
                    elif text[i] == close_char:
                        depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1]), "legacy_extract_value"
                        except json.JSONDecodeError:
                            break

        logger.warning("Could not extract JSON from LLM response")
        return None, None

    @classmethod
    def _extract_json(cls, text: str) -> Optional[Any]:
        """Backward-compatible best-effort JSON extraction."""
        value, _ = cls._extract_json_result(text)
        return value

    def get_usage_summary(self) -> Dict[str, Any]:
        """Return cumulative usage stats."""
        return self.usage.to_dict()

    def restore_usage(self, value: Optional[Dict[str, Any]]) -> None:
        """Restore cumulative usage from a brain checkpoint."""
        self.usage = LLMUsage.from_dict(value)
