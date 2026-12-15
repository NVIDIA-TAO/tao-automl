# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A research provider whose model answers through files.

``MailboxResearchProvider`` implements the ordinary ``ResearchProvider``
protocol, so the engine's prompts, typed decoding, leakage guards, critic
independence and audit apply unchanged. Instead of calling an endpoint it
writes each request into a numbered folder and waits for an answer file. Any
research agent that can read and write files can then act as the research
model: an interactive assistant session, a person, or a batch tool.

One request folder holds::

    request.json          role, generation, retry information
    instructions.txt      the system prompt without its inline response contract
    context_readable.txt  the typed context with long text values printed as blocks
    response_schema.json  the JSON Schema the answer must satisfy
    system_prompt.txt     the exact system prompt, for audit
    context.json          the exact typed context (the user prompt's JSON), for audit
    response.json         written by the answering agent
    submitted.json        created by ``submit`` once the answer passes the checks

``instructions.txt`` and ``context_readable.txt`` carry exactly the content of
the two exact files. They exist because a file reader that truncates very long
lines would otherwise hide most of a source excerpt or of the inline contract,
which an endpoint receiving the same bytes would not.

An endpoint with structured outputs cannot return a structurally invalid
answer; a file can. ``check`` and ``submit`` give the answering agent the same
guarantee: they decode the answer with the engine's own typed schema and
confirm that every citation is one the request made visible. These checks are a
courtesy to the answering agent. The engine remains the only authority and
validates every submitted answer again.

Command line::

    python -m tao_automl.discovery.research_mailbox pending MAILBOX
    python -m tao_automl.discovery.research_mailbox check MAILBOX/0003
    python -m tao_automl.discovery.research_mailbox submit MAILBOX/0003
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import sys
import time
from typing import Any

from .research import (
    INVESTIGATION_ROLES,
    CriticOutput,
    InvestigationOutput,
    PlannerOutput,
    ProblemCompilerOutput,
    ResearchProviderError,
    ResearchProviderResponse,
    ResearchRequest,
    ResearchRole,
    ResultAnalysisOutput,
    _validate_invocation_collection_limits,
    _validate_invocation_enums,
    research_request_fingerprint,
)
from .schema import SchemaValidationError, StrictSchema


REQUEST_FILE = "request.json"
RESPONSE_FILE = "response.json"
SUBMITTED_FILE = "submitted.json"
ABORT_FILE = "ABORT"
# Written into a request folder that its controller stopped waiting for.
CANCELLED_FILE = "CANCELLED"
# Written when the controller has read the submitted answer.
CONSUMED_FILE = "CONSUMED"

_RESPONSE_TYPES: dict[str, type[StrictSchema]] = {
    ResearchRole.PROBLEM_COMPILER.value: ProblemCompilerOutput,
    **{role.value: InvestigationOutput for role in INVESTIGATION_ROLES},
    ResearchRole.NEXT_GENERATION_SYNTHESIZER.value: InvestigationOutput,
    ResearchRole.SCIENTIFIC_CRITIC.value: CriticOutput,
    ResearchRole.IMPLEMENTATION_PLANNER.value: PlannerOutput,
    ResearchRole.EXPERIMENT_RESULT_ANALYST.value: ResultAnalysisOutput,
}


def _write_atomic(path: Path, text: str) -> None:
    # Unique per writer: two waiters in one process must not share a temporary name.
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(6)}.tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, path)


def _is_request_folder(item: Path) -> bool:
    return item.is_dir() and item.name.isascii() and item.name.isdigit()


_LONG_TEXT = 160
_CONTRACT_MARKER = "\n\nRESPONSE CONTRACT: "


def render_readable(value: Any) -> str:
    """Print JSON with every long or multi-line string moved into a text block.

    The skeleton keeps the structure; each moved string is replaced by a
    numbered placeholder and printed verbatim below, so nothing is shortened
    and no line of the skeleton is long.
    """
    blocks: list[tuple[str, str]] = []

    def visit(item: Any, path: str) -> Any:
        if isinstance(item, str) and (len(item) > _LONG_TEXT or "\n" in item):
            blocks.append((path, item))
            return f"<<TEXT {len(blocks)} below>>"
        if isinstance(item, Mapping):
            return {str(key): visit(child, f"{path}.{key}") for key, child in item.items()}
        if isinstance(item, (list, tuple)):
            return [visit(child, f"{path}[{index}]") for index, child in enumerate(item)]
        return item

    skeleton = json.dumps(visit(value, "$"), indent=1, ensure_ascii=False)
    parts = [
        "Every value shown as <<TEXT n below>> is printed verbatim in the block with that number.",
        "", skeleton, "",
    ]
    for number, (path, text) in enumerate(blocks, start=1):
        parts.extend((f"===== TEXT {number}: {path} =====", text, f"===== END TEXT {number} =====", ""))
    return "\n".join(parts)


def split_instructions(system_prompt: str) -> str:
    """Return the system prompt without its inline contract, with a pointer to it."""
    head, marker, _contract = system_prompt.partition(_CONTRACT_MARKER)
    if not marker:
        return system_prompt
    return head + "\n\nRESPONSE CONTRACT: the JSON Schema in response_schema.json (same folder).\n"


def _schema_problems(value: Any, schema: Mapping[str, Any], path: str) -> list[str]:
    """Report required-key, unknown-key, enum and size violations.

    Types and cross-field rules are left to the typed decoder; this covers the
    rules a structured-output endpoint would have enforced before decoding.
    """
    problems: list[str] = []
    if "anyOf" in schema:
        alternatives = [_schema_problems(value, option, path) for option in schema["anyOf"]]
        if not any(not found for found in alternatives):
            problems.extend(min(alternatives, key=len))
        return problems
    if "const" in schema and value != schema["const"]:
        problems.append(f"{path}: must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        problems.append(f"{path}: must be one of {schema['enum']!r}")
    if schema.get("type") == "null" and value is not None:
        problems.append(f"{path}: must be null")
    if isinstance(value, Mapping) and schema.get("type") == "object":
        properties = schema.get("properties", {})
        for name in schema.get("required", ()):
            if name not in value:
                problems.append(f"{path}.{name}: required field is missing")
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in properties:
                    problems.append(f"{path}.{name}: unknown field")
        for name, item in value.items():
            if name in properties:
                problems.extend(_schema_problems(item, properties[name], f"{path}.{name}"))
            elif isinstance(schema.get("additionalProperties"), Mapping):
                problems.extend(_schema_problems(item, schema["additionalProperties"], f"{path}.{name}"))
    if isinstance(value, list) and schema.get("type") == "array":
        if "minItems" in schema and len(value) < schema["minItems"]:
            problems.append(f"{path}: needs at least {schema['minItems']} item(s)")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            problems.append(f"{path}: allows at most {schema['maxItems']} item(s)")
        if isinstance(schema.get("items"), Mapping):
            for index, item in enumerate(value):
                problems.extend(_schema_problems(item, schema["items"], f"{path}[{index}]"))
    return problems


def _cited_references(value: Any, path: str = "$") -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    if isinstance(value, Mapping):
        for name, item in value.items():
            if name == "evidence_references" and isinstance(item, list):
                found.extend((f"{path}.{name}", reference) for reference in item if isinstance(reference, str))
            else:
                found.extend(_cited_references(item, f"{path}.{name}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(_cited_references(item, f"{path}[{index}]"))
    return found


def check_response(folder: Path, raw: str | None = None) -> list[str]:
    """Return every problem found in ``folder/response.json``; empty means it may be submitted.

    ``raw`` is the answer text when the caller has already read it, so that
    exactly the checked bytes are the ones submitted.
    """
    folder = Path(folder)
    try:
        request = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
        schema = json.loads((folder / "response_schema.json").read_text(encoding="utf-8"))
        context = json.loads((folder / "context.json").read_text(encoding="utf-8"))
        if not isinstance(request, dict) or not {"role", "generation_number"} <= set(request):
            raise ValueError(f"{REQUEST_FILE} lacks the role or the generation number")
    except (OSError, ValueError) as exc:
        return [f"request folder is incomplete or unreadable: {exc}"]
    try:
        response = json.loads(
            (folder / RESPONSE_FILE).read_text(encoding="utf-8") if raw is None else raw
        )
    except OSError as exc:
        return [f"{RESPONSE_FILE} is missing: {exc}"]
    except json.JSONDecodeError as exc:
        return [f"{RESPONSE_FILE} is not valid JSON: {exc}"]
    if not isinstance(response, dict):
        return [f"{RESPONSE_FILE} must contain exactly one JSON object"]
    problems = _schema_problems(response, schema, "$")
    if response.get("role") != request["role"]:
        problems.append(f"$.role: must be {request['role']!r}")
    if response.get("generation_number") != request["generation_number"]:
        problems.append(f"$.generation_number: must be {request['generation_number']}")
    try:
        _validate_invocation_collection_limits(response, schema)
        _validate_invocation_enums(response, schema)
    except Exception as exc:  # noqa: BLE001 - reported to the answering agent verbatim
        problems.append(f"invocation limit: {exc}")
    response_type = _RESPONSE_TYPES.get(request["role"])
    if response_type is not None and not problems:
        try:
            response_type.from_dict(response)
        except (SchemaValidationError, TypeError, ValueError) as exc:
            problems.append(f"typed decoding: {exc}")
    visible = set(context.get("context_reference_ids", ()))
    for location, reference in _cited_references(response):
        if reference not in visible:
            problems.append(
                f"{location}: {reference!r} is not among this request's context_reference_ids"
            )
    return problems


def submit_response(folder: Path) -> list[str]:
    """Check the answer and, when clean, hand it to the waiting provider."""
    folder = Path(folder)
    if (folder / SUBMITTED_FILE).exists():
        return [f"{SUBMITTED_FILE} already exists; a submitted answer cannot be replaced"]
    if (folder / CANCELLED_FILE).exists():
        return ["this request was cancelled; nothing is waiting for its answer"]
    try:
        raw = (folder / RESPONSE_FILE).read_text(encoding="utf-8")
    except OSError as exc:
        return [f"{RESPONSE_FILE} is missing: {exc}"]
    problems = check_response(folder, raw)
    if not problems:
        _write_atomic(folder / SUBMITTED_FILE, raw)
        if (folder / CANCELLED_FILE).exists():
            # The controller gave up in the same instant and did not see the
            # answer: say so instead of reporting a submission nobody reads.
            (folder / SUBMITTED_FILE).unlink(missing_ok=True)
            return ["this request was cancelled; nothing is waiting for its answer"]
    return problems


def _sequence(folder: Path) -> tuple[int, str]:
    return (int(folder.name) if folder.name.isascii() and folder.name.isdigit() else -1, folder.name)


def pending_requests(mailbox: Path) -> list[Path]:
    """Return request folders that still wait for an answer, oldest first."""
    mailbox = Path(mailbox)
    if not mailbox.is_dir():
        return []
    return [
        folder for folder in sorted(mailbox.iterdir(), key=_sequence)
        if folder.is_dir() and (folder / REQUEST_FILE).is_file()
        and not (folder / SUBMITTED_FILE).exists()
        and not (folder / CANCELLED_FILE).exists()
    ]


class MailboxResearchProvider:
    """Research provider answered by an external agent through request folders."""

    def __init__(
        self,
        mailbox: Path | str,
        *,
        provider_id: str = "mailbox-research-agent",
        model: str = "external-research-agent",
        timeout_seconds: float = 6 * 3600.0,
        poll_seconds: float = 2.0,
        validation_error_source: Callable[[], str | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not all(
            isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0
            for value in (timeout_seconds, poll_seconds)
        ):
            raise ValueError("mailbox timeout and poll interval must be finite and positive")
        # Created on the first request: constructing a provider (for example
        # to print a plan) writes nothing.
        self.mailbox = Path(mailbox)
        self._provider_id = provider_id
        self.model = model
        self.timeout_seconds = float(timeout_seconds)
        self.poll_seconds = float(poll_seconds)
        # Optional: returns why the engine rejected the previous answer, so a
        # retry of the same request can say what to correct.
        self.validation_error_source = validation_error_source
        self._clock = clock
        self._sleep = sleep
        self._last_fingerprint: str | None = None
        self._last_folder: str | None = None

    @property
    def provider_id(self) -> str:
        """Return the stable provider identity used in prompt audits."""
        return self._provider_id

    @property
    def configuration_fingerprint(self) -> str:
        """Identify the transport; the answering agent is recorded per call."""
        return hashlib.sha256(
            json.dumps({"provider": self._provider_id, "model": self.model, "transport": "mailbox-v1"},
                       sort_keys=True).encode("utf-8")
        ).hexdigest()

    def maximum_request_tokens(self, request: ResearchRequest) -> int:
        """Return a conservative token bound for budget reservation."""
        return (len(request.system_prompt) + len(request.user_prompt)) // 3 + 16_384

    def _next_folder(self) -> Path:
        """Create the next numbered folder; another writer may take a number first."""
        for _ in range(64):
            existing = [int(item.name) for item in self.mailbox.iterdir() if _is_request_folder(item)]
            folder = self.mailbox / f"{(max(existing) + 1 if existing else 1):04d}"
            try:
                folder.mkdir()
            except FileExistsError:
                continue
            return folder
        raise ResearchProviderError("could not allocate a mailbox request folder")

    def _waiting_folder(self, fingerprint: str) -> Path | None:
        """Return a published request for the same call whose answer nobody has read.

        A controller that was restarted (or that timed out and was started
        again) asks for the same call it was already waiting for. Publishing it
        a second time would leave the first folder pending, and an agent that
        answered the first, before or while the controller was down, would be
        answering nobody. A folder whose answer was already read is never
        returned: asking again after that is a retry and gets its own folder.
        """
        if not self.mailbox.is_dir():
            return None
        folders = sorted(
            (item for item in self.mailbox.iterdir()
             if _is_request_folder(item) and (item / REQUEST_FILE).is_file()),
            key=_sequence, reverse=True,
        )
        for folder in folders:
            if (folder / CANCELLED_FILE).exists() or (folder / CONSUMED_FILE).exists():
                continue
            try:
                published = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(published, dict) and published.get("request_fingerprint") == fingerprint:
                return folder
        return None

    # An answer sits in its folder until this provider has read it and the
    # engine has asked for something else, so a controller that dies while
    # waiting, or between reading and recording, has used up nothing.
    interrupted_attempts_consume_nothing = True

    def _wait(self, folder: Path, request: ResearchRequest) -> ResearchProviderResponse:
        deadline = self._clock() + self.timeout_seconds
        submitted = folder / SUBMITTED_FILE
        while not submitted.exists():
            reason = None
            if (self.mailbox / ABORT_FILE).exists():
                reason = f"mailbox research was aborted before request {folder.name} was answered"
            elif self._clock() >= deadline:
                reason = (
                    f"mailbox request {folder.name} ({request.role.value}) was not answered within "
                    f"{self.timeout_seconds:.0f} seconds"
                )
            if reason is not None:
                # Tell answering agents that nobody waits for this folder any more.
                _write_atomic(folder / CANCELLED_FILE, reason + "\n")
                if submitted.exists():
                    # An answer arrived in the same instant: it wins.
                    (folder / CANCELLED_FILE).unlink(missing_ok=True)
                    break
                raise ResearchProviderError(reason)
            self._sleep(self.poll_seconds)
        raw = submitted.read_text(encoding="utf-8")
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ResearchProviderError(
                f"mailbox request {folder.name} holds a submitted answer that is not JSON; "
                "answers must be submitted with the submit command"
            ) from exc
        return ResearchProviderResponse(
            payload=payload,
            provider_call_id=f"mailbox:{folder.name}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}",
            model=self.model,
            metadata={"transport": "mailbox-v1", "request_folder": folder.name},
        )

    def complete(self, request: ResearchRequest) -> ResearchProviderResponse:
        """Publish the request and block until its answer is submitted."""
        self.mailbox.mkdir(parents=True, exist_ok=True)
        fingerprint = research_request_fingerprint(request)
        retry_of = self._last_folder if fingerprint == self._last_fingerprint else None
        if self._last_folder is not None:
            # The engine is asking for something (else, or again): it has
            # finished with the previous answer, which must never be read twice.
            previous = self.mailbox / self._last_folder
            if (previous / SUBMITTED_FILE).exists() and not (previous / CONSUMED_FILE).exists():
                _write_atomic(previous / CONSUMED_FILE, "read and recorded by the controller\n")
        rejection = None
        if retry_of is not None and self.validation_error_source is not None:
            rejection = self.validation_error_source()
        if retry_of is None:
            waiting = self._waiting_folder(fingerprint)
            if waiting is not None:
                self._last_fingerprint, self._last_folder = fingerprint, waiting.name
                return self._wait(waiting, request)
        folder = self._next_folder()
        self._last_fingerprint, self._last_folder = fingerprint, folder.name
        context = json.loads(request.context_json)
        (folder / "system_prompt.txt").write_text(request.system_prompt, encoding="utf-8")
        (folder / "instructions.txt").write_text(split_instructions(request.system_prompt), encoding="utf-8")
        (folder / "context.json").write_text(
            json.dumps(context, indent=1, ensure_ascii=False), encoding="utf-8")
        (folder / "context_readable.txt").write_text(render_readable(context), encoding="utf-8")
        (folder / "response_schema.json").write_text(
            json.dumps(_plain(request.response_schema), indent=1), encoding="utf-8")
        _write_atomic(folder / REQUEST_FILE, json.dumps({
            "sequence": folder.name,
            "role": request.role.value,
            "generation_number": request.generation_number,
            # The contract text is part of system_prompt.txt; keep its identity only.
            "response_contract_sha256": hashlib.sha256(
                request.response_contract.encode("utf-8")).hexdigest(),
            "request_fingerprint": fingerprint,
            "metadata": {key: value for key, value in _plain(request.metadata).items()
                         if key != "durable_research_scope"},
            "retry_of": retry_of,
            "previous_answer_rejected_because": rejection,
            "answer_file": RESPONSE_FILE,
            "how_to_answer": (
                "Read instructions.txt (the instructions), context_readable.txt (the request's "
                "input) and response_schema.json (the response contract). system_prompt.txt and "
                "context.json are the exact originals of the first two, kept for audit; they "
                f"contain very long lines. Write one JSON object to {RESPONSE_FILE} in this "
                "folder, then run `python -m tao_automl.discovery.research_mailbox submit` on this "
                "folder. Submission succeeds only when the answer passes the structural checks."
            ),
        }, indent=1))
        return self._wait(folder, request)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(item) for item in value)
    return value


def main(argv: Sequence[str] | None = None) -> int:
    """Run the answering agent's helper commands."""
    parser = argparse.ArgumentParser(description="Answer Discovery research requests through files.")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("pending", help="list unanswered request folders").add_argument("mailbox", type=Path)
    commands.add_parser("check", help="check response.json without submitting").add_argument("folder", type=Path)
    commands.add_parser("submit", help="check response.json and submit it").add_argument("folder", type=Path)
    arguments = parser.parse_args(argv)
    if arguments.command == "pending":
        for folder in pending_requests(arguments.mailbox):
            request = json.loads((folder / REQUEST_FILE).read_text(encoding="utf-8"))
            print(f"{folder}  {request['role']}  generation {request['generation_number']}")
        return 0
    problems = (check_response if arguments.command == "check" else submit_response)(arguments.folder)
    if problems:
        print(f"{len(problems)} problem(s):")
        for problem in problems:
            print(" -", problem)
        return 1
    print("submitted" if arguments.command == "submit" else "no problems found")
    return 0


__all__ = [
    "CANCELLED_FILE",
    "CONSUMED_FILE",
    "MailboxResearchProvider",
    "check_response",
    "pending_requests",
    "submit_response",
]


if __name__ == "__main__":
    sys.exit(main())
