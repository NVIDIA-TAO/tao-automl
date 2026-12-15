# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The mailbox research provider and the answering agent's structural checks."""

import json
import threading
from types import MappingProxyType

import pytest

from tao_automl.discovery.research import (
    ResearchProviderError,
    ResearchRequest,
    ResearchRole,
    ResultAnalysisOutput,
    json_schema_for,
)
from tao_automl.discovery.research_mailbox import (
    MailboxResearchProvider,
    check_response,
    main,
    pending_requests,
    render_readable,
    split_instructions,
    submit_response,
)
from tao_automl.discovery.research_prompts import build_system_prompt, build_user_prompt


def request(sequence=0, generation=1):
    context = {
        "context_reference_ids": ["packet-1", "finding-a"],
        "evidence": [{"record_id": "packet-1", "excerpt": "line one\n" + "x" * 5000}],
        "generation": generation,
    }
    context_json = json.dumps(context)
    schema = json_schema_for(ResultAnalysisOutput)
    return ResearchRequest(
        request_id=f"request-{sequence}",
        role=ResearchRole.EXPERIMENT_RESULT_ANALYST,
        generation_number=1,
        system_prompt=build_system_prompt("experiment_result_analyst", 1, json.dumps(schema)),
        user_prompt=build_user_prompt(context_json),
        context_json=context_json,
        response_contract=json.dumps(schema),
        response_schema=schema,
        evidence_record_ids=("packet-1",),
        allowed_evidence_kinds=("prior_experiment",),
        metadata=MappingProxyType({}),
    )


def answer(reference="packet-1"):
    return {
        "role": "experiment_result_analyst", "generation_number": 1,
        "findings": [{
            "finding_id": "f1", "role": "experiment_result_analyst", "generation_number": 1,
            "observation": "The measured value moved.", "inference": "The change had an effect.",
            "recommended_action": "Repeat it under another seed.",
            "evidence_references": [reference], "confidence": 0.5,
        }],
        "remaining_failure_modes": [], "compatibility_findings": [], "uncertainty": "One run.",
    }


def complete_in_background(provider, item):
    result = {}

    def target():
        try:
            result["response"] = provider.complete(item)
        except Exception as exc:  # noqa: BLE001 - surfaced to the test thread
            result["error"] = exc

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, result


def wait_for_request(mailbox):
    for _ in range(500):
        found = pending_requests(mailbox)
        if found and (found[0] / "request.json").exists():
            return found[0]
        threading.Event().wait(0.01)
    raise AssertionError("no request was published")


def test_readable_rendering_is_lossless_and_has_no_long_lines():
    value = {"a": "short", "source": "def f():\n    return 1\n", "deep": [{"text": "y" * 4000}]}
    text = render_readable(value)
    assert "def f():\n    return 1\n" in text and "y" * 4000 in text
    skeleton = text.split("===== TEXT 1")[0]
    assert all(len(line) < 200 for line in skeleton.splitlines())
    prompt = build_system_prompt("scientific_critic", 0, '{"type":"object"}')
    instructions = split_instructions(prompt)
    assert '{"type":"object"}' not in instructions
    assert prompt.startswith(instructions.split("\n\nRESPONSE CONTRACT:")[0])


def test_request_is_published_checked_and_returned(tmp_path):
    provider = MailboxResearchProvider(tmp_path / "mailbox", poll_seconds=0.01, timeout_seconds=30)
    thread, result = complete_in_background(provider, request())
    folder = wait_for_request(tmp_path / "mailbox")
    for name in ("instructions.txt", "context_readable.txt", "response_schema.json",
                 "system_prompt.txt", "context.json"):
        assert (folder / name).is_file()
    assert (folder / "system_prompt.txt").read_text() == request().system_prompt
    assert json.loads((folder / "context.json").read_text()) == json.loads(request().context_json)
    assert "x" * 5000 in (folder / "context_readable.txt").read_text()

    assert "response.json is missing" in check_response(folder)[0]
    # A citation the request never made visible is caught before submission.
    (folder / "response.json").write_text(json.dumps(answer("invented-reference")))
    problems = submit_response(folder)
    assert any("invented-reference" in item for item in problems)
    assert not (folder / "submitted.json").exists()
    # So is a structurally invalid answer.
    broken = answer()
    del broken["uncertainty"]
    (folder / "response.json").write_text(json.dumps(broken))
    assert any("uncertainty" in item for item in check_response(folder))
    assert main(["check", str(folder)]) == 1

    (folder / "response.json").write_text(json.dumps(answer()))
    assert main(["submit", str(folder)]) == 0
    thread.join(timeout=5)
    response = result["response"]
    assert response.payload == answer()
    assert response.provider_call_id.startswith("mailbox:0001:")
    assert pending_requests(tmp_path / "mailbox") == []
    assert submit_response(folder) and "already exists" in submit_response(folder)[0]


def test_retry_names_the_previous_rejection_and_calls_stay_distinct(tmp_path):
    reasons = ["the critic did not cover every candidate"]
    provider = MailboxResearchProvider(
        tmp_path / "mailbox", poll_seconds=0.01, validation_error_source=lambda: reasons[0])
    identities = []
    for expected_retry in (None, "0001"):
        thread, result = complete_in_background(provider, request())
        folder = wait_for_request(tmp_path / "mailbox")
        published = json.loads((folder / "request.json").read_text())
        assert published["retry_of"] == expected_retry
        assert published["previous_answer_rejected_because"] == (reasons[0] if expected_retry else None)
        (folder / "response.json").write_text(json.dumps(answer()))
        assert submit_response(folder) == []
        thread.join(timeout=5)
        identities.append(result["response"].provider_call_id)
    assert len(set(identities)) == 2


def test_unanswered_and_aborted_requests_fail_closed(tmp_path):
    provider = MailboxResearchProvider(tmp_path / "slow", timeout_seconds=0.05, poll_seconds=0.01)
    with pytest.raises(ResearchProviderError, match="was not answered"):
        provider.complete(request())
    provider = MailboxResearchProvider(tmp_path / "aborted", poll_seconds=0.01)
    # Constructing a provider writes nothing; the folder appears with the first request.
    assert not (tmp_path / "aborted").exists()
    (tmp_path / "aborted").mkdir()
    (tmp_path / "aborted" / "ABORT").write_text("stop")
    with pytest.raises(ResearchProviderError, match="aborted"):
        provider.complete(request())


def test_a_request_nobody_waits_for_is_marked_and_cannot_be_answered(tmp_path):
    provider = MailboxResearchProvider(tmp_path / "slow", timeout_seconds=0.05, poll_seconds=0.01)
    with pytest.raises(ResearchProviderError):
        provider.complete(request())
    folder = tmp_path / "slow" / "0001"
    assert (folder / "CANCELLED").is_file()
    assert pending_requests(tmp_path / "slow") == []
    (folder / "response.json").write_text(json.dumps(answer()))
    assert "cancelled" in submit_response(folder)[0]
    assert not (folder / "submitted.json").exists()


class _Killed(BaseException):
    """Stands in for a controller process that dies while it waits."""


def publish_and_die(mailbox, item):
    """Publish a request as a controller would, then die before any answer is read."""
    def die(_seconds):
        raise _Killed()

    provider = MailboxResearchProvider(mailbox, poll_seconds=0.01, sleep=die)
    with pytest.raises(_Killed):
        provider.complete(item)
    (folder,) = pending_requests(mailbox)
    assert not (folder / "CANCELLED").exists()
    return folder


def test_a_restarted_controller_waits_on_the_request_it_already_published(tmp_path):
    mailbox = tmp_path / "mailbox"
    folder = publish_and_die(mailbox, request())
    # A new controller process asks for the same call: no second folder appears.
    second = MailboxResearchProvider(mailbox, poll_seconds=0.01, timeout_seconds=30)
    thread, result = complete_in_background(second, request())
    threading.Event().wait(0.1)
    assert [item.name for item in pending_requests(mailbox)] == ["0001"]
    (folder / "response.json").write_text(json.dumps(answer()))
    assert submit_response(folder) == []
    thread.join(timeout=5)
    assert result["response"].payload == answer()
    assert result["response"].metadata["request_folder"] == "0001"
    # A different call still gets its own folder, and the first answer is then marked as read.
    thread, result = complete_in_background(second, request(generation=2))
    for _ in range(500):
        if (mailbox / "0002" / "request.json").exists():
            break
        threading.Event().wait(0.01)
    assert (mailbox / "0002" / "request.json").exists() and (folder / "CONSUMED").is_file()
    (mailbox / "ABORT").write_text("stop")
    thread.join(timeout=5)
    assert "aborted" in str(result["error"])


def test_an_answer_submitted_while_the_controller_was_down_is_read_on_restart(tmp_path):
    mailbox = tmp_path / "mailbox"
    folder = publish_and_die(mailbox, request())
    (folder / "response.json").write_text(json.dumps(answer()))
    assert submit_response(folder) == []
    restarted = MailboxResearchProvider(mailbox, poll_seconds=0.01, timeout_seconds=30)
    # An interrupted wait uses up nothing: the answer is still there to be read.
    assert restarted.interrupted_attempts_consume_nothing
    response = restarted.complete(request())
    assert response.metadata["request_folder"] == "0001"
    # A controller that dies after reading and before recording reads the same answer again.
    assert not (folder / "CONSUMED").exists()
    again = MailboxResearchProvider(mailbox, poll_seconds=0.01, timeout_seconds=30)
    assert again.complete(request()).provider_call_id == response.provider_call_id
    # Asking again from the same controller is a retry: the answer is marked as read, and a
    # new folder names the one it replaces.
    thread, result = complete_in_background(again, request())
    for _ in range(500):
        if (mailbox / "0002" / "request.json").exists():
            break
        threading.Event().wait(0.01)
    assert (folder / "CONSUMED").is_file()
    assert json.loads((mailbox / "0002" / "request.json").read_text())["retry_of"] == "0001"
    (mailbox / "ABORT").write_text("stop")
    thread.join(timeout=5)
    assert "aborted" in str(result["error"])


def test_a_submission_that_loses_the_race_with_cancellation_says_so(tmp_path, monkeypatch):
    import tao_automl.discovery.research_mailbox as module

    mailbox = tmp_path / "mailbox"
    folder = publish_and_die(mailbox, request())
    (folder / "response.json").write_text(json.dumps(answer()))
    write = module._write_atomic

    def write_then_cancel(target, content):
        write(target, content)
        if target.name == "submitted.json":
            # The controller gives up at exactly this moment.
            write(target.with_name("CANCELLED"), "gave up\n")

    monkeypatch.setattr(module, "_write_atomic", write_then_cancel)
    problems = submit_response(folder)
    assert problems and "cancelled" in problems[0]
    assert not (folder / "submitted.json").exists()


def test_mailbox_inputs_and_ordering_are_checked(tmp_path):
    for bad in (float("nan"), float("inf"), 0, -1, True):
        with pytest.raises(ValueError):
            MailboxResearchProvider(tmp_path / "bad", timeout_seconds=bad)
    mailbox = tmp_path / "ordered"
    for name in ("9999", "10000", "0002"):
        (mailbox / name).mkdir(parents=True)
        (mailbox / name / "request.json").write_text("{}")
    assert [item.name for item in pending_requests(mailbox)] == ["0002", "9999", "10000"]
    # A damaged request is reported, not raised.
    (mailbox / "0002" / "response_schema.json").write_text("{}")
    (mailbox / "0002" / "context.json").write_text("{}")
    assert "incomplete or unreadable" in check_response(mailbox / "0002")[0]
    # Two providers on one folder never collide on a number.
    shared = tmp_path / "shared"
    shared.mkdir()
    providers = [MailboxResearchProvider(shared, poll_seconds=0.01) for _ in range(2)]
    names = []

    def allocate(provider):
        for _ in range(20):
            names.append(provider._next_folder().name)

    threads = [threading.Thread(target=allocate, args=(item,)) for item in providers]
    for item in threads:
        item.start()
    for item in threads:
        item.join()
    assert len(names) == 40 and len(set(names)) == 40


def test_an_answer_that_arrives_at_the_moment_of_cancellation_wins(tmp_path):
    mailbox = tmp_path / "mailbox"
    ticks = []

    def clock():
        # The second reading is the deadline check: the answer is submitted in that instant.
        ticks.append(None)
        if len(ticks) == 2:
            folder = mailbox / "0001"
            (folder / "response.json").write_text(json.dumps(answer()))
            assert submit_response(folder) == []
        return float(len(ticks) * 100)

    provider = MailboxResearchProvider(mailbox, timeout_seconds=50, poll_seconds=0.01, clock=clock)
    response = provider.complete(request())
    assert response.payload == answer()
    assert not (mailbox / "0001" / "CANCELLED").exists()

