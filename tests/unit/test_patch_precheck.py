# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Checking a proposed diff against the source text its author was shown."""

import difflib
import hashlib

import pytest

from tao_automl.discovery import patch_precheck
from tao_automl.discovery.patch_precheck import (
    PatchCheckUnavailable,
    patched_source_texts,
    source_patch_problems,
)
from tao_automl.discovery.research import ResearchEngine, ResearchError
from tao_automl.discovery.schema import SourcePatchOperation


SOURCE = "def step(value):\n    total = value + 1\n    return total\n"
PATH = "pkg/update.py"


def diff(before, after, path=PATH):
    return "".join(difflib.unified_diff(
        before.splitlines(keepends=True), after.splitlines(keepends=True),
        fromfile=f"a/{path}", tofile=f"b/{path}",
    ))


def operation(after, *, before=SOURCE, sha=None, path=PATH):
    return SourcePatchOperation(path, diff(before, after, path), expected_sha256=sha)


def describe(operations, sources=None):
    return [item.describe() for item in source_patch_problems(
        operations, {PATH: SOURCE} if sources is None else sources)]


def test_a_diff_that_applies_and_still_parses_has_no_problems():
    changed = SOURCE.replace("value + 1", "value + 2")
    digest = hashlib.sha256(SOURCE.encode()).hexdigest()
    assert describe([operation(changed, sha=digest)]) == []
    # Several operations on one file are applied in order, each against the text before it.
    again = changed.replace("return total", "return total * 3")
    second = operation(again, before=changed, sha=hashlib.sha256(changed.encode()).hexdigest())
    assert describe([operation(changed), second]) == []


def test_mechanical_defects_are_named_in_the_checker_s_own_words():
    changed = SOURCE.replace("value + 1", "value + 2")
    # A context line copied inexactly.
    inexact = SourcePatchOperation(PATH, diff(SOURCE, changed).replace("def step(value)", "def step(values)"))
    (problem,) = describe([inexact])
    assert problem.startswith("source change 1: ") and "does not apply" in problem
    assert "line 1" in problem
    # Nothing from the diff, the file or the tool's output is repeated.
    assert "step" not in problem and "pkg" not in problem and "error:" not in problem
    # The base digest of some other file.
    (problem,) = describe([operation(changed, sha="0" * 64)])
    assert "expected_sha256" in problem and "0000" not in problem
    # A header that names another file.
    (problem,) = describe([SourcePatchOperation(PATH, diff(SOURCE, changed, "pkg/other.py"))])
    assert "must name exactly the file" in problem
    # A patch that applies and leaves the file unparsable.
    broken = SOURCE.replace("    return total\n", "    return total +\n")
    (problem,) = describe([operation(broken)])
    assert "no longer valid Python" in problem
    # A second operation written against the original text instead of the patched one.
    stale = operation(SOURCE.replace("value + 1", "value + 5"))
    problems = describe([operation(changed), stale])
    assert len(problems) == 1 and problems[0].startswith("source change 2: ")


def test_a_diff_that_removes_or_replaces_the_file_is_a_defect_not_a_crash():
    removal = "".join(difflib.unified_diff(
        SOURCE.splitlines(keepends=True), [], fromfile=f"a/{PATH}", tofile="/dev/null"))
    (problem,) = describe([SourcePatchOperation(PATH, removal)])
    assert "removes the file" in problem
    # A change of the file into a link is never followed.
    link = (
        f"diff --git a/{PATH} b/{PATH}\n"
        "deleted file mode 100644\n"
        f"--- a/{PATH}\n+++ /dev/null\n@@ -1,3 +0,0 @@\n"
        + "".join("-" + line for line in SOURCE.splitlines(keepends=True))
        + f"diff --git a/{PATH} b/{PATH}\n"
        "new file mode 120000\n"
        f"--- /dev/null\n+++ b/{PATH}\n@@ -0,0 +1 @@\n+/etc/hostname\n\\ No newline at end of file\n"
    )
    problems = describe([SourcePatchOperation(PATH, link)])
    assert len(problems) == 1 and "hostname" not in problems[0]


def test_what_cannot_be_judged_is_left_alone():
    changed = SOURCE.replace("value + 1", "value + 2")
    assert describe([operation(changed)], {}) == []
    assert describe([operation(changed)], {"pkg/else.py": SOURCE}) == []
    assert describe([], {PATH: SOURCE}) == []
    # A non-Python file is applied but not parsed.
    text = "alpha: 1\nbeta: [\n"
    yaml = SourcePatchOperation("conf/x.yaml", diff(text, text.replace("alpha: 1", "alpha: 2"), "conf/x.yaml"))
    assert describe([yaml], {"conf/x.yaml": text}) == []
    # A file that did not parse here before the patch is not held to parsing after it.
    odd = "print 'written for another interpreter'\nvalue = 1\n"
    still_odd = SourcePatchOperation("old.py", diff(odd, odd.replace("value = 1", "value = 2"), "old.py"))
    assert describe([still_odd], {"old.py": odd}) == []


def test_a_link_created_by_one_change_is_never_written_or_read_through(tmp_path):
    other_path = "pkg/model.py"
    other = "def model():\n    return 1\n"
    victim = tmp_path / "operator_file"
    victim.write_text("must not change\n")
    absent = tmp_path / "must_not_appear"
    for target in (victim, absent):
        # A valid change to one file, followed by a section that turns the OTHER supplied file's
        # path into a link. The section has no ---/+++ lines of its own.
        link = (f"diff --git a/{other_path} b/{other_path}\nnew file mode 120000\n@@ -0,0 +1 @@\n+{target}\n"
                "\\ No newline at end of file\n")
        operations = [
            SourcePatchOperation(PATH, diff(SOURCE, SOURCE.replace("value + 1", "value + 2")) + link),
            SourcePatchOperation(other_path, diff(other, other.replace("return 1", "return 2"), other_path)),
        ]
        problems = [item.describe() for item in source_patch_problems(
            operations, {PATH: SOURCE, other_path: other})]
        assert len(problems) == 1 and problems[0].startswith("source change 1: ")
        assert "must only change the content" in problems[0]
        assert victim.read_text() == "must not change\n" and not absent.exists()
    # A mode change, a rename and a second file in one change are refused the same way.
    for extra in ("old mode 100644\nnew mode 100755\n", "rename from a\nrename to b\n"):
        (problem,) = describe([SourcePatchOperation(
            PATH, f"diff --git a/{PATH} b/{PATH}\n" + extra
            + diff(SOURCE, SOURCE.replace("value + 1", "value + 2")))])
        assert "must only change the content" in problem


def test_a_defect_found_before_the_check_breaks_is_still_reported(monkeypatch):
    import tao_automl.discovery.patch_precheck as module

    changed = SOURCE.replace("value + 1", "value + 2")
    inexact = SourcePatchOperation(PATH, diff(SOURCE, changed).replace("def step(value)", "def step(values)"))
    second_path = "pkg/other.py"
    real = module._apply
    calls = []

    def breaks_on_second(text, operation, environment):
        calls.append(operation.relative_path)
        if len(calls) == 2:
            raise RuntimeError("the check itself failed")
        return real(text, operation, environment)

    monkeypatch.setattr(module, "_apply", breaks_on_second)
    problems = source_patch_problems(
        [inexact, SourcePatchOperation(second_path, diff(SOURCE, changed, second_path))],
        {PATH: SOURCE, second_path: SOURCE})
    assert [item.operation_index for item in problems] == [0]


def test_the_text_after_a_recipe_s_changes_is_what_a_further_change_starts_from():
    first = SOURCE.replace("value + 1", "value + 2")
    second = first.replace("return total", "return total * 2")
    parent = (operation(first, sha=hashlib.sha256(SOURCE.encode()).hexdigest()),)
    texts = patched_source_texts(parent, {PATH: SOURCE})
    assert texts == {PATH: first}
    # A change written against that text, carrying its digest, applies after the parent's.
    further = operation(second, before=first, sha=hashlib.sha256(texts[PATH].encode()).hexdigest())
    assert describe((*parent, further)) == []
    assert patched_source_texts((*parent, further), {PATH: SOURCE}) == {PATH: second}
    # Written against the original text instead, it is refused with the reason.
    stale = operation(SOURCE.replace("return total", "return total * 2"),
                      sha=hashlib.sha256(SOURCE.encode()).hexdigest())
    assert "expected_sha256 is not the SHA-256" in describe((*parent, stale))[0]


def test_no_text_is_stated_for_a_file_that_was_not_supplied_or_whose_change_fails():
    changed = SOURCE.replace("value + 1", "value + 2")
    assert patched_source_texts((operation(changed),), {}) == {}
    broken = SourcePatchOperation(PATH, diff(SOURCE.replace("total", "sum"), changed))
    assert patched_source_texts((broken,), {PATH: SOURCE}) == {}
    assert patched_source_texts((), {PATH: SOURCE}) == {}


def test_a_check_that_cannot_run_is_an_error_and_never_a_smaller_answer(monkeypatch):
    # The text goes into a research request that a resumed campaign must rebuild exactly.
    changed = SOURCE.replace("value + 1", "value + 2")

    def broken(*_arguments, **_keywords):
        raise OSError("no scratch space")

    monkeypatch.setattr(patch_precheck, "_apply", broken)
    with pytest.raises(PatchCheckUnavailable):
        patched_source_texts((operation(changed),), {PATH: SOURCE})
    # Reporting problems to a role stays best effort: nothing is invented and nothing fails.
    assert describe((operation(changed),)) == []
    # Nothing to derive needs no check at all.
    assert patched_source_texts((operation(changed),), {}) == {}
    with pytest.raises(ResearchError, match="could not be derived"):
        ResearchEngine._source_after_changes([(operation(changed),)], {PATH: SOURCE})


def test_parent_views_state_each_text_once_and_within_one_budget(monkeypatch):
    first = SOURCE.replace("value + 1", "value + 2")
    other = SOURCE.replace("value + 1", "value + 3")
    parents = [(operation(first),), (operation(first),), (operation(other),), ()]
    views = ResearchEngine._source_after_changes(parents, {PATH: SOURCE})
    digest = hashlib.sha256(first.encode()).hexdigest()
    assert views[0] == [{"relative_path": PATH, "sha256": digest, "text": first}]
    # The same result is not repeated; its digest still is.
    assert views[1] == [{"relative_path": PATH, "sha256": digest,
                         "text_omitted": "identical to the text listed earlier under this sha256"}]
    assert views[2][0]["text"] == other and views[3] == []
    # The same parents give the same views, whatever was derived before.
    assert ResearchEngine._source_after_changes(parents, {PATH: SOURCE}) == views
    # Past the budget the digest is still stated, so a further change can still be anchored.
    monkeypatch.setattr(ResearchEngine, "PARENT_SOURCE_TEXT_BUDGET", len(first))
    bounded = ResearchEngine._source_after_changes(parents, {PATH: SOURCE})
    assert bounded[0][0]["text"] == first
    assert "text" not in bounded[2][0] and bounded[2][0]["text_omitted"].startswith("too long")
    assert bounded[2][0]["sha256"] == hashlib.sha256(other.encode()).hexdigest()

