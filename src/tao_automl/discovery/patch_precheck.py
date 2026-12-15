# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check a proposed source patch against the source text its author was shown.

A recipe that changes trainer source carries a unified diff. The compiler
applies it much later, in an isolated copy of the source tree, and a diff that
does not apply ends the recipe for that generation. Most such failures are
mechanical: a wrong line number, a context line copied inexactly, a missing
newline. This module runs the same application check at the moment the diff is
proposed, on the authenticated text of the file alone, so the author can be
told what is wrong while it can still answer again.

The check grants nothing and trusts nothing:

* The text of each file is carried in memory between changes. Every change is
  applied in its own fresh directory that holds only that one file, so nothing
  an earlier diff created can be written through or read by a later step.
* A diff may only change the content of the file it names. Sections that
  create, delete, rename, copy, link or re-mode anything are a defect.
* After applying, the directory must hold exactly that one ordinary file; it
  is read without following links and up to a fixed size.
* A defect is described only in the checker's own words. No text from the
  diff, the file or the tool's output is repeated.

A patch that passes is still compiled and gated as before, and anything the
check cannot judge is left to the compiler.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import re
import stat
import tempfile

from .compiler import (
    _GIT_CONTROL_MAX_CAPTURE_BYTES,
    RecipeCompilationError,
    _diff_paths,
    _run_bounded_git,
)
from .schema import SourcePatchOperation


_MAX_PATCHED_BYTES = 4 * 1024 * 1024
# Extended-header lines of a diff section that does something other than
# change the content of an existing ordinary file.
_STRUCTURAL = re.compile(
    r"^(?:new file mode|deleted file mode|old mode|new mode|rename from|rename to|"
    r"copy from|copy to|similarity index|dissimilarity index|GIT binary patch|Binary files)\b",
    re.MULTILINE,
)
_SECTION = re.compile(r"^diff --git ", re.MULTILINE)


class PatchCheckUnavailable(RuntimeError):
    """The check itself could not run (no tool, no scratch space, a timeout)."""


@dataclass(frozen=True, slots=True)
class PatchProblem:
    """One mechanical defect of one source change, in controller-authored words."""

    operation_index: int
    reason: str

    def describe(self) -> str:
        """Return the defect without quoting any model- or file-authored text."""
        return f"source change {self.operation_index + 1}: {self.reason}"


def _parses(text: bytes, name: str) -> tuple[bool, int | None]:
    try:
        compile(text.decode("utf-8"), name, "exec")
    except SyntaxError as exc:
        return False, exc.lineno
    except (UnicodeDecodeError, ValueError):
        return False, None
    return True, None


def _only_file(root: Path, relative: str) -> str:
    """Classify the tree after an apply: 'ok', 'missing', 'oversized' or 'other'."""
    target = root / relative
    seen_target = False
    for directory, names, files in os.walk(root, followlinks=False):
        for name in (*names, *files):
            entry = Path(directory) / name
            mode = os.lstat(entry).st_mode
            if entry == target:
                if not stat.S_ISREG(mode):
                    return "other"
                seen_target = True
            elif stat.S_ISDIR(mode):
                if entry not in target.parents:
                    return "other"
            else:
                return "other"
    if not seen_target:
        return "missing"
    return "oversized" if os.lstat(target).st_size > _MAX_PATCHED_BYTES else "ok"


def _apply(text: bytes, operation: SourcePatchOperation, environment: Mapping[str, str]) -> tuple[bytes | None, str | None]:
    """Apply one diff to one file's text in a fresh directory.

    Returns ``(new text, None)`` or ``(None, reason)``. ``(None, None)`` means
    the change could not be judged.
    """
    path = operation.relative_path
    with tempfile.TemporaryDirectory(prefix="patch-precheck-") as scratch:
        root = Path(scratch).resolve()
        destination = root / path
        if root not in destination.parents:
            return None, None
        if destination.parent != root:
            destination.parent.mkdir(parents=True, exist_ok=False)
        descriptor = os.open(destination, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(text)
        scoped = {**environment, "GIT_CEILING_DIRECTORIES": str(root.parent)}
        for check_only in (True, False):
            argv = ["git", "apply", "--no-index", "--whitespace=error-all"]
            if check_only:
                argv.append("--check")
            argv.append("-")
            completed = _run_bounded_git(
                argv, cwd=root, timeout_seconds=30,
                max_capture_bytes=_GIT_CONTROL_MAX_CAPTURE_BYTES,
                context="patch pre-check", input_text=operation.unified_diff,
                environment=scoped,
            )
            if completed.returncode != 0:
                # Only a line number is taken from the tool, and only from the
                # message about this file, bounded by the file's own length.
                line = re.search(
                    r"^error: patch failed: " + re.escape(path) + r":(\d{1,7})$",
                    completed.stderr or "", re.MULTILINE,
                )
                where = ""
                if line and 1 <= int(line.group(1)) <= text.count(b"\n") + 1:
                    where = f" (first failing hunk starts at line {int(line.group(1))})"
                return None, (
                    "the diff does not apply to the file text it is written against"
                    f"{where}; check line numbers, context lines, whitespace and the final newline"
                )
        state = _only_file(root, path)
        if state == "missing":
            return None, "the diff removes the file; a source change must leave the file in place"
        if state == "other":
            return None, (
                "the diff creates, links or changes something other than the content of the "
                "file given in relative_path"
            )
        if state == "oversized":
            return None, None
        descriptor = os.open(destination, os.O_RDONLY | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as stream:
            return stream.read(_MAX_PATCHED_BYTES + 1), None


def source_patch_problems(
    operations: Sequence[SourcePatchOperation],
    sources: Mapping[str, str],
) -> list[PatchProblem]:
    """Return why the patches would fail to apply; empty when they would not.

    ``sources`` maps a relative path to the exact text of that file. Operations
    on files that are not in ``sources`` are not judged. Several operations on
    one file are applied in order, as the compiler applies them. A Python file
    that parsed before the patch must still parse after it. A failure of the
    check itself ends the check: what was found before it is still returned,
    and nothing is invented.
    """
    return _walk(operations, sources)[0]


def patched_source_texts(
    operations: Sequence[SourcePatchOperation],
    sources: Mapping[str, str],
) -> dict[str, str]:
    """Return the text of each changed file after every change to it has applied.

    Only files in ``sources`` whose changes all apply are returned, so a caller
    can state the exact text, and its SHA-256, that a further change starts
    from. A file whose result is not UTF-8 text is left out.

    The result is put into a research request, which a resumed campaign must
    rebuild byte for byte. What is left out is therefore a property of the
    inputs alone. When the check itself cannot run, this raises
    ``PatchCheckUnavailable`` instead of returning less.
    """
    if not any(operation.relative_path in sources for operation in operations):
        return {}
    _problems, current, unusable, complete = _walk(operations, sources)
    if not complete:
        raise PatchCheckUnavailable("the source changes could not be applied for inspection")
    texts: dict[str, str] = {}
    for path, content in current.items():
        if path in unusable:
            continue
        try:
            texts[path] = content.decode("utf-8")
        except UnicodeDecodeError:
            continue
    return texts


def _walk(
    operations: Sequence[SourcePatchOperation],
    sources: Mapping[str, str],
) -> tuple[list[PatchProblem], dict[str, bytes], set[str], bool]:
    """Apply the operations in order; return problems, final texts, failed paths, completion."""
    problems: list[PatchProblem] = []
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "LC_ALL": "C",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    current: dict[str, bytes] = {}
    parsed_before: dict[str, bool] = {}
    unusable: set[str] = set()
    try:
        for index, operation in enumerate(operations):
            path = operation.relative_path
            if path not in sources or path in unusable:
                continue
            if path not in current:
                current[path] = sources[path].encode("utf-8")
                parsed_before[path] = path.endswith(".py") and _parses(current[path], path)[0]
            text = current[path]
            if operation.expected_sha256 and hashlib.sha256(text).hexdigest() != operation.expected_sha256:
                problems.append(PatchProblem(
                    index, "expected_sha256 is not the SHA-256 of the file text this change "
                    "applies to (the supplied file, after any earlier change to it)"))
                unusable.add(path)
                continue
            diff = operation.unified_diff
            try:
                paths = _diff_paths(diff)
            except (RecipeCompilationError, ValueError):
                paths = ()
            if not paths or any(item != path for item in paths):
                problems.append(PatchProblem(
                    index, "the diff headers must name exactly the file given in relative_path"))
                unusable.add(path)
                continue
            if _STRUCTURAL.search(diff) or len(_SECTION.findall(diff)) > 1:
                problems.append(PatchProblem(
                    index, "the diff must only change the content of the file given in "
                    "relative_path: no new-file, delete, rename, copy, link or mode sections, "
                    "and one file per source change"))
                unusable.add(path)
                continue
            patched, reason = _apply(text, operation, environment)
            if patched is None:
                if reason is not None:
                    problems.append(PatchProblem(index, reason))
                unusable.add(path)
                continue
            if parsed_before[path]:
                valid, line = _parses(patched, path)
                if not valid:
                    where = f" (line {line})" if line else ""
                    problems.append(PatchProblem(
                        index, f"the patched file is no longer valid Python{where}"))
                    unusable.add(path)
                    continue
            current[path] = patched
    except Exception:  # noqa: BLE001 - a broken check must never fail the research call
        return problems, current, unusable, False
    return problems, current, unusable, True


__all__ = [
    "PatchCheckUnavailable",
    "PatchProblem",
    "patched_source_texts",
    "source_patch_problems",
]
