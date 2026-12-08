# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline trusted resolver used only by dependency-integration tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import sys
from pathlib import Path

PACKAGE_CONTENT = "VALUE = 0.037\nIDENTITY = 'isolated-recipe-environment'\n"


def canonical_hash(value) -> str:
    """Return a stable SHA-256 digest for JSON-compatible data."""
    encoded = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_hash(path: Path) -> tuple[str, int]:
    """Return a file digest and size."""
    value = path.read_bytes()
    return hashlib.sha256(value).hexdigest(), len(value)


def tree_identity(root: Path) -> tuple[str, int]:
    """Return a canonical digest and size for a directory tree."""
    entries = []
    size_bytes = 0
    for directory, directory_names, file_names in os.walk(root, topdown=True):
        current = Path(directory)
        directory_names.sort()
        file_names.sort()
        for name in directory_names:
            entries.append({
                "kind": "directory",
                "relative_path": (current / name).relative_to(root).as_posix(),
            })
        for name in file_names:
            path = current / name
            digest, size = file_hash(path)
            size_bytes += size
            entries.append({
                "kind": "file",
                "relative_path": path.relative_to(root).as_posix(),
                "sha256": digest,
                "size_bytes": size,
                "executable": bool(path.stat().st_mode & stat.S_IXUSR),
            })
    entries.sort(key=lambda item: (item["relative_path"], item["kind"]))
    return canonical_hash(entries), size_bytes


def main() -> int:
    """Materialize the fixture's isolated dependency environment."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--recipe", required=True)
    parser.add_argument("--dependencies", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    bundle = json.loads(Path(args.recipe).read_text(encoding="utf-8"))
    dependencies = json.loads(Path(args.dependencies).read_text(encoding="utf-8"))
    if len(dependencies) != 1 or dependencies[0]["version_constraint"] != "==1.2.3":
        raise SystemExit("fixture resolver received an unexpected dependency intent")

    output = Path(args.output).resolve()
    environment_root = output / "environment"
    package_root = environment_root / "site"
    package_root.mkdir(parents=True, exist_ok=False)
    (package_root / "recipe_only_dependency.py").write_text(
        PACKAGE_CONTENT, encoding="utf-8"
    )
    launcher = environment_root / "bin" / "python"
    launcher.parent.mkdir()
    runtime_python = Path("/usr/bin/python3")
    if not runtime_python.is_file():
        runtime_python = Path(sys.executable)
    shutil.copy2(runtime_python.resolve(), launcher)
    launcher.chmod(0o755)
    launcher_hash, _ = file_hash(launcher)
    artifact_hash, artifact_size = tree_identity(package_root)
    complete_hash, _ = tree_identity(environment_root)
    dependency = dependencies[0]
    manifest = {
        "format_version": 1,
        "recipe_id": bundle["recipe_id"],
        "recipe_content_hash": bundle["content_hash"],
        "dependency_intent_hash": bundle["dependency_identity"],
        "dependencies": [{
            "name": dependency["name"],
            "action": dependency["action"],
            "requested_version_constraint": dependency["version_constraint"],
            "requested_source_location": dependency["source_location"],
            "requested_revision": dependency["revision"],
            "requested_license": dependency["license"],
            "resolved_version": "1.2.3",
            "resolved_source_location": None,
            "resolved_revision": None,
            "resolved_license": dependency["license"],
            "artifacts": [{
                "relative_path": "site",
                "kind": "tree",
                "sha256": artifact_hash,
                "size_bytes": artifact_size,
            }],
            "removed": False,
        }],
        "environment_root": str(environment_root),
        "environment_tree_hash": complete_hash,
        "launcher": {
            "executable": "bin/python",
            "executable_sha256": launcher_hash,
            "mode": "replace",
            "runtime_isolation": "python_no_site",
            "arguments": ["-S"],
            "accepted_argv0": ["python", "python3"],
        },
        "environment": {
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": str(package_root),
        },
        "environment_allowlist": [
            "PYTHONDONTWRITEBYTECODE", "PYTHONNOUSERSITE", "PYTHONPATH",
        ],
        "network_allowed": False,
    }
    manifest["content_hash"] = canonical_hash(manifest)
    (output / "resolved_environment.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
