# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trusted deterministic line-record fold partitioner for the tiny fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _fingerprint(members):
    encoded = json.dumps(
        sorted(members), separators=(",", ":"), allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _confined(path, root):
    resolved = Path(path).resolve()
    resolved.relative_to(root.resolve())
    return resolved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    request = json.loads(Path(args.request).read_text(encoding="utf-8"))
    output = Path(args.output).resolve()
    if request.get("version") != 1:
        raise ValueError("unsupported fold request")
    fold = int(request["fold_index"])
    count = int(request["fold_count"])
    seed = int(request["fold_seed"])
    if count < 2 or not 0 <= fold < count:
        raise ValueError("invalid fold assignment")

    source_members = []
    training_members = []
    confirmation_members = []
    for artifact in request["artifacts"]:
        if artifact["kind"] != "file":
            raise ValueError("line fixture partitioner supports file artifacts only")
        source = Path(artifact["source_path"])
        lines = source.read_text(encoding="utf-8").splitlines()
        indexed = []
        for row_index, line in enumerate(lines):
            identity = hashlib.sha256(
                json.dumps(
                    {
                        "artifact_index": artifact["index"],
                        "source_index": row_index,
                        "line": line,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ).encode("utf-8")
            ).hexdigest()
            source_members.append(identity)
            indexed.append((row_index, line, identity))
        ordered = sorted(
            indexed,
            key=lambda item: hashlib.sha256(
                f"{seed}:{artifact['index']}:{item[0]}:{item[1]}".encode("utf-8")
            ).hexdigest(),
        )
        selected = [item for position, item in enumerate(ordered) if position % count == fold]
        complement = [item for position, item in enumerate(ordered) if position % count != fold]
        training_members.extend(item[2] for item in complement)
        confirmation_members.extend(item[2] for item in selected)
        for role, values in (("training", complement), ("confirmation", selected)):
            destination = _confined(artifact[f"{role}_output"], output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(
                "".join(f"{item[1]}\n" for item in values), encoding="utf-8"
            )

    if not training_members or not confirmation_members:
        raise ValueError("generated fold views must both be non-empty")
    manifest = {
        "version": 1,
        "request_identity": request["request_identity"],
        "membership_algorithm": "sha256_canonical_line_member_ids_v1",
        "source_membership_fingerprint": _fingerprint(source_members),
        "source_count": len(source_members),
        "training_membership_fingerprint": _fingerprint(training_members),
        "training_count": len(training_members),
        "confirmation_membership_fingerprint": _fingerprint(confirmation_members),
        "confirmation_count": len(confirmation_members),
    }
    (output / "partition_manifest.json").write_text(
        json.dumps(manifest, sort_keys=True, allow_nan=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
