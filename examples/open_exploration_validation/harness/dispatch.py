# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""List mailbox requests that still need an answering agent.

Usage::

    python dispatch.py RUNS_DIR                 # list requests nobody has been assigned to
    python dispatch.py RUNS_DIR --mark          # list them and mark them as assigned
    python dispatch.py RUNS_DIR --wait SECONDS  # block until one appears (or time runs out)
    python dispatch.py RUNS_DIR --status        # one line per run: answered / open / finished

A request is "assigned" once a ``DISPATCHED`` marker exists in its folder; the
operator of a blind validation uses the marker to hand each request to exactly
one fresh answering agent.
"""

import argparse
import json
from pathlib import Path
import time

MARKER = "DISPATCHED"


def open_requests(runs: Path):
    for mailbox in sorted(runs.glob("*/mailbox")):
        for folder in sorted(item for item in mailbox.iterdir() if item.is_dir()):
            if not (folder / "request.json").is_file() or (folder / "submitted.json").exists():
                continue
            request = json.loads((folder / "request.json").read_text(encoding="utf-8"))
            yield mailbox.parent.name, folder, request


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path)
    parser.add_argument("--mark", action="store_true")
    parser.add_argument("--wait", type=float, default=0.0)
    parser.add_argument("--status", action="store_true")
    arguments = parser.parse_args()
    if arguments.status:
        for mailbox in sorted(arguments.runs.glob("*/mailbox")):
            folders = [item for item in mailbox.iterdir() if item.is_dir()]
            answered = sum((item / "submitted.json").exists() for item in folders)
            finished = (mailbox.parent / "summary.json").exists()
            print(f"{mailbox.parent.name}: {answered} answered, {len(folders) - answered} open"
                  + (", finished" if finished else ""))
        return 0
    deadline = time.monotonic() + arguments.wait
    while True:
        found = [(run, folder, request) for run, folder, request in open_requests(arguments.runs)
                 if not (folder / MARKER).exists()]
        if found or time.monotonic() >= deadline:
            break
        time.sleep(2.0)
    for run, folder, request in found:
        print(json.dumps({
            "run": run, "folder": str(folder), "role": request["role"],
            "generation": request["generation_number"], "retry_of": request.get("retry_of"),
            "rejected_because": request.get("previous_answer_rejected_because"),
        }))
        if arguments.mark:
            (folder / MARKER).write_text("assigned\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
