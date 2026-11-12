# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No file under the package or tests/ imports another gear's package than its own."""
import ast
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy", "khai_automl")
OWN = "khai_automl"


def _imports(source):
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            yield node.module


class NoCrossGearImportsTests(unittest.TestCase):
    def test_no_file_imports_another_gears_package(self):
        offenders = []
        for path in sorted(ROOT.rglob("*.py")):
            rel = path.relative_to(ROOT)
            if rel.parts[0] in ("build", "dist"):
                continue
            for name in _imports(path):
                for gear in GEARS:
                    if gear != OWN and (name == gear or name.startswith(gear + ".")):
                        offenders.append(f"{rel}: {name}")
        self.assertEqual(offenders, [])

    def test_the_gears_own_code_stays_inside_its_contract(self):
        """``gear/`` imports only ``khai.core.cv`` and ``khai.harness.cv`` (and the stdlib): no
        other gear package, no GPU or numeric library."""
        heavy = ("numpy", "torch", "PIL", "scipy", "cv2", "wandb", "onnx")
        offenders = []
        for path in sorted((ROOT / "gear").rglob("*.py")):
            for name in _imports(path):
                root = name.split(".")[0]
                if root in heavy or any(
                    name == gear or name.startswith(gear + ".") for gear in GEARS if gear != OWN
                ):
                    offenders.append(f"{path.relative_to(ROOT)}: {name}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
