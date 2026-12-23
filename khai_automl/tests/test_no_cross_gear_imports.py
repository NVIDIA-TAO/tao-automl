# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a file of this package may import: never ``khai.harness`` and never another gear's
package, anywhere (tests included); under ``gear/`` only the standard library, ``khai.core`` and
this package's own ``gear`` — so never ``khai.op`` and never a numeric library either.
"""
import ast
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OWN = "khai_automl"
OTHER_GEARS = ("khai_data_services", "khai_pytorch", "khai_deploy")
FORBIDDEN = ("khai.harness", *OTHER_GEARS)
GEAR_MAY_IMPORT = ("khai.core", f"{OWN}.gear")
NOT_SOURCE = ("build", "dist", ".venv", "venv")


def _imports(source):
    """Every module ``source`` imports, relative imports as ``.module``."""
    for node in ast.walk(ast.parse(source.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            yield "." * node.level + (node.module or "")


def _within(name, packages):
    """Whether module ``name`` is one of ``packages`` or inside one."""
    return any(name == package or name.startswith(package + ".") for package in packages)


def _sources(folder):
    """The Python files under ``folder``, build output and virtual environments left out."""
    for path in sorted(folder.rglob("*.py")):
        if path.relative_to(ROOT).parts[0] not in NOT_SOURCE:
            yield path


class ImportRuleTests(unittest.TestCase):
    def test_no_file_imports_the_harness_or_another_gears_package(self):
        offenders = [
            f"{path.relative_to(ROOT)}: {name}"
            for path in _sources(ROOT)
            for name in _imports(path)
            if _within(name, FORBIDDEN)
        ]
        self.assertEqual(offenders, [])

    def test_the_gears_rules_import_the_standard_library_khai_core_and_their_own_package(self):
        offenders = [
            f"{path.relative_to(ROOT)}: {name}"
            for path in _sources(ROOT / "gear")
            for name in _imports(path)
            if name.split(".")[0] not in sys.stdlib_module_names and not _within(name, GEAR_MAY_IMPORT)
        ]
        self.assertEqual(offenders, [])

    def test_the_rule_reads_the_files_it_guards(self):
        """The check is not vacuous: it sees the rules' files and tells a forbidden import."""
        guarded = {path.relative_to(ROOT).as_posix() for path in _sources(ROOT / "gear")}
        self.assertLessEqual(
            {"gear/decisions/propose.py", "gear/decisions/bayesian.py", "gear/decisions/sampler.py",
             "gear/decisions/layout.py"},
            guarded,
        )
        self.assertTrue(_within("khai.harness.cv.runner", FORBIDDEN))
        self.assertTrue(_within("khai_pytorch", FORBIDDEN))
        self.assertFalse(_within("khai.harnessed", FORBIDDEN))
        self.assertFalse(_within("khai.op.decisions", GEAR_MAY_IMPORT))
        self.assertFalse(_within("numpy", GEAR_MAY_IMPORT))


if __name__ == "__main__":
    unittest.main()
