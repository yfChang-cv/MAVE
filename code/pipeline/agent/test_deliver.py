#!/usr/bin/env python3
"""Unit tests for last_good_step / step_is_deliverable (no Blender)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run import last_good_step, step_is_deliverable  # noqa: E402


class TestLastGoodStep(unittest.TestCase):
    def test_applied_marker_without_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step_0.blend").write_bytes(b"x")
            (work / "step_1.blend").write_bytes(b"x")
            (work / "step_1.applied").write_text("ok\n")
            (work / "look_1").mkdir()
            self.assertTrue(step_is_deliverable(work, 1))
            self.assertEqual(last_good_step(work).name, "step_1.blend")

    def test_report_line_without_applied_still_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step_0.blend").write_bytes(b"x")
            (work / "step_1.blend").write_bytes(b"x")
            (work / "look_1").mkdir()
            (work / "step_1_report.txt").write_text("step 1: 3 shapes, +3 added\n")
            self.assertTrue(step_is_deliverable(work, 1))
            self.assertEqual(last_good_step(work).name, "step_1.blend")

    def test_objects_json_without_applied_still_ok(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step_0.blend").write_bytes(b"x")
            (work / "step_1.blend").write_bytes(b"x")
            look = work / "look_1"
            look.mkdir()
            (look / "objects.json").write_text('{"objects":[]}\n')
            self.assertTrue(step_is_deliverable(work, 1))
            self.assertEqual(last_good_step(work).name, "step_1.blend")

    def test_orphan_blend_falls_back_to_step0(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step_0.blend").write_bytes(b"x")
            (work / "step_1.blend").write_bytes(b"x")
            (work / "look_1").mkdir()
            self.assertFalse(step_is_deliverable(work, 1))
            self.assertEqual(last_good_step(work).name, "step_0.blend")

    def test_prefers_higher_step(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            work = Path(td)
            (work / "step_0.blend").write_bytes(b"x")
            for n in (1, 2):
                (work / f"step_{n}.blend").write_bytes(b"x")
                (work / f"step_{n}.applied").write_text("ok\n")
                (work / f"look_{n}").mkdir()
            self.assertEqual(last_good_step(work).name, "step_2.blend")


if __name__ == "__main__":
    unittest.main()
