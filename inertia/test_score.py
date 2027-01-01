"""Synthetic contest with a known win margin and deliberately corrupted logs."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from inertia.contest import METHODS, SIZE, TARGETS, contest, switches
from inertia.run import save
from inertia.score import result, selections, verify


def episode(score, measure=False, change=False):
    entry = dict(score=score, steps=1000)
    if measure:
        keys = ["10", "50", "100", "200", "400", "last"]
        if change:
            keys.append("-1")
        entry["estimates"] = {k: [1.0, 0.05, 3] for k in keys}
    return entry


def synthetic(measured, change=False):
    rows = {m: episode(value) for m, value in zip(METHODS, (3000, 4000, 6000), strict=True)}
    if measured:
        rows["adaptive"] = episode(6000, True, change)
        rows["fixed"] = episode(5000)
    return rows


class AuditTests(unittest.TestCase):
    def test_full_contest_and_corruption(self):
        key = 291
        log, _, _ = contest(
            key, lambda cases: [synthetic(c.family == "traction" and c.trial < 4) for c in cases]
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch("inertia.score.read_key", return_value=key),
        ):
            root = Path(temp)
            raw = root / "search.jsonl"
            save(raw, (dict(case=asdict(c), rows=r) for c, r in log.items()))
            save(
                root / "reference.jsonl",
                (dict(case=asdict(c), previous=episode(5000)) for c in log if c.trial < 4),
            )
            save(
                root / "changes.jsonl",
                (dict(setting=s, rows=synthetic(True, True)) for s in switches(key)),
            )
            checked = verify(root)
            report = result(*checked)
            self.assertTrue(report["passed"])
            self.assertEqual(report["distinct_selected"], SIZE)
            self.assertEqual(report["rollouts"], 3 * 8 * SIZE + 4 * SIZE + 4 * 48 + 4 * 96)
            for name in TARGETS:
                for k, expected in (("raw", 3000), ("threshold", 2000)):
                    for stat in ("mean", "low", "high"):
                        self.assertAlmostEqual(report["paired"][name][k][stat], expected)
            rows = list(selections(*checked[:3]))
            self.assertEqual(len(rows), len(TARGETS) * SIZE)
            self.assertTrue(all(s["chosen"] == s["search_lines"][0] for s in rows))
            json.dumps(report, allow_nan=False)
            lines = raw.read_text().splitlines()
            for field in ("seed", "trial"):
                bad = json.loads(lines[0])
                bad["case"][field] += 1
                raw.write_text("\n".join([json.dumps(bad), *lines[1:]]))
                with self.assertRaisesRegex(ValueError, "case mismatch"):
                    verify(root)
            invalid = json.loads(lines[0])
            invalid["rows"]["adaptive"]["score"] = float("inf")
            raw.write_text("\n".join([json.dumps(invalid), *lines[1:]]))
            with self.assertRaisesRegex(ValueError, "bad reward"):
                verify(root)
            raw.write_text("\n".join(lines + [lines[0]]))
            with self.assertRaisesRegex(ValueError, "extra search"):
                verify(root)
