"""Verify that published selections, diagnostics and estimates match their sources."""

import json
import unittest

from inertia.run import RESULTS
from inertia.score import broken, result, selections, verify


class RecordsTest(unittest.TestCase):
    def test_reconstruct_every_path(self):
        data = verify()
        with (RESULTS / "selections.jsonl").open() as f:
            for line, expected in zip(f, selections(*data[:3]), strict=True):
                self.assertEqual(json.loads(line), expected)
        self.assertEqual(json.loads((RESULTS / "scores.json").read_text()), result(*data))
        log, _, groups, _, _ = data
        witnesses = {c for picks in groups.values() for c in picks if broken(log[c])}
        cases = list(log)
        found = set()
        with (RESULTS / "failures.jsonl").open() as f:
            for line in f:
                block = json.loads(line)
                c = cases[block["line"] - 1]
                self.assertNotIn(c, found)
                self.assertEqual(c.seed, block["seed"])
                self.assertEqual([k for k, p in groups.items() if c in p], block["targets"])
                for key, value in log[c]["adaptive"].items():
                    self.assertEqual(block["rows"]["original"][key], value)
                found.add(c)
        self.assertEqual(found, witnesses)
