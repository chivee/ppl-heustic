from dataclasses import asdict
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from direct.attack import METHODS, tournament
from direct.score import verify, paired, alternatives


class ScoreTests(unittest.TestCase):
    def test_selection_uses_existing_trials_only(self):
        # The break at trial 2 outranks the even worse but late loss at trial 5.
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp)
            search = directory / "search.jsonl"
            with search.open("w") as f:
                def log(jobs):
                    rows = []
                    for c in jobs:
                        row = {m: dict(score=5000., steps=1000) for m in METHODS}
                        if c.trial == 2:
                            row["direct"] = dict(score=3500., steps=490)
                        if c.trial == 5:
                            row["direct"] = dict(score=1000., steps=660)
                        print(json.dumps(dict(case=asdict(c), rows=row)), file=f)
                        rows.append(row)
                    return rows
                selected = tournament(888, log)
            with (directory / "previous.jsonl").open("w") as f:
                for c in selected:
                    print(json.dumps(dict(case=asdict(c), v041=dict(score=1., steps=1))), file=f)
            with patch("direct.score.seed", return_value=888):
                rows, picks, _, groups = verify(directory)
                self.assertEqual(selected, picks)
                self.assertTrue(all(c.trial == 2 for c in picks))
                for r in paired(picks, rows).values():
                    self.assertAlmostEqual(r["mean"], -1500)
                    self.assertAlmostEqual(r["low"], -1500)
                    self.assertAlmostEqual(r["high"], -1500)
                alt = alternatives(groups, rows)
                self.assertEqual(alt["largest_regret"]["methods"]["direct"]["mean"], 1000)
                records = search.read_text().splitlines()
                edited = json.loads(records[0])
                edited["case"]["seed"] += 1
                records[0] = json.dumps(edited)
                search.write_text("\n".join(records))
                with self.assertRaises(ValueError):
                    verify(directory)
