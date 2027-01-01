from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from robust.challenge import SEARCH, TEST, tournament
from robust.score import paired, verify


class ScoreTest(unittest.TestCase):
    def test_reconstruction_and_selection(self):
        token = "01" * 16
        rows = []
        def fake(cases):
            result = []
            for c in cases:
                names = SEARCH if c.panel == "search" else TEST
                data = {m: dict(steps=1000, score=5000 if m != "full" else 5000-c.trial)
                        for m in names}
                rows.append(json.dumps(dict(case=asdict(c), rows=data)))
                result.append(data)
            return result
        chosen, fresh = tournament(int(token, 16), fake)
        self.assertTrue(all(c.trial == 7 for c in chosen))
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "robust").mkdir()
            (path / "robust/key.sha256").write_text(sha256(token.encode()).hexdigest())
            (path / "key.txt").write_text(token)
            records = path / "episodes.jsonl"
            records.write_text("\n".join(rows))
            with patch("robust.run.ROOT", path), patch("robust.score.check_files"):
                _, picks, holdout = verify(path)
                self.assertEqual((chosen, fresh), (picks, holdout))
                rows[-1] = rows[-2]
                records.write_text("\n".join(rows))
                with self.assertRaises(ValueError):
                    verify(path)

    def test_fixed_lane_means(self):
        rows = []
        for _ in range(96):
            for delta in (-1000, 10, 1020):
                rows.append({m: {"score": delta if m == "full" else 0} for m in TEST})
        for v in paired(rows).values():
            self.assertEqual((v["lower"], v["upper"], v["se"]), (10., 10., 0.))


if __name__ == "__main__":
    unittest.main()
