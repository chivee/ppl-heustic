import unittest

from response.study import schedule, tape, SEARCH, TEST, ROOT
from response.score import contrasts


class SupplementTest(unittest.TestCase):
    def test_only_gate_changed(self):
        old = (ROOT.parent / "robust/policy.py").read_text()
        new = (ROOT / "policy.py").read_text()
        self.assertEqual(old.replace("self.lag > .70", "self.lag > .50"), new)

    def test_only_delayed_after_warmup(self):
        data = {}
        def fake(jobs):
            for c in jobs:
                names = SEARCH if c.panel == "search" else TEST
                data[c] = {m: dict(steps=500, score=0 if m != "full" else 10+c.trial)
                           for m in names}
            return [data[c] for c in jobs]
        selected, fresh = schedule(1, fake)
        self.assertEqual(len(data), 576)
        self.assertTrue(all(c.trial == 0 for c in selected))
        self.assertTrue(all(not tape(c)[:15].any() for c in data))
        self.assertEqual(len({c.seed for c in selected+fresh}), 240)
        for s in contrasts(fresh, data).values():
            self.assertEqual((s["lo"], s["hi"]), (11.5, 11.5))
