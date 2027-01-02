import json
import unittest

from sole.diagnostic import summarize
from sole.score import result, verify
from sole.study import RESULTS


class Analysis(unittest.TestCase):
    def test_checks(self):
        data = verify()
        self.assertEqual(summarize(data), json.loads((RESULTS / "diagnostic.json").read_text()))
        self.assertEqual(result(data), json.loads((RESULTS / "summary.json").read_text()))
