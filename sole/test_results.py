import json
import unittest

from sole.score import result, verify
from sole.study import RESULTS


class Analysis(unittest.TestCase):
    def test_checks(self):
        data = verify()
        self.assertEqual(result(data), json.loads((RESULTS / "summary.json").read_text()))
