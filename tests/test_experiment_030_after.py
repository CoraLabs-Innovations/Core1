import argparse
import json
import tempfile
import unittest
from pathlib import Path

from core1 import experiment_030 as x3, experiment_030_after as after


class JoinTest(unittest.TestCase):
    def test_messages_without_a_saying_take_the_verdict_of_the_pair(self):
        old = x3.OUT
        with tempfile.TemporaryDirectory() as d:
            x3.OUT = Path(d)
            try:
                (x3.OUT / "said.json").write_text(json.dumps([dict(history=0, at=1, said=None), dict(history=0, at=2, said="ask")])); (x3.OUT / "pair.json").write_text(json.dumps([dict(history=0, at=1, said="right"), dict(history=0, at=2, said="wrong")]))
                after.join(argparse.Namespace(said="said.json", pair="pair.json", out="both.json"))
                self.assertEqual([r["said"] for r in json.loads((x3.OUT / "both.json").read_text())], ["right", "ask"])
            finally:
                x3.OUT = old


if __name__ == "__main__":
    unittest.main()
