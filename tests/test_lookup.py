import unittest

from core1 import lookup as lu
from core1.version_store import Store
from tests.test_version_store import A, D, P1, P2, P3


def project():
    return Store([dict(timestamp=d, content=c) for d, c in zip(D, (A, P1, P2, P3))], True)


class TestLookup(unittest.TestCase):
    def test_functions(self):
        k = lu.Look(project()); self.assertEqual(k.back(2), 1); self.assertEqual(k.find(r"y = \d"), [(0, 2)]); self.assertEqual(k.values(r"y = (\d)"), [("2", 0, 0), ("5", 1, 2)])
        self.assertEqual(k.timeline(r"y = (\d)", "a.py"), [(0, ["2"]), (1, ["5"]), (3, [])]); self.assertEqual((k.added("n.md"), k.deleted("a.py"), k.added("c.txt"), k.deleted("b.txt")), (2, 3, 2, 2))
        self.assertEqual(k.changes(1), "==== a.py\n-y = 2\n+y = 5"); self.assertEqual(k.days(0, 3), 3); self.assertEqual(k.grep("y", 1), "a.py:2: y = 5"); self.assertIn("N", k.names())

    def test_programs(self):
        space = {"__builtins__": lu.SAFE, **lu.Look(project()).names()}
        self.assertEqual(lu.step(space, "import re\nx = first('y = 5')\nprint(x)"), "1"); self.assertEqual(lu.step(space, "x + 1"), "2")
        for bad in ("open('/etc/passwd')", "import os", "().__class__", "__import__('os')", "from datetime import sys", "datetime.sys", "eval('1')", "getattr(re, 'x')"):
            self.assertRegex(lu.step(space, bad), "Error", bad)
        self.assertRegex(lu.step(space, "while True: pass", 1), "Timeout"); self.assertLessEqual(len(lu.step(space, "print('a' * 99999)")), lu.SHOWN + 100)

    def test_desk(self):
        d = lu.Desk(project()); self.assertEqual(d.run("z = N"), "(nothing printed)"); self.assertEqual(d.run("print(z)"), "4"); d.run("text = text(0, 'a.py')"); self.assertIn("x = 1", d.run("print(text(0, 'a.py'))"))
        self.assertEqual(d.run("if N:\n    import re\n    print(re.escape('a'))"), "a"); d.close(); self.assertRegex(d.run("1"), "did not end")

    def test_replies(self):
        self.assertEqual(lu.program("I look.\n```python\nprint(1)\n```\nmore"), "print(1)"); self.assertIsNone(lu.program("ANSWER: 3")); self.assertEqual(lu.answer("so\n**ANSWER:** `The Hawthorns`"), "The Hawthorns")
        self.assertEqual(lu.plain("The Hawthorns, since 1900."), "hawthorns since 1900"); self.assertIn("versions", lu.ask(project(), "q?", "e", 6))


if __name__ == "__main__":
    unittest.main()
