import unittest

from core1.version_store import GAP, Store, patches, put

A = "==== file: a.py ====\nx = 1\ny = 2\nz = 3\n\n==== file: b.txt ====\nhello\n"
P1 = "diff --git a/a.py b/a.py\n--- a/a.py\n+++ b/a.py\n@@ -1,3 +1,3 @@\n x = 1\n-y = 2\n+y = 5\n z = 3\n"
P2 = "diff --git a/b.txt b/c.txt\nsimilarity index 100%\nrename from b.txt\nrename to c.txt\ndiff --git a/n.md b/n.md\nnew file mode 100644\n--- /dev/null\n+++ b/n.md\n@@ -0,0 +1,2 @@\n+# T\n+one\n[... patch truncated; full size 99 bytes ...]\n"
P3 = "diff --git a/a.py b/a.py\ndeleted file mode 100644\n--- a/a.py\n+++ /dev/null\n@@ -1,3 +0,0 @@\n-x = 1\n-y = 5\n-z = 3\n"
D = [f"2020-01-0{i}T00:00:00Z" for i in range(1, 5)]


class TestStore(unittest.TestCase):
    def test_versions(self):
        s = Store([dict(timestamp=d, content=c) for d, c in zip(D, (A, P1, P2, P3))], True)
        self.assertEqual(s.versions[0]["a.py"], ("x = 1", "y = 2", "z = 3")); self.assertEqual(s.versions[1]["a.py"], ("x = 1", "y = 5", "z = 3")); self.assertEqual(s.versions[1]["b.txt"], ("hello",))
        self.assertEqual(sorted(s.versions[2]), ["a.py", "c.txt", "n.md"]); self.assertEqual(s.versions[2]["n.md"], ("# T", "one")); self.assertEqual(sorted(s.versions[3]), ["c.txt", "n.md"])
        self.assertEqual(s.touched[3], {"a.py": "deleted"}); self.assertEqual(s.touched[2]["c.txt"], "renamed from b.txt")

    def test_gaps(self):
        self.assertEqual(put(("a", GAP), [(50, ["k", "old"], ["k", "new"])]), ("a", GAP, GAP, "k", "new"))
        self.assertEqual(put(("a", "k", "b"), [(9, ["k", "old"], ["k", "new"])]), ("a", "k", "new", "b"))
        self.assertEqual(put(("a", "b", "a", "b"), [(3, ["a"], ["c"])]), ("a", "b", "c", "b"))

    def test_plain_text(self):
        s = Store([dict(timestamp=d, content=c) for d, c in zip(D, ("one\ntwo", "one\nthree"))], False)
        self.assertEqual([v["article"] for v in s.versions], [("one", "two"), ("one", "three")])

    def test_paths(self):
        self.assertEqual(patches("diff --git a/x b/y.md b/x b/y.md\n")[0]["new"], "x b/y.md")


if __name__ == "__main__":
    unittest.main()
