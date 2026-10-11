import unittest
from fractions import Fraction
from core1.validation014 import cases
from core1.data import probes

class Validation014Tests(unittest.TestCase):
    def test_frozen_oracles(self):
        rows=cases()
        self.assertEqual(len(rows),12)
        self.assertEqual([r['expected'] for r in rows], ['12/35','4/7','9/64','5/36','5/16','1/2','2/5','5/13','1/2','2/9','20/27','16/27'])
        self.assertEqual(len({r['id'] for r in rows}),12)
        self.assertFalse({r['family'] for r in rows}&{r['family'] for r in probes()})
        for r in rows:
            self.assertEqual(r['split'],'validation')
            self.assertIn('human_review_pending',r['review_status'])
            self.assertTrue(0<=Fraction(r['expected'])<=1)
            self.assertEqual(sum(x['family']==r['family'] for x in rows),2)
        self.assertEqual(rows,cases())
