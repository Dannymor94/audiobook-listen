import unittest
from expanded_cases import CASES,CARRIER
class ExpandedCases(unittest.TestCase):
    def test_exact_case_count_and_pairs(self):
        self.assertEqual(len(CASES),16)
        self.assertEqual(len({r[0] for r in CASES}),16)
        for a,b in zip(CASES[::2],CASES[1::2]):
            self.assertEqual(a[2:],b[2:])
            self.assertEqual(a[1].lower(),b[1].lower())
            self.assertTrue(a[1].startswith(CARRIER))
            self.assertNotEqual(a[1],b[1])
