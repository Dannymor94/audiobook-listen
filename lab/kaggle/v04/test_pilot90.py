import unittest
from pilot90_cases import CASES,ITEMS
from pilot90_select import choose
class PilotTests(unittest.TestCase):
    def test_matrix(self):
        self.assertEqual(len(CASES),20)
        self.assertEqual(len({r[0] for r in CASES}),20)
        for text,word,marked,stress in ITEMS:
            self.assertEqual(text.count(word),1)
            self.assertTrue(90<=len(text)<=180)
        for a,b in zip(CASES[::2],CASES[1::2]):
            self.assertEqual(a[2:],b[2:]);self.assertEqual(a[1].lower(),b[1].lower())
            self.assertNotEqual(a[1],b[1])
    def test_rank_and_never_hide_failure(self):
        rows=[{"id":n,"input":t,"expected":e,"expected_stress":s,"cer":.1,"wer":.2,"exact_match":False} for n,t,e,s,_ in CASES]
        rows[1].update(cer=0,wer=0,exact_match=True)
        selected=choose(rows)
        self.assertEqual(len(selected),10);self.assertEqual(selected[0]["id"],"01-uppercase")
        self.assertFalse(selected[1]["exact_match"]);self.assertEqual(selected[1]["id"],"02-plain")
        with self.assertRaises(ValueError):choose(rows[:-1])
