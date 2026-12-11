"""Regression for case-insensitive exact-word target validation."""
import re,unittest
from stress_cf_v15_cases import CASES,validate
class Cases(unittest.TestCase):
    def test_matrix(self):validate()
    def test_capitalized(self):
        for name in ("h05","h06","n04"):
            _,text,expected,target,_=next(x for x in CASES if x[0]==name)
            self.assertNotIn(target,text)
            self.assertIn(target.lower(),re.findall(r"[а-яё\u0301]+",text.lower()))
            self.assertEqual(re.findall(r"[а-яё]+",expected.lower()).count(target.lower().replace("\u0301","")),1)
    def test_sentence_final(self):
        for name in ("h01","h02","h03","h04","h07","n03"):
            _,_,expected,target,_=next(x for x in CASES if x[0]==name)
            self.assertIn(target.lower().replace("\u0301",""),re.findall(r"[а-яё]+",expected.lower()))
if __name__=="__main__":unittest.main()
