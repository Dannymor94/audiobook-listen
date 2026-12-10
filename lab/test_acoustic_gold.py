import json,unittest,copy
from pathlib import Path
from acoustic_gold import verify,score,expected,ROOT
class GoldTests(unittest.TestCase):
    def setUp(self):
        self.g=json.loads((ROOT/"lab/ratings/acoustic-gold-v1.json").read_text())
    def fake(self,kind):
        rows=[]
        for r in self.g["rows"]:
            if r["alignment_scope"]!="full":continue
            n=expected(r["expected_mark"])
            other=1 if n!=1 else 2
            v=None if kind=="abstain" else n if kind=="all_accept" or r["human"]=="correct" else other
            rows.append({"id":r["id"],"sha256":r["sha256"],"observed_vowel":v})
        return {"schema":"acoustic-stress-predictions-v1","scope":"full","rows":rows}
    def test_hashes(self):self.assertEqual(len(verify(self.g)),22)
    def test_perfect(self):
        r=score(self.g,self.fake("perfect"));self.assertTrue(r["diagnostic_pass"]);self.assertFalse(r["production_authorized"])
        self.assertEqual(r["counts"]["true_accept"],7);self.assertEqual(r["counts"]["true_reject"],5)
    def test_false_accepts(self):
        r=score(self.g,self.fake("all_accept"));self.assertFalse(r["diagnostic_pass"]);self.assertEqual(r["counts"]["false_accept"],5)
    def test_abstain(self):
        r=score(self.g,self.fake("abstain"));self.assertFalse(r["diagnostic_pass"]);self.assertEqual(r["coverage"],0)
    def test_hash_mismatch(self):
        p=self.fake("perfect");p["rows"][0]["sha256"]="0"*64
        with self.assertRaises(AssertionError):score(self.g,p)
    def test_duplicate(self):
        p=self.fake("perfect");p["rows"][-1]=p["rows"][0]
        with self.assertRaises(AssertionError):score(self.g,p)
    def test_bad_vowel(self):
        p=self.fake("perfect");p["rows"][0]["observed_vowel"]=True
        with self.assertRaises(AssertionError):score(self.g,p)
if __name__=="__main__":unittest.main()
