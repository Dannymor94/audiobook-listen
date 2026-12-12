"""Structural verification of uniform target-only comparison, never rendering."""
import json,re,unittest
from pathlib import Path
from validate_context_matrix import load,validate,plain
from validate_oracle_review import read_review,verify
ROOT=Path(__file__).parent
V="аеёиоуыэюя"
def normalized():
    return json.loads((ROOT/"context-target-only-v1.json").read_text(encoding="utf-8"))
def check(m,review,n):
    verify(m,review)
    assert n["status"]=="RESEARCH_DRAFT" and n["render_authorized"] is False
    assert n["strict_scoring_authorized"] is False and n["seeds"]==m["seeds"]
    assert len(n["rows"])==100
    statuses={r["id"]:r["status"] for r in review["rows"]}
    for a,b in zip(m["rows"],n["rows"]):
        assert a["id"]==b["id"] and a["text"]==b["plain"]==plain(b["target_only"])
        assert b["target"]==a["target"] and b["oracle_status"]==statuses[a["id"]]
        assert b["strict_scoring_authorized"] is False
        words=re.findall(r"[а-яё\u0301]+",b["target_only"].lower())
        assert words.count(b["target"].lower())==1
        assert b["target_only"].count("\u0301")==b["target"].count("\u0301")
        vowels=expected=0
        for i,c in enumerate(b["target"]):
            if c in V:
                vowels+=1
                if c=="ё" or b["target"][i+1:i+2]=="\u0301":expected=vowels
        assert expected==b["expected_vowel"] and expected>0
    return {"contexts":100,"target_only":100,"render_authorized":False}
class Tests(unittest.TestCase):
    def test_exact(self):check(load(),read_review(),normalized())
    def test_wrong_expected(self):
        n=normalized();n["rows"][0]["expected_vowel"]=9
        with self.assertRaises(AssertionError):check(load(),read_review(),n)
    def test_extra_mark(self):
        n=normalized();n["rows"][0]["target_only"]=n["rows"][0]["target_only"].replace("столе","столе́")
        with self.assertRaises(AssertionError):check(load(),read_review(),n)
if __name__=="__main__":
    print("TARGET_ONLY_CONTRACT",json.dumps(check(load(),read_review(),normalized())))
    unittest.main()
