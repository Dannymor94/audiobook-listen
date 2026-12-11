"""Validate structure only; not a dictionary or render authorization."""
import json,re,unittest
from pathlib import Path
V="аеёиоуыэюя"
def tokens(s):return re.findall(r"[а-яё\u0301]+",s.lower())
def plain(s):return s.replace("\u0301","")
def validate(m):
    assert m["status"]=="DRAFT_ORACLE_REVIEW_REQUIRED" and m["seeds"]==[211,307]
    rows=m["rows"]
    assert len(rows)==len({r["id"] for r in rows})==len({r["text"] for r in rows})==100
    assert sum(r["kind"]=="contextual" for r in rows)==60 and sum(r["kind"]=="ordinary" for r in rows)==40
    groups={}
    for r in rows:
        assert r["oracle_status"]=="draft_review_required"
        assert plain(r["marked"])==r["text"] and tokens(r["marked"]).count(r["target"].lower())==1
        assert tokens(r["text"]).count(plain(r["target"]).lower())==1
        for w in tokens(r["marked"]):
            assert w.count("\u0301")<=1
            if "\u0301" in w:
                i=w.index("\u0301")
                assert i>0 and w[i-1] in V
        if r["kind"]=="contextual":groups.setdefault(r["pair"],[]).append(r)
    assert len(groups)==30
    for key,pair in groups.items():
        assert len(pair)==2 and all(plain(r["target"]).lower()==key for r in pair)
        assert pair[0]["target"].lower()!=pair[1]["target"].lower()
    return {"rows":100,"contextual":60,"ordinary":40,"pairs":30,"planned_takes":200,"render_authorized":False}
def load():return json.loads(Path(__file__).with_name("context-candidates-100.json").read_text())
class Tests(unittest.TestCase):
    def test_matrix(self):self.assertEqual(validate(load())["rows"],100)
    def test_duplicate(self):
        m=load();m["rows"][1]=m["rows"][0]
        with self.assertRaises(AssertionError):validate(m)
    def test_no_authorization(self):
        m=load();m["status"]="APPROVED"
        with self.assertRaises(AssertionError):validate(m)
    def test_changed_text(self):
        m=load();m["rows"][0]["text"]+="!"
        with self.assertRaises(AssertionError):validate(m)
if __name__=="__main__":
    print("MATRIX_STRUCTURE",json.dumps(validate(load())))
    unittest.main()
