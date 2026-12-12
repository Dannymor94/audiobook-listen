"""Check provenance overlay, not truth or authorization."""
import json,unittest
from pathlib import Path
from collections import Counter
from validate_context_matrix import validate,load
ROOT=Path(__file__).parent
def read_review():
    return json.loads((ROOT/"context-oracle-review-v1.json").read_text(encoding="utf-8"))
def verify(matrix,review):
    validate(matrix)
    assert review["status"]=="PARTIAL_SOURCE_REVIEW"
    assert review["render_authorized"] is False and review["strict_scoring_authorized"] is False
    rows=review["rows"]
    assert len(rows)==len({r["id"] for r in rows})==100
    indexed={r["id"]:r for r in rows}
    assert set(indexed)=={r["id"] for r in matrix["rows"]}
    assert dict(Counter(r["status"] for r in rows))==review["counts"]
    for row in matrix["rows"]:
        rec=indexed[row["id"]]
        assert rec["current"]=={k:row[k] for k in ("text","marked","target")}
        assert rec["strict_scoring_authorized"] is False
        assert set(rec["sources"])<=set(review["sources"])
        assert bool(rec["sources"])==(rec["status"]!="pending_independent_dictionary")
        if rec["status"]=="variant_hold":
            assert len(set(rec["allowed_targets"]))>=2 and row["target"] in rec["allowed_targets"]
    assert indexed["n23"]["original"]["target"]=="изогну́тый"
    assert indexed["n23"]["current"]["target"]=="изо́гнутый"
    assert indexed["n27"]["original"]["text"]!=indexed["n27"]["current"]["text"]
    assert {r["id"] for r in rows if r["status"]=="variant_hold"}=={"n01","h58","n28","h60"}
    assert not any(r["status"]=="pending_independent_dictionary" for r in rows)
    return review["counts"]
class Tests(unittest.TestCase):
    def test_exact_overlay(self):verify(load(),read_review())
    def test_stale(self):
        r=read_review();r["rows"][0]["current"]["target"]="wrong"
        with self.assertRaises(AssertionError):verify(load(),r)
    def test_no_authorization(self):
        r=read_review();r["strict_scoring_authorized"]=True
        with self.assertRaises(AssertionError):verify(load(),r)
if __name__=="__main__":
    print("ORACLE_REVIEW",json.dumps(verify(load(),read_review())))
    unittest.main()
