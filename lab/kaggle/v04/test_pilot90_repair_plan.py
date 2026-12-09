import unittest,copy
from pilot90_cases import CASES
from lexical_qc import compare
from pilot90_select import choose
from pilot90_repair_plan import plan
def fixture():
    rows=[]
    for name,text,expected,stress,seed in CASES:
        hyp="" if name.startswith("02-") else expected
        rows.append({"id":name,"input":text,"expected":expected,"expected_stress":stress,"seed":seed,
                     "transcript":hyp,"audio_sha256":"a"*64,"stress_status":"HUMAN_REVIEW_REQUIRED",**compare(expected,hyp)})
    selected=choose(rows)
    report={"scope":"public_fixture","stress_verified":False,"results":rows}
    selection={"scope":"public_fixture","stress_verified":False,"release_ready":False,"chunk_count":10,
               "selected_exact":9,"review_required":1,"index":[{"chunk":i,"selected":r["id"],"source_sha256":r["audio_sha256"],
               "expected":r["expected"],"transcript":r["transcript"],"cer":r["cer"],"wer":r["wer"],
               "stress_status":"HUMAN_REVIEW_REQUIRED"} for i,r in enumerate(selected,1)]}
    return report,selection
class RepairPlanTests(unittest.TestCase):
    def test_only_failed_pair(self):
        r,s=fixture();p=plan(r,s)
        self.assertEqual(len(p["preserved"]),9);self.assertEqual(p["max_new_takes"],2)
        self.assertEqual([x["id"] for x in p["repairs"][0]["attempts"]],["02-plain-73","02-uppercase-73"])
        self.assertFalse(p["execution_enabled"]);self.assertFalse(p["stress_verified"])
    def test_forged_metrics_rejected(self):
        r,s=fixture();r["results"][0]["transcript"]=""
        with self.assertRaises(ValueError):plan(r,s)
    def test_wrong_selection_rejected(self):
        r,s=fixture();s["index"][0]["source_sha256"]="b"*64
        with self.assertRaises(ValueError):plan(r,s)
    def test_incomplete_report_rejected(self):
        r,s=fixture();r["results"].pop()
        with self.assertRaises(ValueError):plan(r,s)
