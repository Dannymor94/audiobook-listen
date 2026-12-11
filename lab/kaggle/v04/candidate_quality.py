"""Research candidate disposition; never production release."""
import unittest
def disposition(lexical,stress,quality,whisper_exact,acoustic_match,impulse_flag):
    if any(v not in (None,"correct","wrong","unclear") for v in (lexical,stress)):raise ValueError("rating")
    if quality not in (None,"accepted","defect","unclear"):raise ValueError("quality")
    if any(type(x) is not bool for x in (whisper_exact,acoustic_match,impulse_flag)):raise ValueError("diagnostic")
    if "wrong" in (lexical,stress) or quality=="defect":return "REJECT_HUMAN_DEFECT"
    if lexical==stress=="correct" and quality=="accepted":return "HUMAN_ACCEPTED_RESEARCH"
    if whisper_exact and acoustic_match and not impulse_flag:return "PRIORITY_HUMAN_REVIEW"
    return "HOLD_UNRESOLVED"
class Tests(unittest.TestCase):
    def test_defect(self):self.assertEqual(disposition("correct","correct","defect",True,True,False),"REJECT_HUMAN_DEFECT")
    def test_machine(self):self.assertEqual(disposition(None,None,None,True,True,False),"PRIORITY_HUMAN_REVIEW")
    def test_no_quality(self):self.assertEqual(disposition("correct","correct",None,True,True,False),"PRIORITY_HUMAN_REVIEW")
    def test_human(self):self.assertEqual(disposition("correct","correct","accepted",False,False,True),"HUMAN_ACCEPTED_RESEARCH")
    def test_unresolved(self):self.assertEqual(disposition(None,None,None,True,True,True),"HOLD_UNRESOLVED")
    def test_wrong(self):self.assertEqual(disposition("correct","wrong","accepted",True,True,False),"REJECT_HUMAN_DEFECT")
    def test_enum(self):
        with self.assertRaises(ValueError):disposition("ok",None,None,True,True,False)
if __name__=="__main__":unittest.main()
