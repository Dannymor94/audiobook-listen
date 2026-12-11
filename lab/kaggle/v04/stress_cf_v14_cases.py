"""V14: isolated ICL vs x-vector-only mode with identical synthetic reference."""
from stress_cf_v13_cases import CASES as V13
CASES=tuple((group+"-"+mode,text,expected,stress,seed) for group,(_,text,expected,stress,seed) in (("piekar",V13[0]),("squirrels",V13[3])) for mode in ("icl","xvec"))
def validate():
    assert len(CASES)==len({r[0] for r in CASES})==4
    for name,text,expected,stress,seed in CASES:
        assert name in {"piekar-icl","piekar-xvec","squirrels-icl","squirrels-xvec"}
        assert text.replace("\u0301","")==expected and stress in text and seed==137
    for i in (0,2):
        assert CASES[i][1:]==CASES[i+1][1:]
if __name__=="__main__":validate();print("V14_CASES_PASS",len(CASES))
