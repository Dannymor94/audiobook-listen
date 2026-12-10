"""Same six V08 contextual cases, explicit U+0301, seed42. No private text."""
from pilot90_cases import ITEMS
CASES=tuple((f"{i:02d}-cf-acute",text.replace(word,stress,1),text,stress,42)
            for i,(text,word,marked,stress) in enumerate(ITEMS[:6],1))
def validate():
    assert len(CASES)==6
    for name,text,expected,stress,seed in CASES:
        assert text.count("\u0301")==1 and text.replace("\u0301","")==expected
        assert stress in text and seed==42
if __name__=="__main__":validate();print("CF_CASES_PASS",len(CASES))
