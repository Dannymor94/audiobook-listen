"""V13: bounded repair experiment; exact public sentences."""
import re
from stress_cf_v12_cases import GROUPS
G={name:(old,full) for name,old,full in GROUPS}
def case(name,group,mode,seed):
    old,full=G[group]
    full=full.replace("какую́","каку́ю")
    if mode=="full":text=full
    elif mode=="selective":
        text=old[1].replace("пекаря","пе́каря").replace("деревянная","деревя́нная").replace("приготовленная","пригото́вленная")
    else:raise ValueError(mode)
    return name,text,old[2],old[3],seed
CASES=(
    case("piekar-selective-137","piekar","selective",137),
    case("piekar-full-137","piekar","full",137),
    case("museum-full-137","museum","full",137),
    case("squirrels-full-137","squirrels","full",137),
    case("protein-full-137","protein","full",137),
)
def validate():
    assert len(CASES)==len({r[0] for r in CASES})==5
    for name,text,expected,stress,seed in CASES:
        assert re.fullmatch(r"(piekar|museum|squirrels|protein)-(full|selective)-137",name)
        assert seed==137 and text.replace("\u0301","")==expected and stress in text
        assert "какую́" not in text
        for word in re.findall(r"[А-Яа-яЁё\u0301]+",text):
            assert word.count("\u0301")<=1
            if "\u0301" in word:
                i=word.index("\u0301")
                assert i>0 and word[i-1].lower() in "аеёиоуыэюя"
    assert CASES[0][2:]==CASES[1][2:] and CASES[0][1]!=CASES[1][1]
    assert "каку́ю" in CASES[2][1]
if __name__=="__main__":validate();print("V13_CASES_PASS",len(CASES))
