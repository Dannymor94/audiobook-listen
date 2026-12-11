"""V12: four high-risk public contexts, paired input encodings, same seed.
Exact original text retained. Full marking is manually curated research input.
"""
import re
from stress_cf_v11_cases import CASES as V11
from stress_cf_cases import CASES as V10
GROUPS=(
("piekar",V10[2],"На ку́хне пе́каря стоя́ла больша́я деревя́нная ми́ска, в кото́рой лежа́ла мука́, пригото́вленная для све́жего хле́ба и небольши́х пра́здничных пирого́в."),
("museum",V10[5],"В небольшо́м за́ле музе́я объясня́ли, почему́ се́рдце явля́ется важне́йшим о́рганом челове́ка и какую́ роль игра́ет регуля́рная физи́ческая акти́вность."),
("squirrels",V11[8],"Ры́жие бе́лки пры́гали по ве́ткам."),
("protein",V11[9],"Пищевы́е белки́ необходи́мы органи́зму."),
)
CASES=tuple((name+"-"+mode,marked,old[2],old[3],101) for name,old,full in GROUPS for mode,marked in (("target",old[1]),("full",full)))
def validate():
    assert len(CASES)==len({r[0] for r in CASES})==8
    for name,text,expected,stress,seed in CASES:
        assert re.fullmatch(r"(piekar|museum|squirrels|protein)-(target|full)",name)
        assert seed==101 and text.replace("\u0301","")==expected and stress in text
        for word in re.findall(r"[А-Яа-яЁё\u0301]+",text):
            assert word.count("\u0301")<=1
            if "\u0301" in word:
                i=word.index("\u0301")
                assert i>0 and word[i-1].lower() in "аеёиоуыэюя"
        assert text.count("\u0301")==1 if name.endswith("-target") else text.count("\u0301")>1
    for i in range(0,len(CASES),2):assert CASES[i][2:]==CASES[i+1][2:] and CASES[i][1]!=CASES[i+1][1]
if __name__=="__main__":validate();print("V12_CASES_PASS",len(CASES))
