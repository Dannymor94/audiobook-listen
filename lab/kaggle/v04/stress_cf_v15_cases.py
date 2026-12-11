"""V15: new project contexts, frozen before synthesis; not proven training holdout."""
import re
from stress_cf_v11_cases import CASES as V11
from pilot90_cases import ITEMS
ITEMS_NEW=(
("h01","На столе́ лежа́ли две кру́жки.","кру́жки"),
("h02","Де́ти посеща́ют кружки́.","кружки́"),
("h03","В саду́ цвёл и́рис.","и́рис"),
("h04","Она́ купи́ла сли́вочный ири́с.","ири́с"),
("h05","Бро́ня на но́мер сохрани́лась.","бро́ня"),
("h06","Броня́ защити́ла маши́ну.","броня́"),
("h07","Э́та тропа́ у́же доро́ги.","у́же"),
("h08","По́езд уже́ прие́хал.","уже́"),
("n01","Мы реши́ли исче́рпать все возмо́жности.","исче́рпать"),
("n02","Руководи́тель реши́л премирова́ть сотру́дника.","премирова́ть"),
("n03","Э́тот цвет краси́вее.","краси́вее"),
("n04","Нача́вший рабо́ту ма́стер не спеши́л.","нача́вший"),
)
CASES=tuple((name,marked,marked.replace("\u0301",""),target,211) for name,marked,target in ITEMS_NEW)
def validate():
    assert len(CASES)==len({r[0] for r in CASES})==len({r[2] for r in CASES})==12
    assert not ({r[2] for r in CASES}&({r[2] for r in V11}|{r[0] for r in ITEMS}))
    for name,text,expected,stress,seed in CASES:
        assert re.fullmatch(r"h0[1-8]|n0[1-4]",name) and seed==211
        assert text.replace("\u0301","")==expected, (name,"SOURCE_TEXT")
        tokens=re.findall(r"[а-яё\u0301]+",text.lower())
        assert tokens.count(stress.lower())==1, (name,"MARKED_TARGET")
        assert stress.count("\u0301")==1
        plain=re.findall(r"[а-яё]+",expected.lower())
        assert plain.count(stress.lower().replace("\u0301",""))==1, (name,"UNIQUE_TARGET")
        assert all(w.count("\u0301")==1 or sum(c in "аеёиоуыэюя" for c in w)<=1 for w in tokens), (name,"FULL_MARKING")
        for word in re.findall(r"[А-Яа-яЁё\u0301]+",text):
            assert word.count("\u0301")<=1
            if "\u0301" in word:
                i=word.index("\u0301")
                assert i>0 and word[i-1].lower() in "аеёиоуыэюя"
    for i in range(0,8,2):
        a,b=CASES[i][3].lower(),CASES[i+1][3].lower()
        assert a.replace("\u0301","")==b.replace("\u0301","") and a!=b
if __name__=="__main__":validate();print("V15_CASES_PASS",len(CASES))
