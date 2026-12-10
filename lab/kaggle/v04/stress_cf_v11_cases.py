"""V11 novel project contexts + only the two V10 lexical disagreements.
Public synthetic data, not independent evidence about the model training corpus.
"""
import re
from stress_cf_cases import CASES as V10
NEW=(
("Географический атлас лежал на столе.","атлас","а́тлас"),
("Она выбрала голубой атлас для платья.","атлас","атла́с"),
("Я плачу за билет наличными.","плачу","плачу́"),
("Я плачу от радости при встрече.","плачу","пла́чу"),
("Глубокая пропасть скрывалась в тумане.","пропасть","про́пасть"),
("Следы могли пропасть после дождя.","пропасть","пропа́сть"),
("Деревянные полки заполнили книгами.","полки","по́лки"),
("Пехотные полки вернулись в лагерь.","полки","полки́"),
("Рыжие белки прыгали по веткам.","белки","бе́лки"),
("Пищевые белки необходимы организму.","белки","белки́"),
("За квартал построили два дома.","квартал","кварта́л"),
("Мы решили облегчить эту задачу.","облегчить","облегчи́ть"),
)
CASES=tuple((f"v11-{i:02}",text.replace(word,marked,1),text,marked,42)
            for i,(text,word,marked) in enumerate(NEW,1)) + tuple(
            (f"repair-{i:02}-73",V10[i-1][1],V10[i-1][2],V10[i-1][3],73) for i in (3,6))
def validate():
    assert len(CASES)==len({r[0] for r in CASES})==14
    assert len({r[2] for r in CASES})==14
    assert not ({r[2] for r in CASES[:12]} & {r[2] for r in V10})
    for name,text,expected,stress,seed in CASES:
        assert re.fullmatch(r"(?:v11-[0-9]{2}|repair-(?:03|06)-73)",name)
        assert text.count("\u0301")==1 and text.replace("\u0301","")==expected
        assert stress in text and stress.count("\u0301")==1
        assert seed==(73 if name.startswith("repair-") else 42)
if __name__=="__main__":validate();print("V11_CASES_PASS",len(CASES))
