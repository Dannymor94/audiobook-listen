"""Frozen public experiment: six meanings, matched treatments, two seeds on zamok."""
CARRIER="Вот что важно понять. "
ITEMS=(
    ("castle","На холме стоял замок.","замок","зАмок","за́мок"),
    ("lock","На двери висел замок.","замок","замОк","замо́к"),
    ("flour","На столе лежала мука.","мука","мукА","мука́"),
    ("torment","Ожидание было как мука.","мука","мУка","му́ка"),
    ("instrument","В соборе звучал орган.","орган","оргАн","орга́н"),
    ("body","Сердце это важный орган.","орган","Орган","о́рган"),
)
CASES=tuple((f"{meaning}-{variant}-{seed}",CARRIER+phrase.replace(word,form),
             CARRIER+phrase,stress,seed)
            for meaning,phrase,word,marked,stress in ITEMS
            for seed in ((42,73) if meaning in ("castle","lock") else (42,))
            for variant,form in (("plain",word),("uppercase",marked)))
