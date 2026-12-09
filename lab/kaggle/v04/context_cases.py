"""Frozen public experiment, no author text. Preserve carrier in raw audio."""
CARRIER="Вот что важно понять. "
CASES=tuple((f"{meaning}-{variant}",CARRIER+phrase.replace("замок",form),
             CARRIER+phrase,stress)
            for meaning,phrase,stress,variants in (
                ("castle","На холме стоял замок.","за́мок",(("plain","замок"),("uppercase","зАмок"),("double","заамок"))),
                ("lock","На двери висел замок.","замо́к",(("plain","замок"),("uppercase","замОк"),("double","замоок"))))
            for variant,form in variants)
