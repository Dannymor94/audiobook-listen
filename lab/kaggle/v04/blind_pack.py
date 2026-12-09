"""Create randomized listening pack, separate answer key, no audio alteration."""
import json,sys,random,shutil,csv
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from expanded_cases import CASES,CARRIER
def main(raw,qc,pack,key):
    report=read_json(qc/"expanded-qc.json");rows={r["id"]:r for r in report["results"]}
    require(len(rows)==len(CASES) and set(rows)=={r[0] for r in CASES},"BLIND_CASE_SET")
    cases=list(CASES);random.Random(74193).shuffle(cases)
    pack.mkdir(exist_ok=False);key.mkdir(exist_ok=False)
    mapping=[]
    with (pack/"answers.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["sample","heard_stressed_syllable","words_correct","naturalness_1_to_5","notes"])
        for i,(name,txt,expected,stress,seed) in enumerate(cases,1):
            label=f"sample-{i:02d}";p=raw/(name+".wav");r=rows[name]
            require(sha(p)==r["audio_sha256"],"BLIND_AUDIO_PIN");verify_wav(p)
            shutil.copyfile(p,pack/(label+".wav"))
            writer.writerow([label,"","","",""])
            mapping.append({"sample":label,"source":name,"expected_text":expected,"expected_stress":stress,
                            "input":txt,"seed":seed,"sha256":sha(p),"target_metrics":r["target_metrics"]})
    (pack/"README.txt").write_text("Прослушайте WAV в порядке номеров. Для каждого запишите фактическое ударение (первый/второй слог), наличие искажений слов, естественность от 1 до 5. Не открывайте ключ до завершения оценки. Вводная фраза сохранена.\n",encoding="utf-8")
    write_json(key/"answer-key.json",{"cases":mapping,"stress_verified":False})
    print("BLIND_PACK_READY",len(mapping),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
