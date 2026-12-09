"""Recover only independently log-pinned completed takes, never partial files."""
import math,shutil,sys
from pathlib import Path
from core import require,sha,verify_wav,read_json
from pilot90_cases import CASES
PIN_PATH=Path(__file__).with_name("pilot90-prior-pins.json")
SOURCE_RUN=48352616389
def stage(source,out,pins=None):
    source,out=Path(source),Path(out)
    pins=read_json(PIN_PATH) if pins is None else pins
    require(pins["source_run"]==SOURCE_RUN and pins["source_job"]==148477018213,"SOURCE_RUN")
    rows=pins["rows"];by_id={r["id"]:r for r in rows}
    require(len(rows)==len(by_id)==17 and set(by_id)=={r[0] for r in CASES[:17]},"PIN_SET")
    require(source.is_dir() and not out.exists(),"STAGE_PATH")
    for name,text,expected,stress,seed in CASES[:17]:
        row=by_id[name];p=source/(name+".wav");j=source/(name+".json")
        require(not p.is_symlink() and not j.is_symlink() and read_json(j)==row,"ROW_PIN")
        require(row["text"]==text and row["expected_text"]==expected and row["expected_stress"]==stress and row["seed"]==seed,"CASE_IDENTITY")
        require(row["max_new_tokens"]==math.ceil((3000+len(expected)*100)*1.5*12/1000),"CAP_IDENTITY")
        require(sha(p)==row["audio_sha256"] and verify_wav(p)/24000==row["audio_seconds"],"WAV_PIN")
    out.mkdir(exist_ok=False)
    for name in by_id:
        for ext in (".wav",".json"):shutil.copyfile(source/(name+ext),out/(name+ext))
        require(sha(out/(name+".wav"))==by_id[name]["audio_sha256"] and read_json(out/(name+".json"))==by_id[name],"COPY_PIN")
    print("PILOT90_RESTORED",len(rows),"MISSING",len(CASES)-len(rows),flush=True)
    return rows
if __name__=="__main__":stage(*sys.argv[1:])
