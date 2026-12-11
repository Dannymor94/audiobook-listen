"""V14 independent lexical QC and public sample publication; no stress claim."""
import os,sys,shutil,wave
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from lexical_qc import ASR,decode_pcm,compare
from stress_cf_v14_cases import CASES,validate
def main(raw,receipt,pins,out):
    validate()
    pin=read_json(pins)
    require(pin["source_run"]==48827514914 and pin["source_job"]==150132686044,"SOURCE_PIN")
    rows={r["id"]:r for r in pin["rows"]}
    require(len(rows)==4 and set(rows)=={c[0] for c in CASES},"CASE_SET")
    ev=read_json(raw/"evidence.json")
    require(ev["model"]=="siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf" and ev["scope"]=="public_fixture" and ev["device"]=="cpu" and ev["research_only"] is True and ev["pronunciation_verified"] is False,"SCOPE")
    require(ev["cases"]==pin["rows"],"EVIDENCE_PIN")
    for name,row in rows.items():require(read_json(raw/(name+".json"))==row,"PER_CASE_EVIDENCE_PIN")
    from faster_whisper import WhisperModel
    r=read_json(receipt)
    require(os.environ.get("HF_HUB_OFFLINE")=="1" and r["model"]==ASR and r["revision"]=="536b0662742c02347bc0e980a01041f333bce120","ASR_OFFLINE")
    for n,h in r["files"].items():require(sha(Path(r["root"])/n)==h,"ASR_CHANGED")
    model=WhisperModel(r["root"],device="cpu",compute_type="int8",cpu_threads=4,local_files_only=True)
    out.mkdir(parents=True,exist_ok=False)
    results=[]
    for i,(name,text,expected,stress,seed) in enumerate(CASES,1):
        p=raw/(name+".wav");row=rows[name]
        require(row["text"]==text and row["expected_text"]==expected and row["seed"]==seed and row["expected_stress"]==stress,"TEXT_PIN")
        require(sha(p)==row["audio_sha256"] and verify_wav(p)/24000==row["audio_seconds"],"AUDIO_PIN")
        segs,_=model.transcribe(decode_pcm(p),language="ru",beam_size=5,temperature=0.0,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
        hyp=" ".join(s.text.strip() for s in segs)
        with wave.open(str(p),"rb") as wav:
            import numpy as np
            data=np.frombuffer(wav.readframes(wav.getnframes()),dtype="<i2")
        clipped=int(((data==32767)|(data==-32768)).sum())
        audio=f"{i:02}.wav";shutil.copyfile(p,out/audio)
        result={"id":i,"case_id":name,"audio":audio,"sha256":sha(out/audio),"text":expected,
                "seconds":row["audio_seconds"],"prompt_mode":row["prompt_mode"],"reference_sha256":row["reference_sha256"],"transcript":hyp,
                **compare(expected,hyp),"clipped_samples":clipped,"total_samples":int(data.size)}
        results.append(result)
        print("V14_LEXICAL",result,flush=True)
    write_json(out/"manifest.json",{"test":"V14-CF","source_run":48827514914,"scope":"public_fixture",
        "research_only":True,"stress_verified":False,"asr_revision":r["revision"],
        "asr_files":r["files"],"samples":results})
    print("V14_LEXICAL_SUMMARY",sum(x["exact_match"] for x in results),len(results),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
