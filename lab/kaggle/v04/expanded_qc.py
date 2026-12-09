"""Separate CPU ASR process on newly rendered, untrimmed experiment WAVs."""
import os,sys,json
from pathlib import Path
from core import require,sha,read_json,write_json,verify_wav
from lexical_qc import ASR,decode_pcm,compare,norm
from expanded_cases import CASES,CARRIER

def main(folder,receipt,out):
    from faster_whisper import WhisperModel
    require(os.environ.get("HF_HUB_OFFLINE")=="1","OFFLINE_REQUIRED")
    r=read_json(receipt);require(r["model"]==ASR,"ASR_IDENTITY")
    for n,h in r["files"].items():require(sha(Path(r["root"])/n)==h,"ASR_CHANGED")
    e=read_json(folder/"evidence.json")
    require(e["scope"]=="public_fixture" and e["device"]=="cpu","SCOPE")
    rows={x["id"]:x for x in e["cases"]}
    require(len(e["cases"])==len(rows)==len(CASES) and set(rows)=={x[0] for x in CASES},"CASE_SET")
    model=WhisperModel(r["root"],device="cpu",compute_type="int8",cpu_threads=4,local_files_only=True)
    results=[]
    for name,text,expected,stress,seed in CASES:
        p=folder/(name+".wav");row=rows[name]
        require(row["text"]==text and row["expected_text"]==expected and row["expected_stress"]==stress and row["seed"]==seed and sha(p)==row["audio_sha256"],"CASE_IDENTITY")
        segments,_=model.transcribe(decode_pcm(p),language="ru",beam_size=5,temperature=0.0,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
        segs=list(segments)
        hyp=" ".join(x.text.strip() for x in segs)
        words=[{"word":w.word.strip(),"start":w.start,"end":w.end,"probability":w.probability} for x in segs for w in (x.words or [])]
        prefix=norm(CARRIER)+" "
        normalized=norm(hyp)
        target=compare(expected[len(CARRIER):],normalized[len(prefix):]) if normalized.startswith(prefix) else None
        result={"id":name,"seed":seed,"target_metrics":target,"carrier_exact":target is not None,"input":text,"expected":expected,"expected_stress":stress,"transcript":hyp,
                **compare(expected,hyp),"audio_sha256":sha(p),"seconds":verify_wav(p)/24000,
                "words":words,"stress_status":"HUMAN_REVIEW_REQUIRED"}
        results.append(result);print("EXPANDED_ASR_RESULT",json.dumps(result,ensure_ascii=False),flush=True)
    out.mkdir(exist_ok=False)
    write_json(out/"expanded-qc.json",{"scope":"public_fixture","asr_revision":r["revision"],"asr_files":r["files"],
           "results":results,"stress_verified":False,"carrier_trimmed":False,"release_ready":False})
    print("EXPANDED_ASR_COMPLETE",len(results),"EXACT",sum(x["exact_match"] for x in results),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
