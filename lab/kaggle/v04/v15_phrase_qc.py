"""V15 phrase-level candidate triage, no automatic release."""
import json,re,sys,wave,hashlib
from pathlib import Path
import numpy as np
from core import require
from stress_cf_v15_cases import CASES
from v12_wave_features import impulse
from candidate_quality import disposition
V="аеёиоуыэюя"
SOURCE_RUN=48840428876
def main(root,p):
    m=json.loads((root/"manifest.json").read_text())
    q=json.loads(p.read_text())
    require(m["source_run"]==SOURCE_RUN and q["schema"]=="phrase-diagnostics-v1","SOURCE")
    require(len(m["samples"])==len(q["rows"])==12,"COUNT")
    samples={x["case_id"]:x for x in m["samples"]}
    by={x["id"]:x for x in q["rows"]}
    require(len(by)==len(samples)==12 and set(by)==set(samples)=={x[0] for x in CASES},"CASE_SET")
    gold={name:text for name,text,_,_,_ in CASES}
    out=[]
    for name in samples:
        x=samples[name];r=by[name];p_audio=root/x["audio"]
        require(hashlib.sha256(p_audio.read_bytes()).hexdigest()==r["sha256"]==x["sha256"],"HASH")
        marks=re.findall(r"[а-яё\u0301]+",gold[name].lower())
        if r.get("words"):require([z.replace("\u0301","") for z in marks]==[w["word"] for w in r["words"]],"WORD_IDENTITY")
        details=[]
        target=next(c[3] for c in CASES if c[0]==name).lower().replace("\u0301","")
        for mark,w in zip(marks,r.get("words",[])):
            if sum(c in V for c in mark)<2:continue
            expected=sum(c in V for c in mark.split("\u0301")[0]) if "\u0301" in mark else None
            obs=w["observed_vowel"]
            status="unmarked" if expected is None else "abstain" if obs is None else "match" if obs==expected else "mismatch"
            details.append({"word":w["word"],"expected":expected,"observed":obs,"status":status,"margin":w.get("margin"),"alignment":w["alignment"]})
        counts={k:sum(z["status"]==k for z in details) for k in ("match","mismatch","abstain","unmarked")}
        with wave.open(str(p_audio),"rb") as f:
            require((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,24000),"PCM")
            pcm=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float64)/32768
        peaks=impulse(pcm)
        # Exploratory review threshold chosen after V12, not an independently validated classifier.
        flag=any(z["jump"]>=.5 and z["ratio"]>=100 for z in peaks)
        acoustic_match=bool(details) and counts["match"]==len(details)
        result={"id":x["id"],"case_id":name,"sha256":x["sha256"],"whisper_exact":x["exact_match"],"whisper_diffs":x["word_diffs"],"counts":counts,"target":target,"target_status":next((z["status"] for z in details if z["word"]==target),"abstain"),"word_details":details,"alignment_error":r.get("error"),"seconds":x["seconds"],"ctc_transcript":r.get("ctc_transcript"),"impulse_candidates":peaks,"exploratory_impulse_flag":flag,"duration_quality":"UNVERIFIED","disposition":disposition(None,None,None,x["exact_match"],acoustic_match,flag),"release_authorized":False}
        out.append(result);print("V15_PHRASE_QC",json.dumps(result,ensure_ascii=False),flush=True)
    (root/"phrase-qc.json").write_text(json.dumps({"source_run":SOURCE_RUN,"research_only":True,"rows":out,"release_authorized":False},ensure_ascii=False,indent=2))
    print("V15_QC_SUMMARY",json.dumps({"priority":sum(x["disposition"]=="PRIORITY_HUMAN_REVIEW" for x in out),"hold":sum(x["disposition"]=="HOLD_UNRESOLVED" for x in out)}),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
