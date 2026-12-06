"""Public diagnostic baseline, not a release gate. No synthesis or label fitting."""
import argparse, hashlib, json, math, os, re, sys, wave
from pathlib import Path
from collections import Counter

REV="2c733782da5604684829819a5eb744c193fe9398"
WEIGHT_SHA="04366b6c8d24099ef313cf02f0e58d26f5dddfda16edbfc8eb2c713d94a9f551"
FULL=set("aoeɛiuɨæɔʉɑ")
REDUCED=set("ɐəɪʊɵʌ")
CYR=set("аеёиоуыэюя")
def norm(s): return re.findall(r"[а-яё]+",s.lower().replace("ё","е"))
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def phone_base(s): return s.replace("ː","").replace("ʲ","")
def baseline(word, phones, strict=False):
    """Fixed unique-full-vowel heuristic. Unsupported/ambiguous => abstain."""
    letters=[x for x in word.lower() if x in CYR]
    if strict and any(x not in "аоеяэ" for x in letters):
        return None,"nonreduction_sensitive_letter"
    vs=[]
    for p in phones:
        b=phone_base(p)
        if b and b[0] in FULL|REDUCED:
            if b not in FULL|REDUCED: return None,"complex_vowel"
            vs.append(b)
    if len(vs)!=len(letters): return None,"vowel_count_mismatch"
    hits=[i+1 for i,v in enumerate(vs) if v in FULL]
    if len(hits)!=1: return None,"ambiguous_full_vowels"
    return hits[0],"unique_full_vowel"
def window(s,a):
    words=norm(s["text"])
    if a["sha256"]!=s["sha256"] or a["expected"]!=s["text"]: raise ValueError("ASR_IDENTITY")
    timings=a["words_with_timing"]
    if a["word_errors"] or norm(a["asr"])!=words or [norm(t["word"]) for t in timings]!=[[w] for w in words]:
        return None,"lexical_discrepancy"
    target=s["targets"][0]
    idx=target["word_index"]
    if words[idx]!=target["word"].replace("ё","е"): raise ValueError("OCCURRENCE_IDENTITY")
    t=timings[idx]
    x,y,p=t["start"],t["end"],t["probability"]
    if not all(type(v) in (float,int) and math.isfinite(v) for v in (x,y,p)) or not 0<=p<=1:
        return None,"invalid_timing"
    if p<.5 or not 0<=x<y<=s["seconds"]+.03 or not .1<=y-x<=3:
        return None,"weak_window"
    return (x,min(y,s["seconds"])),"ok"
def summarize(rows,field):
    result={}
    for split in ("development","heldout","all"):
        rr=[r for r in rows if split=="all" or r["split"]==split]
        wrong=[r for r in rr if r["heard"]!=r["expected"]]
        correct=[r for r in rr if r["heard"]==r["expected"]]
        flag=lambda r:r[field] is not None and r[field]!=r["expected"]
        result[split]={"total":len(rr),"actual_wrong":len(wrong),"actual_correct":len(correct),
          "covered":sum(r[field] is not None for r in rr),
          "heard_ordinal_matches":sum(r[field]==r["heard"] for r in rr),
          "caught_wrong":sum(flag(r) for r in wrong),"missed_wrong":sum(not flag(r) for r in wrong),
          "false_flags":sum(flag(r) for r in correct),"abstained":sum(r[field] is None for r in rr)}
    return result
def selftest():
    assert baseline("орган",["o","r","ɡ","ə","n"])==(1,"unique_full_vowel")
    assert baseline("орган",["o","r","ɡ","a","n"])[0] is None
    assert baseline("мука",["m","u","k","ə"],True)[0] is None
    assert baseline("орган",["o","r","ɡ","aɪ","n"])[0] is None
    assert baseline("орган",["o"])[0] is None
    z=[{"split":"development","heard":1,"expected":2,"p":None},{"split":"heldout","heard":2,"expected":2,"p":1}]
    assert summarize(z,"p")["all"]["missed_wrong"]==1 and summarize(z,"p")["all"]["false_flags"]==1
    print("SELFTEST_PASS",6)
def main():
    selftest()
    if "--selftest" in sys.argv:return
    import numpy as np
    import torch
    from scipy.signal import resample_poly
    from transformers import Wav2Vec2ForCTC
    from huggingface_hub import snapshot_download
    from importlib.metadata import version
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert not torch.cuda.is_available()
    root=Path("published/tests/cpu-stress-03/47427389416")
    m=json.loads((root/"manifest.json").read_text())
    labels=json.loads(Path("lab/session-01-result.json").read_text())
    qa=json.loads(Path("lexical/report.json").read_text())
    assert m["workflow_run"]==labels["stress_run"]==47427389416 and labels["issue"]==4
    assert qa["status"]=="MEASURED_UNADJUDICATED" and len(qa["rows"])==34
    gold={r["id"]:r for r in labels["rows"]};asr={r["id"]:r for r in qa["rows"] if r["test"]=="CPU-STRESS-03"}
    assert len(gold)==len(asr)==len(m["samples"])==28
    assert set(gold)==set(asr)=={s["id"] for s in m["samples"]}
    out=Path("detector-result");out.mkdir(exist_ok=True)
    modeldir=Path(snapshot_download("facebook/wav2vec2-xlsr-53-espeak-cv-ft",revision=REV,allow_patterns=["config.json","vocab.json","pytorch_model.bin"]))
    assert modeldir.name==REV and sha(modeldir/"pytorch_model.bin")==WEIGHT_SHA
    cfg=json.loads((modeldir/"config.json").read_text());vocab=json.loads((modeldir/"vocab.json").read_text())
    assert cfg["model_type"]=="wav2vec2" and cfg["vocab_size"]==len(vocab) and vocab["<pad>"]==cfg["pad_token_id"]==0 and set(vocab.values())==set(range(len(vocab)))
    model=Wav2Vec2ForCTC.from_pretrained(str(modeldir),local_files_only=True,weights_only=True,use_safetensors=False).cpu().eval()
    id2={v:k for k,v in vocab.items()}
    report={"status":"PARTIAL","policy":"fixed_unique_full_vowel_v1","source_issue":4,"source_asr_run":47428545490,"recognizer_revision":REV,"assets":{n:sha(modeldir/n) for n in ("config.json","vocab.json","pytorch_model.bin")},"input_hashes":{"manifest":sha(root/"manifest.json"),"labels":sha(Path("lab/session-01-result.json")),"asr":sha(Path("lexical/report.json"))},"versions":{k:version(k) for k in ("torch","transformers","numpy","scipy")},"diagnostic_only":True,"release_ready":False,"rows":[]}
    def persist(): 
        tmp=out/"report.tmp";tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2));tmp.replace(out/"report.json")
    persist()
    for s in m["samples"]:
        cid=s["id"];g=gold[cid];f=root/s["audio"];a=asr[cid]
        assert s["sha256"]==g["sha256"]==sha(f) and s["text"]==g["text"] and s["targets"][0]["word"]==g["word"]
        assert 1<=g["heard"]<=len(s["targets"][0]["options"]) and 1<=g["expected"]<=len(s["targets"][0]["options"])
        with wave.open(str(f),"rb") as w:
            assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,24000)
            n=w.getnframes();audio=np.frombuffer(w.readframes(n),dtype="<i2").astype(np.float32)/32768
        assert abs(n/24000-s["seconds"])<1e-6
        span,reason=window(s,a)
        row={**g,"window":span,"gate":reason,"broad":None,"strict":None}
        if span is not None:
            x=resample_poly(audio[round(span[0]*24000):round(span[1]*24000)],2,3).astype(np.float32)
            if x.size<1600 or x.std()<1e-6:row["gate"]="invalid_audio_window"
            else:
                x=(x-x.mean())/(x.std()+1e-7)
                with torch.inference_mode():lp=model(torch.tensor(x[None])).logits.log_softmax(-1)[0].cpu().numpy()
                assert np.isfinite(lp).all()
                np.save(out/(cid+"-logprobs.npy"),lp,allow_pickle=False)
                row["posterior_sha256"]=sha(out/(cid+"-logprobs.npy"))
                ids=lp.argmax(-1).tolist();phones=[id2[k] for j,k in enumerate(ids) if k!=0 and (j==0 or ids[j-1]!=k)]
                row["phones"]=phones
                if any(p.startswith("<") or p=="??" for p in phones):row["gate"]="unsupported_phone"
                else:
                    for key,strict in (("broad",False),("strict",True)):
                        row[key],row[key+"_reason"]=baseline(g["word"],phones,strict)
        report["rows"].append(row);persist()
        print("DETECTOR_ROW",cid,row["gate"],row["broad"],row["strict"],flush=True)
    report["status"]="MEASURED_DIAGNOSTIC";report["metrics"]={k:summarize(report["rows"],k) for k in ("broad","strict")}
    persist();print("DETECTOR_READY",json.dumps(report["metrics"]),flush=True)
if __name__=="__main__":main()
