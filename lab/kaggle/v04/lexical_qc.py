"""Independent lexical QC of exact public CPU artifacts. No stress claim."""
import json,re,sys,os,unicodedata,subprocess
from pathlib import Path
from difflib import SequenceMatcher
from core import require,sha,read_json,write_json,verify_wav
CASES={
    "01-castle-plain":"На холме стоял замок.",
    "02-castle-marked":"На холме стоял за́мок.",
    "03-lock-plain":"На двери висел замок.",
    "04-lock-marked":"На двери висел замо́к.",
}
SMOKE_SHA="1301f1b08d7de71e0273020baaa1bf36b4718a39f5ac2f2a724d97357cf1a7a6"
PINS={
    "01-castle-plain":SMOKE_SHA,
    "02-castle-marked":"997ed8ce9aeee2906d833e6cc4327d08b8ecec7e6e785aa8fc47c39c339aec80",
    "03-lock-plain":"5682820fd2ca73e047a21c21ea3809b844e88f4520623ed1c6e00a035829de9c",
    "04-lock-marked":"18d8d21a4b914141155672bd4a3334bfcc87091ba175a139041a42f1cbb183f8",
}
ASR="Systran/faster-whisper-small"
def norm(s):
    s=unicodedata.normalize("NFC",s).translate({0x301:None,0x300:None})
    return " ".join(re.findall(r"[а-яё]+",s.lower().replace("ё","е")))
def distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]
def compare(expected,hyp):
    ref,h=norm(expected),norm(hyp)
    return {"normalized_expected":ref,"normalized_hypothesis":h,
            "cer":distance(ref,h)/max(1,len(ref)),"wer":distance(ref.split(),h.split())/max(1,len(ref.split())),
            "exact_match":bool(ref) and ref==h,
            "word_diffs":[{"op":tag,"expected":ref.split()[a:b],"recognized":h.split()[c:d]}
                          for tag,a,b,c,d in SequenceMatcher(None,ref.split(),h.split(),autojunk=False).get_opcodes() if tag!="equal"]}
def load_inputs(smoke,stress):
    m=read_json(smoke/"evidence.json")
    require(m["scope"]=="public_fixture" and m["device"]=="cpu" and m["text"]==CASES["01-castle-plain"],"SMOKE_SCOPE")
    require(m["audio_sha256"]==SMOKE_SHA==sha(smoke/"sample.wav"),"SMOKE_IDENTITY")
    items=[("initial-smoke",smoke/"sample.wav",m["text"])]
    if stress.exists():
        r=read_json(stress/"evidence.json")
        require(r["scope"]=="public_fixture" and r["device"]=="cpu" and len(r["cases"])==4,"STRESS_SCOPE")
        require({c["id"] for c in r["cases"]}==set(CASES),"CASE_SET")
        for c in r["cases"]:
            name=c["id"];p=stress/(name+".wav")
            require(c["text"]==CASES[name] and sha(p)==c["audio_sha256"]==PINS[name],"CASE_IDENTITY")
            items.append((name,p,c["text"]))
    for _,p,_ in items:verify_wav(p)
    return items
def prepare_asr(cache,receipt):
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi(token=False).model_info(ASR,files_metadata=True)
    require(re.fullmatch("[0-9a-f]{40}",info.sha or ""),"ASR_REVISION")
    names={"config.json","model.bin","tokenizer.json","vocabulary.txt"}
    rows={s.rfilename:s for s in info.siblings if s.rfilename in names}
    require(set(rows)==names and sum(s.size for s in rows.values())<600*1024**2,"ASR_SIZE")
    root=Path(snapshot_download(ASR,revision=info.sha,allow_patterns=sorted(names),cache_dir=str(cache),token=False,max_workers=2))
    from model_fetch import git_blob
    files={}
    for name,s in rows.items():
        p=root/name
        require(p.stat().st_size==s.size,"ASR_FILE_SIZE")
        h=sha(p);lfs=s.lfs
        expected=(lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)) if lfs else None
        require(h==expected if expected else git_blob(p)==s.blob_id,"ASR_FILE_HASH")
        files[name]=h
    write_json(receipt,{"model":ASR,"revision":info.sha,"files":files,"root":str(root)})
def decode_pcm(p):
    """Known verified mono PCM16/24k input; bypass incompatible PyAV path."""
    import numpy as np
    frames=verify_wav(p)
    require(2400<=frames<=24000*30,"AUDIO_LENGTH_BOUND")
    r=subprocess.run(["ffmpeg","-v","error","-nostdin","-i",str(p),
                      "-ac","1","-ar","16000","-f","f32le","pipe:1"],
                     capture_output=True,check=True,timeout=15)
    require(len(r.stdout)%4==0,"PCM_ALIGNMENT")
    a=np.frombuffer(r.stdout,dtype="<f4").copy()
    require(abs(a.size-round(frames*2/3))<=1 and np.isfinite(a).all(),"RESAMPLE_CONTRACT")
    return a
def run(smoke,stress,receipt,out):
    from faster_whisper import WhisperModel
    require(os.environ.get("HF_HUB_OFFLINE")=="1","OFFLINE_REQUIRED")
    r=read_json(receipt)
    require(r["model"]==ASR,"ASR_IDENTITY")
    require(stress.is_dir(),"EXACT_STRESS_ARTIFACT_REQUIRED")
    for name,h in r["files"].items():require(sha(Path(r["root"])/name)==h,"ASR_CHANGED")
    items=load_inputs(smoke,stress)
    model=WhisperModel(r["root"],device="cpu",compute_type="int8",cpu_threads=4,local_files_only=True)
    rows=[]
    for name,p,expected in items:
        segments,info=model.transcribe(decode_pcm(p),language="ru",beam_size=5,temperature=0.0,word_timestamps=True,condition_on_previous_text=False,vad_filter=False)
        segs=list(segments)
        hyp=" ".join(s.text.strip() for s in segs)
        words=[{"word":w.word.strip(),"start":w.start,"end":w.end,"probability":w.probability} for s in segs for w in (s.words or [])]
        result={"id":name,"audio_sha256":sha(p),"seconds":verify_wav(p)/24000,"expected":expected,"transcript":hyp,
                **compare(expected,hyp),"words":words,"stress_status":"HUMAN_REVIEW_REQUIRED"}
        rows.append(result)
        print("ASR_LEXICAL_RESULT",json.dumps(result,ensure_ascii=False),flush=True)
    out.mkdir(exist_ok=False)
    write_json(out/"lexical-report.json",{"scope":"public_fixture","asr_model":ASR,"asr_revision":r["revision"],
               "asr_files":r["files"],"results":rows,"all_asr_exact":all(x["exact_match"] for x in rows),
               "stress_verified":False,"release_ready":False})
    print("ASR_ANALYSIS_COMPLETE",len(rows),"EXACT",sum(x["exact_match"] for x in rows),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="prepare":prepare_asr(*map(Path,sys.argv[2:]))
    elif sys.argv[1]=="analyze":run(*map(Path,sys.argv[2:]))
    else:raise ValueError("MODE")
