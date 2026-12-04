import hashlib,json,math,re,sys,wave,struct
from pathlib import Path
from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
import importlib.metadata
root=Path("published")
spec=json.loads(Path("lab/qa-fixture.json").read_text())
assert len(spec)==34
out=Path("qa-result");out.mkdir(exist_ok=True)
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def norm(t):
    return re.findall(r"[а-яё]+",t.lower().replace("ё","е"))
def dist(a,b):
    row=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        nextrow=[i]
        for j,y in enumerate(b,1):
            nextrow.append(min(nextrow[-1]+1,row[j]+1,row[j-1]+(x!=y)))
        row=nextrow
    return row[-1]
# Freeze publisher revision. No reference transcript passed to ASR.
model_dir=Path(snapshot_download("Systran/faster-whisper-small",revision="536b066",allow_patterns=["config.json","model.bin","tokenizer.json","vocabulary.txt"]))
model=WhisperModel(str(model_dir),device="cpu",compute_type="int8",cpu_threads=2,local_files_only=True)
report={"status":"PARTIAL","model_revision":model_dir.name,"model_sha256":digest(model_dir/"model.bin"),"versions":{k:importlib.metadata.version(k) for k in ("faster-whisper","ctranslate2")},"stress_verified":False,"rows":[]}
for s in spec:
    f=root/"tests"/s["test"].lower()/str(s["run"])/s["audio"]
    assert digest(f)==s["sha256"]
    with wave.open(str(f),"rb") as w:
        assert (w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,24000)
        n=w.getnframes();buf=w.readframes(n)
    samples=struct.unpack("<"+"h"*n,buf)
    rms=math.sqrt(sum(v*v for v in samples)/n)/32768
    clip=sum(abs(v)>=32767 for v in samples)
    segments,_=model.transcribe(str(f),language="ru",beam_size=5,temperature=0,condition_on_previous_text=False,word_timestamps=True,vad_filter=False)
    seg=list(segments);heard=" ".join(x.text.strip() for x in seg);a,b=norm(s["text"]),norm(heard)
    row={"test":s["test"],"id":s["id"],"sha256":s["sha256"],"expected":s["text"],"asr":heard,"word_errors":dist(a,b),"words":len(a),"seconds":n/24000,"rms":rms,"clipped_samples":clip,"words_with_timing":[{"word":w.word,"start":w.start,"end":w.end,"probability":w.probability} for x in seg for w in (x.words or [])],"stress_verified":False}
    report["rows"].append(row)
    (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("QA_ROW",row["test"],row["id"],row["word_errors"],row["words"],flush=True)
report["status"]="MEASURED_UNADJUDICATED"
report["word_errors"]=sum(r["word_errors"] for r in report["rows"])
report["words"]=sum(r["words"] for r in report["rows"])
(out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
print("QA_READY",len(report["rows"]),report["word_errors"],report["words"],flush=True)
