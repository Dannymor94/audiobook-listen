"""Build blind manifest and compare full-phrase diagnostics without release authority."""
import json,re,sys,hashlib
from pathlib import Path
from core import require
from stress_cf_v12_cases import GROUPS,CASES
V="аеёиоуыэюя"
def main(mode,root,p):
    base="tests/v12-cf/48707796782"
    m=json.loads((root/base/"manifest.json").read_text())
    require(m["source_run"]==48707796782 and len(m["samples"])==8,"SOURCE")
    samples={x["case_id"]:x for x in m["samples"]}
    expected={name+"-"+mode:full for name,_,full in GROUPS for mode in ("target","full")}
    if mode=="prepare":
        rows=[]
        for name,_,text,stress,_ in CASES:
            x=samples[name];audio=base+"/"+x["audio"]
            require(x["text"]==text and hashlib.sha256((root/audio).read_bytes()).hexdigest()==x["sha256"],"IDENTITY")
            rows.append({"id":name,"text":text,"audio":audio,"sha256":x["sha256"],"target":stress.replace("\u0301","")})
        p.write_text(json.dumps({"scope":"full","rows":rows},ensure_ascii=False));return
    q=json.loads(p.read_text());require(q["schema"]=="phrase-diagnostics-v1","SCHEMA")
    rows=q["rows"];require(len(rows)==8 and {x["id"] for x in rows}==set(samples),"CASE_SET")
    result=[]
    for row in rows:
        x=samples[row["id"]];require(x["sha256"]==row["sha256"],"HASH")
        marks=re.findall(r"[а-яё\u0301]+",expected[row["id"]].lower())
        words=row["words"]
        require([w["word"] for w in words]==[z.replace("\u0301","") for z in marks],"WORD_IDENTITY")
        review=[]
        for mark,w in zip(marks,words):
            n=sum(c in V for c in mark)
            if n<2:continue
            expected_v=sum(c in V for c in mark.split("\u0301")[0]) if "\u0301" in mark else None
            obs=w["observed_vowel"]
            status="unmarked" if expected_v is None else "abstain" if obs is None else "match" if obs==expected_v else "mismatch"
            review.append({"word":w["word"],"expected":expected_v,"observed":obs,"status":status,"anchor_span_seconds":round(w["end"]-w["start"],3),"alignment":w["alignment"],"margin":w.get("margin")})
        result.append({"id":row["id"],"sha256":row["sha256"],"words":review,"counts":{k:sum(z["status"]==k for z in review) for k in ("match","mismatch","abstain","unmarked")},"transient_candidates":row["transient_candidates"],"release_authorized":False})
        print("PHRASE_REVIEW",json.dumps(result[-1],ensure_ascii=False),flush=True)
    p.with_name("phrase-review.json").write_text(json.dumps({"research_only":True,"rows":result},ensure_ascii=False,indent=2))
if __name__=="__main__":main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
