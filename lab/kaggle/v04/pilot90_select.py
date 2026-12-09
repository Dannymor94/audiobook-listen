"""Lexical ranking only; never certify stress or book readiness."""
import sys,wave,csv
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from pilot90_cases import CASES,ITEMS
def choose(rows):
    by_id={r["id"]:r for r in rows}
    require(len(rows)==len(by_id)==len(CASES) and set(by_id)=={x[0] for x in CASES},"PAIR_SET")
    result=[]
    for a,b in zip(CASES[::2],CASES[1::2]):
        pair=[by_id[a[0]],by_id[b[0]]]
        for r,case in zip(pair,(a,b)):
            require(r["expected"]==case[2] and r["input"]==case[1] and r["expected_stress"]==case[3],"PAIR_IDENTITY")
            require(type(r["exact_match"]) is bool and r["exact_match"]==(r["cer"]==0 and r["wer"]==0),"METRIC_CONTRACT")
            require(all(type(r[k]) in (float,int) and 0<=r[k]<10 for k in ("cer","wer")),"METRIC_RANGE")
        best=min(pair,key=lambda r:(not r["exact_match"],r["cer"],r["wer"],r["id"]))
        result.append(best)
    return result
def main(raw,qc,out):
    report=read_json(qc/"pilot90-qc.json")
    require(report["scope"]=="public_fixture","PUBLIC_ONLY")
    rows=report["results"];selected=choose(rows)
    for r in rows:
        p=raw/(r["id"]+".wav")
        require(sha(p)==r["audio_sha256"],"AUDIO_PIN");verify_wav(p)
    out.mkdir(exist_ok=False)
    frames=0;gap=6000;index=[]
    with wave.open(str(out/"preview-unverified.wav"),"wb") as w:
        w.setparams((1,2,24000,0,"NONE","none"))
        for i,r in enumerate(selected):
            p=raw/(r["id"]+".wav")
            if i:w.writeframes(b"\0"*(gap*2));frames+=gap
            start=frames
            with wave.open(str(p),"rb") as f:
                n=f.getnframes();w.writeframes(f.readframes(n))
            frames+=n
            index.append({"chunk":i+1,"selected":r["id"],"start_s":start/24000,"end_s":frames/24000,
                          "expected":r["expected"],"expected_stress":r["expected_stress"],"transcript":r["transcript"],
                          "cer":r["cer"],"wer":r["wer"],"lexical_status":"ASR_EXACT" if r["exact_match"] else "NEEDS_REVIEW",
                          "stress_status":"HUMAN_REVIEW_REQUIRED","source_sha256":r["audio_sha256"]})
    require(verify_wav(out/"preview-unverified.wav")==frames,"ASSEMBLY_FRAMES")
    exact=sum(r["exact_match"] for r in selected)
    plain=sum(r["exact_match"] for r in rows if r["id"].endswith("-plain"))
    marked=sum(r["exact_match"] for r in rows if r["id"].endswith("-uppercase"))
    write_json(out/"selection.json",{"scope":"public_fixture","duration_s":frames/24000,"chunk_count":len(selected),
        "plain_exact":plain,"uppercase_exact":marked,"selected_exact":exact,"review_required":len(selected)-exact,
        "stress_verified":False,"release_ready":False,"gap_s":gap/24000,
        "preview_sha256":sha(out/"preview-unverified.wav"),"index":index})
    (out/"expected-text.txt").write_text("\n\n".join(r["expected"] for r in selected)+"\n",encoding="utf-8")
    with (out/"review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["chunk","start_s","end_s","word_correct","stress_correct","naturalness_1_to_5","notes"])
        for r in index:writer.writerow([r["chunk"],r["start_s"],r["end_s"],"","","",""])
    print("PILOT90_PREVIEW_READY",frames/24000,"PLAIN",plain,"UPPERCASE",marked,"SELECTED",exact,"TOTAL",len(selected),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
