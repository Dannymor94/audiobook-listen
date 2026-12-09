"""Preserve original selected chunks byte-for-byte; never worsen lexical score."""
import sys,wave,csv
from pathlib import Path
from core import require,sha,read_json,write_json,verify_wav
from lexical_qc import compare
from pilot90_retry_cases import CASES
def rank(r):
    return (not r["exact_match"],r["cer"],r["wer"])
def main(raw,qc,preview,retry,retryqc,out):
    src=read_json(qc/"pilot90-qc.json");sel=read_json(preview/"selection.json")
    new=read_json(retryqc/"pilot90-qc.json")
    require(src["scope"]==new["scope"]==sel["scope"]=="public_fixture","PUBLIC_ONLY")
    require(src["asr_revision"]==new["asr_revision"] and src["asr_files"]==new["asr_files"],"ASR_SAME_MODEL")
    require(sha(preview/"preview-unverified.wav")==sel["preview_sha256"],"PREVIEW_PIN")
    old={r["id"]:r for r in src["results"]}
    require(len(old)==20 and len(sel["index"])==10,"BASE_COUNT")
    rows={r["id"]:r for r in new["results"]}
    require(len(rows)==len(new["results"])==2 and set(rows)=={r[0] for r in CASES},"RETRY_COUNT")
    for name,text,expected,stress,seed in CASES:
        r=rows[name];p=retry/(name+".wav")
        require(r["input"]==text and r["expected"]==expected and r["expected_stress"]==stress and r["seed"]==seed,"RETRY_IDENTITY")
        require(all(r[k]==v for k,v in compare(expected,r["transcript"]).items()),"METRIC_RECOMPUTE")
        require(sha(p)==r["audio_sha256"] and verify_wav(p)/24000==r["seconds"],"RETRY_WAV_PIN")
    chosen=[]
    for i,item in enumerate(sel["index"],1):
        r=old[item["selected"]];p=raw/(r["id"]+".wav")
        require(item["chunk"]==i and item["source_sha256"]==r["audio_sha256"]==sha(p),"BASE_PIN")
        require(all(r[k]==v for k,v in compare(r["expected"],r["transcript"]).items()),"BASE_METRICS")
        require((i==3)==(not r["exact_match"]),"BASE_SCOPE")
        if i==3:
            candidate=min(rows.values(),key=lambda x:(rank(x),x["id"]))
            if rank(candidate)<rank(r):r=candidate;p=retry/(r["id"]+".wav")
        chosen.append((r,p))
    out.mkdir(exist_ok=False);frames=0;gap=6000;index=[]
    with wave.open(str(out/"preview-unverified.wav"),"wb") as w:
        w.setparams((1,2,24000,0,"NONE","none"))
        for i,(r,p) in enumerate(chosen,1):
            n=verify_wav(p)
            if i>1:w.writeframes(b"\0"*(gap*2));frames+=gap
            start=frames
            with wave.open(str(p),"rb") as f:w.writeframes(f.readframes(n))
            frames+=n
            index.append({"chunk":i,"selected":r["id"],"start_s":start/24000,"end_s":frames/24000,
                          "expected":r["expected"],"expected_stress":r["expected_stress"],"transcript":r["transcript"],
                          "cer":r["cer"],"wer":r["wer"],"lexical_status":"ASR_EXACT" if r["exact_match"] else "NEEDS_REVIEW",
                          "stress_status":"HUMAN_REVIEW_REQUIRED","source_sha256":r["audio_sha256"]})
    require(verify_wav(out/"preview-unverified.wav")==frames,"ASSEMBLY_FRAMES")
    exact=sum(r["exact_match"] for r,_ in chosen)
    require(exact>=9,"LEXICAL_REGRESSION")
    write_json(out/"selection.json",{"scope":"public_fixture","source_run":48386244584,"prior_partial_run":48352616389,
        "duration_s":frames/24000,"chunk_count":10,"selected_exact":exact,"review_required":10-exact,
        "stress_verified":False,"release_ready":False,"gap_s":gap/24000,"index":index,"preview_sha256":sha(out/"preview-unverified.wav")})
    (out/"expected-text.txt").write_text("\n\n".join(r["expected"] for r,_ in chosen)+"\n",encoding="utf-8")
    with (out/"review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["chunk","start_s","end_s","word_correct","stress_correct","naturalness_1_to_5","notes"])
        for r in index:writer.writerow([r["chunk"],r["start_s"],r["end_s"],"","","",""])
    print("RETRY_PREVIEW_READY",frames/24000,"EXACT",exact,"SELECTED",index[2]["selected"],flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
