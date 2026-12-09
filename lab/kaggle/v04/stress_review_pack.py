"""Compact human stress review: exact PCM excerpts, no inferred stress labels."""
import csv,math,sys,wave,shutil
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from lexical_qc import norm,compare
from pilot90_cases import ITEMS
SR=24000
def bounds(row,target,n):
    words=row["words"]
    # Word timestamps are approximate. Include adjacent words and a small margin;
    # if alignment is ambiguous, keep the full chunk rather than cut speech.
    matches=[i for i,w in enumerate(words) if norm(w["word"])==norm(target)]
    if len(matches)!=1:return 0,n,"FULL_CHUNK"
    i=matches[0]
    try:
        start=float(words[max(0,i-1)]["start"]);end=float(words[min(len(words)-1,i+1)]["end"])
        a=float(words[i]["start"]);b=float(words[i]["end"])
        if not (0<=start<=a<b<=end<=n/SR+0.08):return 0,n,"FULL_CHUNK"
        lo=max(0,math.floor((start-.20)*SR));hi=min(n,math.ceil((end+.20)*SR))
        if hi-lo<2400:return 0,n,"FULL_CHUNK"
        return lo,hi,"CONTEXT_EXCERPT"
    except (TypeError,ValueError,KeyError,OverflowError):return 0,n,"FULL_CHUNK"
def pcm(p):
    n=verify_wav(p)
    with wave.open(str(p),"rb") as f:return f.readframes(n)
def main(raw,qc,retry,retryqc,final,out):
    sel=read_json(final/"selection.json");preview=final/"preview-unverified.wav"
    require(sel["scope"]=="public_fixture" and sel["selected_exact"]==10 and sel["stress_verified"] is False and sel["release_ready"] is False,"UNVERIFIED_PILOT_ONLY")
    require(sha(preview)==sel["preview_sha256"] and verify_wav(preview)/SR==sel["duration_s"],"PREVIEW_PIN")
    source=read_json(qc/"pilot90-qc.json");new=read_json(retryqc/"pilot90-qc.json")
    require(source["asr_files"]==new["asr_files"] and source["asr_revision"]==new["asr_revision"],"ASR_PIN")
    rows={r["id"]:(r,raw) for r in source["results"]}
    rows.update({r["id"]:(r,retry) for r in new["results"]})
    require(len(rows)==22 and len(sel["index"])==10,"CASE_COUNT")
    whole=pcm(preview);gap=round(sel["gap_s"]*SR);require(gap==6000,"GAP")
    offset=0;clips=[];review=[];out.mkdir(exist_ok=False)
    for i,(item,(expected,word,marked,stress)) in enumerate(zip(sel["index"],ITEMS),1):
        r,folder=rows[item["selected"]];p=folder/(r["id"]+".wav")
        require(item["chunk"]==i and r["expected"]==expected==item["expected"] and r["expected_stress"]==stress==item["expected_stress"],"CASE_PIN")
        require(sha(p)==r["audio_sha256"]==item["source_sha256"] and compare(expected,r["transcript"])["exact_match"],"AUDIO_PIN")
        data=pcm(p);n=len(data)//2
        if i>1:
            require(whole[offset*2:(offset+gap)*2]==b"\0"*(gap*2),"GAP_PCM");offset+=gap
        require(round(item["start_s"]*SR)==offset and round(item["end_s"]*SR)==offset+n,"INDEX_PCM")
        require(whole[offset*2:(offset+n)*2]==data,"PREVIEW_PCM_MISMATCH")
        lo,hi,mode=bounds(r,word,n);clips.append(data[lo*2:hi*2])
        review.append({"id":i,"target":word,"expected_stress":stress,"preview_start_s":(offset+lo)/SR,
                       "preview_end_s":(offset+hi)/SR,"mode":mode,"source_sha256":sha(p)})
        offset+=n
    require(offset*2==len(whole),"PREVIEW_TAIL")
    pos=0
    with wave.open(str(out/"stress-check.wav"),"wb") as w:
        w.setparams((1,2,SR,0,"NONE","none"))
        for item,clip in zip(review,clips):
            if pos:w.writeframes(b"\0"*(SR*2));pos+=SR
            item["start_s"]=pos/SR;w.writeframes(clip);pos+=len(clip)//2;item["end_s"]=pos/SR
    require(verify_wav(out/"stress-check.wav")==pos,"PACK_LENGTH")
    with (out/"review.csv").open("x",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f);writer.writerow(["id","start_s","end_s","word","expected_stress","heard_stress","naturalness","notes"])
        for x in review:writer.writerow([x["id"],x["start_s"],x["end_s"],x["target"],x["expected_stress"],"","",""])
    (out/"README.txt").write_text("Прослушайте stress-check.wav. Отметьте только ошибки ударений по номеру или времени. Паузы между примерами добавлены только в проверочный пакет. Исходное аудио не изменено. Если граница слова неясна, прослушайте полный фрагмент preview-unverified.wav.\n",encoding="utf-8")
    shutil.copyfile(preview,out/"preview-unverified.wav")
    write_json(out/"manifest.json",{"scope":"public_fixture","source_run":48389679887,"stress_verified":False,"release_ready":False,
        "duration_s":pos/SR,"preview_sha256":sha(preview),"pack_sha256":sha(out/"stress-check.wav"),"items":review})
    print("STRESS_REVIEW_PACK_READY",len(review),pos/SR,flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
