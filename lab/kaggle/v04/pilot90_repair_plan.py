"""Plan bounded lexical repairs from the exact public pilot; never submit or render."""
import sys
from pathlib import Path
from core import require,sha,read_json,write_json,verify_wav,digest
from lexical_qc import compare
from pilot90_cases import CASES
from pilot90_select import choose
SOURCE_RUN=48352616389
def plan(report,selection):
    require(report.get("scope")==selection.get("scope")=="public_fixture","PUBLIC_ONLY")
    require(report.get("stress_verified") is False and selection.get("stress_verified") is False
            and selection.get("release_ready") is False,"UNVERIFIED_ONLY")
    rows=report["results"];selected=choose(rows)
    for r in rows:
        require(all(r[k]==v for k,v in compare(r["expected"],r["transcript"]).items()),"METRIC_RECOMPUTE")
        require(r["seed"]==42 and r["stress_status"]=="HUMAN_REVIEW_REQUIRED","SOURCE_CONTRACT")
    ix=selection["index"]
    require(len(ix)==len(selected)==selection["chunk_count"],"INDEX_COUNT")
    preserved=[];repairs=[]
    for i,(r,item) in enumerate(zip(selected,ix),1):
        require(item["chunk"]==i and item["selected"]==r["id"] and item["source_sha256"]==r["audio_sha256"]
                and item["expected"]==r["expected"] and item["transcript"]==r["transcript"]
                and item["cer"]==r["cer"] and item["wer"]==r["wer"]
                and item["stress_status"]=="HUMAN_REVIEW_REQUIRED","SELECTION_IDENTITY")
        entry={"chunk":i,"current_id":r["id"],"source_sha256":r["audio_sha256"],
               "cer":r["cer"],"wer":r["wer"],"expected":r["expected"],
               "expected_stress":r["expected_stress"],"stress_status":"HUMAN_REVIEW_REQUIRED"}
        if r["exact_match"]:preserved.append(entry);continue
        attempts=[]
        for name,text,expected,stress,_ in CASES[2*(i-1):2*i]:
            attempts.append({"id":name+"-73","text":text,"expected":expected,"expected_stress":stress,"seed":73})
        repairs.append({**entry,"attempts":attempts})
    require(selection["selected_exact"]==len(preserved) and selection["review_required"]==len(repairs),"SUMMARY_MISMATCH")
    return {"scope":"public_fixture","source_run":SOURCE_RUN,"report_digest":digest(report),
            "selection_digest":digest(selection),"preserved":preserved,"repairs":repairs,
            "max_new_takes":2*len(repairs),"execution_enabled":False,"stress_verified":False,"release_ready":False}
def main(raw,qc,preview,out):
    report=read_json(qc/"pilot90-qc.json");selection=read_json(preview/"selection.json")
    p=preview/"preview-unverified.wav"
    require(sha(p)==selection["preview_sha256"] and verify_wav(p)/24000==selection["duration_s"],"PREVIEW_PIN")
    result=plan(report,selection)
    for r in report["results"]:
        p=raw/(r["id"]+".wav")
        require(sha(p)==r["audio_sha256"] and verify_wav(p)/24000==r["seconds"],"SOURCE_AUDIO_PIN")
    write_json(out,result)
    print("REPAIR_PLAN_READY",len(result["preserved"]),len(result["repairs"]),result["max_new_takes"],flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
