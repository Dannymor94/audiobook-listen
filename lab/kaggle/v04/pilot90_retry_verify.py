"""Check exact complete source against independent ASR job log pins before retry."""
import sys
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from pilot90_repair_plan import plan
PIN=Path(__file__).with_name("pilot90-complete-pins.json")
SOURCE_RUN=48386244584
def main(raw,qc,preview,out):
    pins=read_json(PIN);report=read_json(qc/"pilot90-qc.json");selection=read_json(preview/"selection.json")
    require(pins["source_run"]==SOURCE_RUN and pins["rows"]==report["results"],"SOURCE_LOG_PIN")
    require(sha(preview/"preview-unverified.wav")==selection["preview_sha256"],"PREVIEW_PIN")
    require(verify_wav(preview/"preview-unverified.wav")/24000==selection["duration_s"],"PREVIEW_LENGTH")
    for r in report["results"]:
        p=raw/(r["id"]+".wav")
        require(sha(p)==r["audio_sha256"] and verify_wav(p)/24000==r["seconds"],"WAV_PIN")
    result=plan(report,selection)
    require(result["max_new_takes"]==2 and [r["chunk"] for r in result["repairs"]]==[3],"EXACT_REPAIR_SCOPE")
    result["source_run"]=SOURCE_RUN;result["prior_partial_run"]=48352616389
    write_json(out,result);print("RETRY_SOURCE_VERIFIED",SOURCE_RUN,9,1,2,flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
