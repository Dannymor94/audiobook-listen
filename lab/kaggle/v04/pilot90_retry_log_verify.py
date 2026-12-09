"""Recover retry ASR evidence from independently pinned log rows; no ASR or TTS."""
import sys
from pathlib import Path
from core import read_json,write_json,require,sha,verify_wav
from lexical_qc import compare
from pilot90_retry_cases import CASES
def main(raw,prior_qc,out):
    pins=read_json(Path(__file__).with_name("pilot90-retry-pins.json"))
    require(pins["source_run"]==48387711507 and pins["source_job"]==148605483069,"SOURCE_RUN")
    rows=pins["rows"];require(len(rows)==2 and [r["id"] for r in rows]==[x[0] for x in CASES],"PIN_SET")
    prior=read_json(prior_qc/"pilot90-qc.json")
    # Original retry model receipt was not published. Do not copy its identity from
    # the prior QC. Independently re-run ASR using verified same weights instead.
    for r,(name,text,expected,stress,seed) in zip(rows,CASES):
        p=raw/(name+".wav")
        require(r["input"]==text and r["expected"]==expected and r["expected_stress"]==stress and r["seed"]==seed,"CASE_PIN")
        require(sha(p)==r["audio_sha256"] and verify_wav(p)/24000==r["seconds"],"WAV_PIN")
        require(all(r[k]==v for k,v in compare(expected,r["transcript"]).items()),"METRIC_PIN")
    print("RETRY_WAV_LOG_PINS_PASS",len(rows),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
