"""V12 research candidate comparison. Never authorize publication of the book."""
import json,sys
from pathlib import Path
from core import require
from lexical_qc import compare
from stress_cf_v12_cases import CASES
def main(root,p):
    m=json.loads((root/"manifest.json").read_text())
    q=json.loads(p.read_text())
    require(m["source_run"]==48707796782 and len(m["samples"])==len(q["rows"])==8,"SOURCE")
    by={x["id"]:x for x in q["rows"]};require(len(by)==8,"PREDICTIONS")
    cases={r[0]:r for r in CASES};out=[]
    for x in m["samples"]:
        name=x["case_id"];r=by[name];require(r["sha256"]==x["sha256"],"HASH")
        mark=cases[name][3]
        expected=sum(c in "аеёиоуыэюя" for c in mark.split("\u0301")[0])
        observed=r["observed_vowel"]
        hyp=r.get("ctc_transcript")
        ctc=compare(x["text"],hyp) if isinstance(hyp,str) and "<" not in hyp else None
        row={"id":x["id"],"case_id":name,"sha256":x["sha256"],"whisper_exact":x["exact_match"],"whisper_diffs":x["word_diffs"],"ctc_exact":ctc["exact_match"] if ctc else None,"ctc_transcript":hyp,"ctc_cer":ctc["cer"] if ctc else None,"acoustic_target":"abstain" if observed is None else "match" if observed==expected else "mismatch","alignment":r.get("alignment"),"margin":r.get("margin"),"human_review_required":True}
        out.append(row);print("V12_PAIR_ROW",json.dumps(row,ensure_ascii=False),flush=True)
    counts={mode:{"whisper_exact":sum(x["whisper_exact"] for x in out if x["case_id"].endswith("-"+mode)),"ctc_exact":sum(x["ctc_exact"] is True for x in out if x["case_id"].endswith("-"+mode)),"acoustic_match":sum(x["acoustic_target"]=="match" for x in out if x["case_id"].endswith("-"+mode))} for mode in ("target","full")}
    print("V12_PAIR_SUMMARY",json.dumps(counts),flush=True)
    (root/"paired-qc.json").write_text(json.dumps({"source_run":48707796782,"counts":counts,"rows":out,"research_only":True,"release_authorized":False},ensure_ascii=False,indent=2))
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
