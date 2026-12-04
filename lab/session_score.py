"""Read-only scoring of exact owner session payload; not a release gate."""
import json,sys
from pathlib import Path
C=Path(__file__).with_name("session-controls.json")
def score(payload, controls, quality_manifest):
    if payload["test"]!="AUDITION-SESSION-01" or payload["workflow_run"]!=controls["stress_run"] or payload["model"]!="ESpeech RL-V2":
        raise ValueError("WRONG_SESSION")
    rows={r["id"]:r for r in controls["session_controls"]}
    pairs=payload["ratings"]
    if len(pairs)!=len(rows) or {r[0] for r in pairs}!=set(rows):
        raise ValueError("MISSING_OR_DUPLICATE_STRESS")
    out=[]
    for cid,sha,heard in pairs:
        r=rows[cid]
        if sha!=r["sha256"] or heard not in ["?","X",*map(str,range(1,len(r["options"])+1))]:
            raise ValueError("STRESS_IDENTITY_OR_VALUE")
        result="uncertain" if heard=="?" else "lexical_error" if heard=="X" else "correct" if int(heard)==r["expected"] else "wrong_stress"
        out.append({**r,"heard":heard,"result":result})
    qm=quality_manifest
    if qm["test"]!="CPU-QUALITY-01" or qm["model"]!=payload["model"] or qm["workflow_run"]!=payload["quality_run"]:
        raise ValueError("WRONG_QUALITY_RUN")
    qs={"Q"+s["id"]:s for s in qm["samples"]}
    fields=["lexical","pace","natural","voice","pause"]
    if payload["quality_fields"]!=fields or len(qs)!=2 or len(payload["quality"])!=2 or {r[0] for r in payload["quality"]}!=set(qs):
        raise ValueError("QUALITY_INVENTORY")
    q=[]
    for cid,sha,*values in payload["quality"]:
        if sha!=qs[cid]["sha256"] or len(values)!=len(fields):
            raise ValueError("QUALITY_IDENTITY")
        q.append({"id":cid,"sha256":sha,"ratings":{k:controls["quality_mapping"][k][v] for k,v in zip(fields,values)}})
    from collections import Counter
    return {"stress":dict(Counter(r["result"] for r in out)),"by_split":{k:dict(Counter(r["result"] for r in out if r["split"]==k)) for k in ("development","heldout")},"rows":out,"quality":q,"release_ready":False}
if __name__=="__main__":
    print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text()),json.loads(C.read_text()),json.loads(Path(sys.argv[2]).read_text())),ensure_ascii=False,indent=2))
