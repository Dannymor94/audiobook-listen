"""V10/V11 diagnostic scoring, not a production gate."""
import json,sys,hashlib
from pathlib import Path
from lexical_qc import compare
from core import require
V=set("аеёиоуыэюя")
TARGETS={
"v10":["за́мок","замо́к","мука́","му́ку","орга́н","о́рганом"],
"v11":["а́тлас","атла́с","плачу́","пла́чу","про́пасть","пропа́сть","по́лки","полки́","бе́лки","белки́","кварта́л","облегчи́ть","мука́","о́рганом"]}
SOURCES={"v10":48629726664,"v11":48645389437}
def load(root):
    gold=[]
    for v,marks in TARGETS.items():
        run=SOURCES[v];base=f"tests/{v}-cf/{run}"
        m=json.loads((root/base/"manifest.json").read_text())
        ratings=json.loads((root/f"lab/ratings/{v}-{run}.json").read_text())
        require(m["source_run"]==ratings["source_run"]==run and len(m["samples"])==len(ratings["ratings"])==len(marks),"MANIFEST")
        by={x["id"]:x for x in ratings["ratings"]}
        for x in m["samples"]:
            k=x["id"];mark=marks[k-1];label=by[k]
            require(x["sha256"]==label["sha256"] and label["stress"]=="correct","RATING")
            path=f"{base}/{x['audio']}"
            require(hashlib.sha256((root/path).read_bytes()).hexdigest()==x["sha256"],"AUDIO")
            gold.append({"id":f"{v}-{k}","audio":path,"sha256":x["sha256"],"target":mark.replace("\u0301",""),"text":x["text"],"expected":sum(c in V for c in mark.split("\u0301")[0]),"whisper_exact":x["exact_match"],"whisper_transcript":x["transcript"]})
    require(len(gold)==20 and len({x["id"] for x in gold})==20,"GOLD")
    return gold
def main(mode,root,path):
    g=load(root)
    if mode=="prepare":
        path.write_text(json.dumps({"scope":"full","rows":[{k:r[k] for k in ("id","audio","sha256","target","text")} for r in g]},ensure_ascii=False));return
    p=json.loads(path.read_text());by={x["id"]:x for x in p["rows"]}
    require(len(by)==len(p["rows"])==20 and set(by)=={x["id"] for x in g},"PREDICTIONS")
    rows=[]
    for r in g:
        x=by[r["id"]];require(x["sha256"]==r["sha256"],"HASH")
        obs=x["observed_vowel"]
        stress="abstain" if obs is None else "correct" if obs==r["expected"] else "wrong"
        hyp=x.get("ctc_transcript")
        ctc=compare(r["text"],hyp) if isinstance(hyp,str) and "<" not in hyp else None
        row={"id":r["id"],"sha256":r["sha256"],"stress":stress,"whisper_exact":r["whisper_exact"],"whisper_transcript":r["whisper_transcript"],"ctc_transcript":hyp,"ctc":ctc}
        rows.append(row);print("CF_CROSSCHECK_ROW",json.dumps(row,ensure_ascii=False),flush=True)
    summary={"stress_correct":sum(x["stress"]=="correct" for x in rows),"stress_wrong":sum(x["stress"]=="wrong" for x in rows),"stress_abstain":sum(x["stress"]=="abstain" for x in rows),"ctc_exact":sum(bool(x["ctc"] and x["ctc"]["exact_match"]) for x in rows),"both_asr_exact":sum(bool(x["whisper_exact"] and x["ctc"] and x["ctc"]["exact_match"]) for x in rows),"whisper_disagreements_ctc_exact":sum(bool(not x["whisper_exact"] and x["ctc"] and x["ctc"]["exact_match"]) for x in rows),"release_authorized":False}
    print("CF_CROSSCHECK_SUMMARY",json.dumps(summary),flush=True)
    path.with_name("crosscheck.json").write_text(json.dumps({"summary":summary,"rows":rows},ensure_ascii=False,indent=2))
if __name__=="__main__":main(sys.argv[1],Path(sys.argv[2]),Path(sys.argv[3]))
