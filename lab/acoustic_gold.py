"""Score a detector against exact, human-rated audio. Never authorize release."""
import hashlib,json,sys,re
from pathlib import Path
VOWELS=set("аеёиоуыэюя")
ROOT=Path(__file__).resolve().parents[1]
def expected(mark):
    assert isinstance(mark,str) and mark.count("\u0301")==1
    i=mark.index("\u0301")
    assert i>0 and mark[i-1].lower() in VOWELS
    return sum(c.lower() in VOWELS for c in mark[:i])
def verify(gold,root=ROOT):
    assert gold["schema"]=="human-stress-gold-v1" and gold["scope"]=="public_fixture" and gold["split"]=="diagnostic_only"
    rows=gold["rows"]
    assert len(rows)==len({r["id"] for r in rows})==22
    assert len({r["sha256"] for r in rows})==22
    for r in rows:
        path=Path(r["audio"])
        assert not path.is_absolute() and ".." not in path.parts and path.suffix==".wav"
        assert path.parts[0]=="tests"
        assert (root/path).resolve().is_relative_to(root.resolve())
        assert hashlib.sha256((root/path).read_bytes()).hexdigest()==r["sha256"]
        assert r["expected_mark"].replace("\u0301","")==r["target"]
        assert 1<=expected(r["expected_mark"])<=sum(c in VOWELS for c in r["target"])
        assert r["human"] in ("correct","wrong")
        if r["alignment_scope"]=="full":
            assert isinstance(r["text"],str) and len(re.findall(r"(?<![а-яё])"+re.escape(r["target"])+r"(?![а-яё])",r["text"].lower()))==1
        else:
            assert r["alignment_scope"]=="excerpt" and r["text"] is None
    assert sum(r["human"]=="wrong" for r in rows)==8
    return rows
def score(gold,predictions,scope="full"):
    assert scope in ("full","excerpt")
    rows=[r for r in gold["rows"] if r["alignment_scope"]==scope]
    assert predictions["schema"]=="acoustic-stress-predictions-v1" and predictions["scope"]==scope
    p=predictions["rows"]
    assert len(p)==len({x["id"] for x in p})==len(rows)
    by={x["id"]:x for x in p}
    assert set(by)=={r["id"] for r in rows}
    counts={k:0 for k in ("true_accept","true_reject","false_accept","false_reject","abstain_correct","abstain_wrong")}
    detail=[]
    for r in rows:
        x=by[r["id"]]
        assert x["sha256"]==r["sha256"]
        vowel=x["observed_vowel"]
        if vowel is None:
            decision="abstain";key="abstain_"+r["human"]
        else:
            assert type(vowel) is int and 1<=vowel<=sum(c in VOWELS for c in r["target"])
            decision="correct" if vowel==expected(r["expected_mark"]) else "wrong"
            key=("true_" if decision==r["human"] else "false_")+("accept" if decision=="correct" else "reject")
        counts[key]+=1
        detail.append({"id":r["id"],"human":r["human"],"decision":decision,"observed_vowel":vowel,"expected_vowel":expected(r["expected_mark"])})
    return {"scope":scope,"samples":len(rows),"counts":counts,
            "coverage":(len(rows)-counts["abstain_correct"]-counts["abstain_wrong"])/len(rows),
            "false_accept_rate":counts["false_accept"]/sum(r["human"]=="wrong" for r in rows),
            "diagnostic_pass":counts["false_accept"]==0 and counts["true_accept"]>0 and counts["true_reject"]>0,
            "production_authorized":False,"details":detail}
def main():
    gold=json.loads((ROOT/"lab/ratings/acoustic-gold-v1.json").read_text())
    rows=verify(gold)
    print("GOLD_VERIFIED",len(rows),"FULL",sum(r["alignment_scope"]=="full" for r in rows),"WRONG",sum(r["human"]=="wrong" for r in rows))
    if len(sys.argv)>1:
        print(json.dumps(score(gold,json.loads(Path(sys.argv[1]).read_text()),sys.argv[2] if len(sys.argv)>2 else "full"),ensure_ascii=False,indent=2))
if __name__=="__main__":main()
