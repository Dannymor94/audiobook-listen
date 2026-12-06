"""Exploratory CTC candidate comparison on frozen posteriors, no model reload.
Phonetic prototypes below are simplified and NOT independently reviewed.
No acceptance or threshold fitting; never promote these to production."""
import hashlib,json,math,sys
from pathlib import Path
import numpy as np
from acoustic_baseline import summarize

REV="2c733782da5604684829819a5eb744c193fe9398"
# Explicit vowel-quality contrasts, approximate word-final/citation-form IPA.
# No conversion of arbitrary Russian spelling and no silent unknown-phone replacement.
H={
 "орган": [["o","r","ɡ","ə","n"],["ɐ","r","ɡ","a","n"]],
 "мука": [["m","u","k","ə"],["m","u","k","a"]],
 "полки": [["p","o","l","kʲ","i"],["p","ɐ","l","kʲ","i"]],
 "каталог": [["k","a","t","ə","l","ə","k"],["k","ɐ","t","a","l","ə","k"],["k","ə","t","ɐ","l","o","k"]],
 "договор": [["d","o","ɡ","ə","v","ə","r"],["d","ɐ","ɡ","o","v","ə","r"],["d","ə","ɡ","ɐ","v","o","r"]],
 "плачу": [["p","l","a","tʃ","u"],["p","l","ɐ","tʃ","u"]],
 "голоден": [["ɡ","o","l","ə","dʲ","ɪ","n"],["ɡ","ɐ","l","o","dʲ","ɪ","n"],["ɡ","ə","l","ɐ","dʲ","e","n"]],
 "торты": [["t","o","r","t","ɨ"],["t","ɐ","r","t","ɨ"]],
 "навык": [["n","a","v","ɨ","k"],["n","ɐ","v","ɨ","k"]],
}
# Candidate mapping is literal. Unsupported phones -> uncertainty.
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def likelihood(lp,ids,blank):
    ext=[blank]
    for i in ids:ext.extend([i,blank])
    prev=np.full(len(ext),-np.inf);prev[0]=lp[0,blank];prev[1]=lp[0,ids[0]]
    for frame in lp[1:]:
        nxt=np.full(len(ext),-np.inf)
        for j,k in enumerate(ext):
            v=prev[j]
            if j:v=np.logaddexp(v,prev[j-1])
            if j>1 and k!=blank and k!=ext[j-2]:v=np.logaddexp(v,prev[j-2])
            nxt[j]=v+frame[k]
        prev=nxt
    return float(np.logaddexp(prev[-1],prev[-2]))
def test():
    # one phone, two frames: paths [a,a],[blank,a],[a,blank]
    x=np.log(np.array([[.4,.6],[.3,.7]]))
    assert abs(math.exp(likelihood(x,[1],0))-(.6*.7+.4*.7+.6*.3))<1e-12
    assert likelihood(x,[1,1],0)==-np.inf
    print("CTC_SELFTEST_PASS",2)
def main():
    test()
    if "--selftest" in sys.argv:return
    src=Path("baseline")
    r=json.loads((src/"report.json").read_text())
    assert r["status"]=="MEASURED_DIAGNOSTIC" and r["recognizer_revision"]==REV and r["source_issue"]==4 and len(r["rows"])==28
    assert sha(Path("lab/session-01-result.json"))==r["input_hashes"]["labels"]
    vocabpath=Path("vocab.json")
    assert sha(vocabpath)==r["assets"]["vocab.json"]
    vocab=json.loads(vocabpath.read_text());blank=vocab["<pad>"]
    out=[]
    for row in r["rows"]:
        rec={k:row[k] for k in ("id","word","sha256","split","expected","heard")}
        rec.update(rank=None,conservative=None,reason="no_window_or_prototype")
        cand=H.get(row["word"])
        if row.get("posterior_sha256") and cand:
            f=src/(row["id"]+"-logprobs.npy")
            assert sha(f)==row["posterior_sha256"]
            lp=np.load(f,allow_pickle=False)
            assert lp.ndim==2 and lp.shape[1]==len(vocab) and np.isfinite(lp).all() and np.allclose(np.logaddexp.reduce(lp,axis=1),0,atol=1e-5)
            if any(p not in vocab or vocab[p]==blank for seq in cand for p in seq):
                rec["reason"]="unsupported_phone"
                rec["unsupported"]=sorted({p for seq in cand for p in seq if p not in vocab})
            else:
                ids=[[vocab[p] for p in seq] for seq in cand]
                assert len(cand)>=2 and len({tuple(x) for x in ids})==len(ids)
                scores=[likelihood(lp,x,blank)/len(lp) for x in ids]
                if all(math.isfinite(x) for x in scores):
                    order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))
                    margin=scores[order[0]]-scores[order[1]]
                    rec.update(scores=scores,margin=margin,rank=order[0]+1 if margin>1e-8 else None,reason="prototype_rank")
                    # Frozen diagnostic threshold, not calibrated or release-safe.
                    if margin>=.1 and scores[order[0]]>=-3:rec["conservative"]=order[0]+1
                else:rec["reason"]="nonfinite_candidate"
        out.append(rec)
        print("CTC_ROW",rec["id"],rec["reason"],rec["rank"],rec["conservative"],flush=True)
    metrics={k:summarize(out,k) for k in ("rank","conservative")}
    report={"status":"MEASURED_EXPLORATORY","source_run":47693339426,"source_report_sha256":sha(src/"report.json"),"recognizer_revision":REV,"vocab_sha256":sha(vocabpath),"hypotheses":H,"independently_reviewed":False,"release_ready":False,"metrics":metrics,"rows":out}
    Path("ctc-result.json").write_text(json.dumps(report,ensure_ascii=False,indent=2))
    print("CTC_READY",json.dumps(metrics),flush=True)
if __name__=="__main__":main()
