"""Diagnostic impulse and rhythm analysis on frozen V12 PCM, no acceptance."""
import json,sys,hashlib,wave,unittest
from pathlib import Path
import numpy as np
from core import require
def impulse(x,sr=24000):
    # A local discontinuity in the first difference; rank by absolute jump.
    d=np.abs(np.diff(x.astype(np.float64)))
    if not len(d):return []
    k=max(1,sr//100);result=[]
    # Distinct candidate positions. No inferred crackle label or tuned threshold.
    for i in np.argsort(d)[::-1]:
        t=(int(i)+1)/sr
        if any(abs(t-z["seconds"])<0.05 for z in result):continue
        neigh=d[max(0,i-k):min(len(d),i+k+1)]
        med=float(np.median(neigh))
        result.append({"seconds":t,"jump":float(d[i]),"local_median_jump":med,"ratio":float(d[i]/max(med,1e-5))})
        if len(result)==5:break
    return result
def anchor_gaps(word):
    # CTC emission positions only. Gaps are not phone durations.
    letters=word["letters"]
    return [{"from":a["letter"],"to":b["letter"],"seconds":round(b["start"]-a["start"],3)} for a,b in zip(letters,letters[1:])]
def main(root,evidence,out):
    base="tests/v12-cf/48707796782"
    m=json.loads((root/base/"manifest.json").read_text())
    e=json.loads(evidence.read_text())
    require(e["run"]==48817861252 and len(e["rows"])==len(m["samples"])==8,"SOURCE")
    by={r["case_id"]:r for r in m["samples"]};report=[]
    require(len(by)==8 and {r["id"] for r in e["rows"]}==set(by),"IDENTITY")
    for r in e["rows"]:
        s=by[r["id"]];p=root/base/s["audio"]
        require(hashlib.sha256(p.read_bytes()).hexdigest()==r["sha256"]==s["sha256"],"HASH")
        with wave.open(str(p),"rb") as f:
            require((f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,24000),"PCM")
            x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float64)/32768
        words=[]
        for w in r["words"]:
            if w["word"] in ("деревянная","приготовленная","пекаря","организму","по"):
                words.append({"word":w["word"],"anchor_gaps":anchor_gaps(w),"anchor_span":w["end"]-w["start"],"alignment":w["alignment"]})
        z={"id":r["id"],"sha256":r["sha256"],"impulse_candidates":impulse(x),"word_anchors":words}
        report.append(z);print("V12_WAVE_FEATURES",json.dumps(z,ensure_ascii=False),flush=True)
    out.write_text(json.dumps({"research_only":True,"release_authorized":False,"rows":report},ensure_ascii=False,indent=2))
class Tests(unittest.TestCase):
    def test_synthetic_impulse(self):
        x=np.sin(np.arange(24000)*2*np.pi*220/24000)*.1
        x[12000]=.9
        self.assertAlmostEqual(impulse(x)[0]["seconds"],.5,places=3)
    def test_regular_sine(self):
        x=np.sin(np.arange(24000)*2*np.pi*220/24000)*.1
        self.assertLess(impulse(x)[0]["jump"],.01)
    def test_anchor_not_duration(self):
        self.assertEqual(anchor_gaps({"letters":[{"letter":"а","start":.1},{"letter":"б","start":.3}]}),[{"from":"а","to":"б","seconds":.2}])
if __name__=="__main__":
    if sys.argv[1:]==["--test"]:unittest.main(argv=[sys.argv[0]])
    else:main(*map(Path,sys.argv[1:]))
