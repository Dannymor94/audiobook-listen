"""Descriptive prosody analysis. No perceptual acceptance or learned thresholds."""
import hashlib,json,sys,wave,unittest
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
def describe(x,sr=24000):
    if sr!=24000 or x.ndim!=1 or len(x)<sr//10 or not np.isfinite(x).all():
        raise ValueError("PCM_CONTRACT")
    y=resample_poly(x,1,2);fs=12000
    n=480;hop=120;minlag=fs//400;maxlag=fs//65
    frames=[];pitch=[];energy=[]
    for i in range(0,len(y)-n+1,hop):
        a=y[i:i+n];rms=float(np.sqrt(np.mean(a*a)))
        energy.append(rms);z=a-a.mean()
        candidates=[]
        if rms>=0.003:
            for lag in range(minlag,maxlag+1):
                u=z[:-lag];v=z[lag:]
                den=float(np.linalg.norm(u)*np.linalg.norm(v))
                candidates.append(float(np.dot(u,v)/den) if den>1e-12 else 0.)
        best=None
        if candidates:
            peaks=[j for j in range(1,len(candidates)-1) if candidates[j]>=candidates[j-1] and candidates[j]>candidates[j+1]]
            if peaks:
                strength=max(candidates[j] for j in peaks)
                if strength>=.75:
                    j=next(j for j in peaks if candidates[j]>=max(.75,.92*strength))
                    best=fs/(j+minlag)
        frames.append({"t":(i+n/2)/fs,"rms":rms,"f0":best})
        if best is not None:pitch.append(best)
    if not frames:raise ValueError("FRAMES")
    # Only voiced frames; percentiles in semitones, not speaker-normalized judgments.
    st=12*np.log2(np.array(pitch)/100) if pitch else np.array([])
    db=20*np.log10(np.maximum(np.array(energy),1e-6))
    result={"seconds":len(x)/sr,"frames":len(frames),"voiced_fraction":len(pitch)/len(frames),
      "f0_median_hz":float(np.median(pitch)) if pitch else None,
      "f0_iqr_st":float(np.percentile(st,75)-np.percentile(st,25)) if len(st)>=10 else None,
      "f0_p90_p10_st":float(np.percentile(st,90)-np.percentile(st,10)) if len(st)>=10 else None,
      "energy_p90_p10_db":float(np.percentile(db,90)-np.percentile(db,10)),
      "quiet_frame_fraction":float(np.mean(np.array(energy)<.003))}
    return result,frames
def main(root,out):
    rows=[];contours=[]
    for v,run,n in (("v12",48707796782,8),("v13",48822707981,5)):
        base=root/f"tests/{v}-cf/{run}"
        m=json.loads((base/"manifest.json").read_text())
        ratings=json.loads((root/f"lab/ratings/{v}-{run}.json").read_text())
        if m["source_run"]!=run or ratings["source_run"]!=run or len(m["samples"])!=n:raise ValueError("SOURCE")
        by={x["id"]:x for x in ratings["ratings"]}
        for s in m["samples"]:
            p=base/s["audio"];h=hashlib.sha256(p.read_bytes()).hexdigest()
            if h!=s["sha256"]:raise ValueError("HASH")
            rating=by.get(s["id"])
            if rating and rating["sha256"]!=h:raise ValueError("RATING_HASH")
            with wave.open(str(p),"rb") as f:
                if (f.getnchannels(),f.getsampwidth(),f.getframerate())!=(1,2,24000):raise ValueError("PCM")
                x=np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").astype(np.float64)/32768
            features,frames=describe(x)
            row={"id":f"{v}-{s['id']}","case_id":s["case_id"],"sha256":h,**features,"human_quality":rating.get("quality") if rating else None,"human_note":rating.get("note") if rating else None}
            rows.append(row);contours.append({"id":row["id"],"sha256":h,"frames":frames})
            print("PROSODY_FEATURES",json.dumps(row,ensure_ascii=False),flush=True)
    if len(rows)!=13:raise ValueError("COUNT")
    out.mkdir(exist_ok=False)
    (out/"prosody.json").write_text(json.dumps({"research_only":True,"release_authorized":False,"rows":rows},ensure_ascii=False,indent=2))
    (out/"contours.json").write_text(json.dumps(contours,ensure_ascii=False))
class Tests(unittest.TestCase):
    def test_constant_tone(self):
        t=np.arange(24000)/24000
        a,_=describe(.1*np.sin(2*np.pi*180*t))
        self.assertAlmostEqual(a["f0_median_hz"],180,delta=4)
        self.assertLess(a["f0_p90_p10_st"],.5)
    def test_pitch_change(self):
        t=np.arange(24000)/24000
        a,_=describe(.1*np.sin(2*np.pi*(120*t+60*t*t)))
        self.assertGreater(a["f0_p90_p10_st"],5)
    def test_silence(self):
        a,_=describe(np.zeros(24000))
        self.assertEqual(a["voiced_fraction"],0)
        self.assertIsNone(a["f0_median_hz"])
    def test_invalid(self):
        with self.assertRaises(ValueError):describe(np.array([np.nan]*24000))
if __name__=="__main__":
    if sys.argv[1:]==["--test"]:unittest.main(argv=[sys.argv[0]])
    else:main(*map(Path,sys.argv[1:]))
