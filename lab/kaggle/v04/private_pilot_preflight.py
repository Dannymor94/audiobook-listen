"""Read-only local author pilot readiness. No model loads, network, or synthesis."""
import argparse,hashlib,json,os,re,sys,tempfile,unittest,wave
from pathlib import Path
from core import MODEL as BASE,REV as BASE_REV
from stress_cf_fetch import MODEL as CF,REV as CF_REV,NAMES
def require(ok,code):
    if not ok:raise ValueError(code)
def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def outside_git(p):
    return not any((d/".git").exists() for d in (p,*p.parents))
def check_ref(wav,txt):
    wav=wav.resolve(strict=True);txt=txt.resolve(strict=True)
    require(wav.is_file() and txt.is_file() and outside_git(wav) and outside_git(txt),"PRIVATE_INPUT_OUTSIDE_GIT_REQUIRED")
    require(txt.stat().st_size<=65536,"TRANSCRIPT_SIZE")
    text=txt.read_text(encoding="utf-8").strip()
    require(len(text)>=20,"REFERENCE_TRANSCRIPT")
    with wave.open(str(wav),"rb") as f:
        n=f.getnframes();rate=f.getframerate()
        require(f.getnchannels()==1 and f.getsampwidth()==2 and rate in (16000,22050,24000,44100,48000),"REF_PCM")
        require(3<=n/rate<=30,"REF_DURATION_3_30S")
        pcm=f.readframes(n)
        require(len(pcm)==n*2 and any(pcm),"REF_NONEMPTY")
    return {"seconds":round(n/rate,3),"sample_rate":rate,"audio_sha256":digest(wav),"text_sha256":digest(txt)}
def check_model(root,receipt,model,revision):
    root=root.resolve(strict=True);m=json.loads(receipt.read_text())
    require(m["model"]==model and m["revision"]==revision,"MODEL_REVISION")
    files=m["files"];require(set(files)==NAMES,"FILE_SET")
    require({p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}==set(files),"MODEL_INVENTORY")
    for n,e in files.items():
        p=root/n;require(p.stat().st_size==e["size"] and digest(p)==e["sha256"],"MODEL_HASH")
    return {"model":model,"revision":revision,"receipt_sha256":digest(receipt)}
def check_output(p):
    p=p.resolve();require(outside_git(p),"OUTPUT_OUTSIDE_GIT_REQUIRED")
    require(not p.exists(),"OUTPUT_ALREADY_EXISTS")
    require(p.parent.is_dir() and os.access(p.parent,os.W_OK),"OUTPUT_PARENT")
def main():
    a=argparse.ArgumentParser(description=__doc__)
    for k in ("reference","transcript","base-dir","base-receipt","cf-dir","cf-receipt","output-dir"):a.add_argument("--"+k,type=Path,required=True)
    x=a.parse_args()
    require(not os.environ.get("GITHUB_ACTIONS"),"LOCAL_ONLY")
    check_output(x.output_dir)
    ref=check_ref(x.reference,x.transcript)
    base=check_model(x.base_dir,x.base_receipt,BASE,BASE_REV)
    cf=check_model(x.cf_dir,x.cf_receipt,CF,CF_REV)
    # No private content, paths or hashes are printed. No file is written.
    print(json.dumps({"preflight":"PASS","reference_seconds":ref["seconds"],"reference_rate":ref["sample_rate"],"models":[base["model"],cf["model"]],"render_authorized":False}))
class Tests(unittest.TestCase):
    def test_output_git_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/".git").mkdir()
            with self.assertRaisesRegex(ValueError,"OUTPUT_OUTSIDE_GIT"):check_output(p/"out")
    def test_output_existing_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,"OUTPUT_ALREADY_EXISTS"):check_output(Path(d))
    def test_reference(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);w=p/"a.wav";t=p/"a.txt";t.write_text("Это синтетический тестовый образец.")
            with wave.open(str(w),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(b"\x01\x00"*48000)
            self.assertEqual(check_ref(w,t)["seconds"],3)
    def test_bad_reference(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);w=p/"a.wav";t=p/"a.txt";t.write_text("Это синтетический тестовый образец.")
            with wave.open(str(w),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(b"\x00\x00"*48000)
            with self.assertRaisesRegex(ValueError,"REF_NONEMPTY"):check_ref(w,t)
if __name__=="__main__":
    if sys.argv[1:]==["--test"]:unittest.main(argv=[sys.argv[0]])
    else:main()
