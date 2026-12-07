"""CPU-only public bundle preparation, no author data. Run in fresh CPU Kaggle session."""
import sys,os,shutil,subprocess,platform,importlib.metadata as im
from pathlib import Path
from urllib.parse import urlparse
from core import *
def main():
    require(not Path("/dev/nvidia0").exists(),"CPU_ONLY")
    require(not any(Path("/kaggle/input").iterdir()),"DETACH_ALL_INPUTS")
    root=Path("/kaggle/working/public-bundle-v03")
    require(not root.exists(),"NEW_BUNDLE_REQUIRED")
    root.mkdir()
    speaker=shutil.which("espeak-ng") or shutil.which("espeak")
    require(speaker,"MISSING_ESPEAK")
    subprocess.run([speaker,"-v","ru","-s","150","-w",str(root/"reference.wav"),REF_TEXT],check=True,timeout=30)
    ref_info=subprocess.check_output([speaker,"--version"],text=True,timeout=10).splitlines()[0]
    # Resolve only dependencies missing/different from the preinstalled CPU image.
    report=root.parent/"resolution-v03.json"
    subprocess.run([sys.executable,"-m","pip","install","--dry-run","--only-binary=:all:","--report",str(report),"qwen-tts==0.1.1","transformers==4.57.3","numpy==1.26.4","soundfile==0.13.1"],check=True,timeout=240)
    entries=read_json(report)["install"]
    wheelhouse=root/"wheels";wheelhouse.mkdir()
    lock=[];resolved={}
    import urllib.request
    for e in entries:
        name=e["metadata"]["name"];v=e["metadata"]["version"];norm=name.lower().replace("_","-")
        require(norm not in ("torch","torchaudio","torchvision","triton") and not norm.startswith("nvidia-"),"BASE_CUDA_STACK_CHANGE")
        d=e["download_info"];u=d["url"];parsed=urlparse(u);h=d["archive_info"]["hashes"]["sha256"]
        require(parsed.scheme=="https" and parsed.hostname=="files.pythonhosted.org" and re.fullmatch("[0-9a-f]{64}",h),"WHEEL_ORIGIN")
        fn=Path(parsed.path).name;require(fn.endswith(".whl"),"WHEEL_REQUIRED")
        p=wheelhouse/fn;require(not p.exists(),"WHEEL_COLLISION")
        with urllib.request.urlopen(u,timeout=30) as src,p.open("xb") as dst:shutil.copyfileobj(src,dst)
        require(sha(p)==h,"WHEEL_HASH")
        lock.append(f"{name}=={v} --hash=sha256:{h}")
        resolved[norm]=v
    (root/"requirements.lock").write_text("\n".join(sorted(lock))+"\n")
    overlay=root/"overlay";overlay.mkdir()
    if lock:subprocess.run([sys.executable,"-m","pip","install","--no-index","--find-links",str(wheelhouse),"--require-hashes","--no-deps","--target",str(overlay),"-r",str(root/"requirements.lock")],check=True,timeout=240)
    # Test import in fresh CPU process; don't mutate base interpreter.
    env=dict(os.environ,PYTHONPATH=str(overlay),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
    probe="import torch,numpy,soundfile,qwen_tts,transformers; import importlib.metadata as m; assert m.version('qwen-tts')=='0.1.1'; assert m.version('transformers')=='4.57.3'; assert m.version('numpy')=='1.26.4'; print('CPU_IMPORT_PASS')"
    subprocess.run([sys.executable,"-c",probe],env=env,check=True,timeout=90)
    deps=json.loads(subprocess.check_output([sys.executable,str(Path(__file__).parent/"dependency_inventory.py")],env=env,text=True,timeout=60))
    from huggingface_hub import snapshot_download
    snap=Path(snapshot_download(MODEL,revision=REV,allow_patterns=["*.json","*.safetensors","*.txt","*.model"],max_workers=2))
    require(snap.name==REV,"MODEL_REVISION")
    shutil.copytree(snap,root/"model",symlinks=False)
    # Do not keep duplicate wheels in output; installed overlay and lock are frozen.
    shutil.rmtree(wheelhouse)
    # Python packages may create pycache on import; all retained files are hashed.
    base={k:im.version(k) for k in ("torch","torchaudio")}
    m={"policy":POLICY,"model":MODEL,"revision":REV,"ref_text_sha256":digest(REF_TEXT),"ref_generator":ref_info,"python":sys.version.split()[0],"machine":platform.machine(),"base":base,"resolved_overlay":resolved,"dependency_closure":deps,"files":inventory(root)}
    write_json(root/"bundle.json",m)
    verify_bundle(root,sha(root/"bundle.json"))
    print("BUNDLE_READY",root,sha(root/"bundle.json"),flush=True)
if __name__=="__main__":main()
