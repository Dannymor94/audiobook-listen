"""CPU-only public bundle preparation, no author data. Run in fresh CPU Kaggle session."""
import sys,os,shutil,subprocess,platform,importlib.metadata as im
from pathlib import Path
from urllib.parse import urlparse
from core import *
def ensure_speaker(which=shutil.which,run=subprocess.run,euid=os.geteuid):
    speaker=which("espeak-ng") or which("espeak")
    if speaker:return speaker
    require(which("apt-get"),"APT_UNAVAILABLE")
    prefix=[] if euid()==0 else ["sudo","-n"]
    require(not prefix or which("sudo"),"NO_NONINTERACTIVE_PACKAGE_INSTALL")
    env=dict(os.environ,DEBIAN_FRONTEND="noninteractive")
    run(prefix+["apt-get","-o","Acquire::Retries=0","-o","Acquire::http::Timeout=20","-o","Acquire::https::Timeout=20","update"],check=True,timeout=120,env=env)
    run(prefix+["apt-get","-o","Acquire::Retries=0","-o","Acquire::http::Timeout=20","-o","Acquire::https::Timeout=20","install","-y","--no-install-recommends","espeak-ng"],check=True,timeout=120,env=env)
    speaker=which("espeak-ng") or which("espeak")
    require(speaker,"MISSING_ESPEAK_AFTER_INSTALL")
    return speaker
def stage_root(parent):
    parent=Path(parent)
    final=parent/"public-bundle-v03"
    require(not final.is_symlink(),"INVALID_BUNDLE_ROOT")
    if final.exists():
        require(final.is_dir(),"INVALID_BUNDLE_ROOT")
        if (final/"bundle.json").exists():
            verify_bundle(final,sha(final/"bundle.json"))
            print("BUNDLE_EXISTS",final,sha(final/"bundle.json"),flush=True)
            return None,final
        # Retain earlier incomplete output (including the old empty directory).
        require(not any(p.is_symlink() for p in final.rglob("*")),"UNSAFE_PARTIAL")
        archived=Path(tempfile.mkdtemp(prefix=".failed-bundle-v03-",dir=parent))
        archived.rmdir()
        os.rename(final,archived)
        print("PREVIOUS_PARTIAL_PRESERVED",archived,flush=True)
    return Path(tempfile.mkdtemp(prefix=".building-bundle-v03-",dir=parent)),final
def main():
    require(not Path("/dev/nvidia0").exists(),"CPU_ONLY")
    require(not any(Path("/kaggle/input").iterdir()),"DETACH_ALL_INPUTS")
    # Resolve missing system dependency before any model download.
    speaker=ensure_speaker()
    root,final=stage_root("/kaggle/working")
    if root is None:return
    print("SPEAKER_READY",speaker,flush=True)
    subprocess.run([speaker,"-v","ru","-s","150","-w",str(root/"reference.wav"),REF_TEXT],check=True,timeout=30)
    ref_info=subprocess.check_output([speaker,"--version"],text=True,timeout=10).splitlines()[0]
    # Select a tested wheel family by Python ABI; no source build of NumPy.
    numpy_version=numpy_pin(sys.version_info)
    print("RUNTIME_TARGET",sys.version.split()[0],"numpy",numpy_version,flush=True)
    # Resolve only dependencies missing/different from the preinstalled CPU image.
    report=root.parent/(root.name+"-resolution.json")
    subprocess.run([sys.executable,"-m","pip","install","--dry-run","--only-binary=:all:","--no-binary=sox","--report",str(report),"qwen-tts==0.1.1","transformers==4.57.3","numpy=="+numpy_version,"soundfile==0.13.1","sox==1.5.0"],check=True,timeout=240)
    entries=read_json(report)["install"]
    wheelhouse=root/"wheels";wheelhouse.mkdir()
    lock=[];resolved={}
    import urllib.request
    for e in entries:
        name=e["metadata"]["name"];v=e["metadata"]["version"];norm=name.lower().replace("_","-")
        require(norm not in ("torch","torchaudio","torchvision","triton") and not norm.startswith("nvidia-"),"BASE_CUDA_STACK_CHANGE")
        d=e["download_info"];u=d["url"];parsed=urlparse(u);h=d["archive_info"]["hashes"]["sha256"]
        require(parsed.scheme=="https" and parsed.hostname=="files.pythonhosted.org" and re.fullmatch("[0-9a-f]{64}",h),"WHEEL_ORIGIN")
        fn=Path(parsed.path).name
        source_sox=norm=="sox" and v=="1.5.0" and fn=="sox-1.5.0.tar.gz"
        require(fn.endswith(".whl") or source_sox,"WHEEL_REQUIRED")
        p=wheelhouse/fn;require(not p.exists(),"WHEEL_COLLISION")
        with urllib.request.urlopen(u,timeout=30) as src,p.open("xb") as dst:shutil.copyfileobj(src,dst)
        require(sha(p)==h,"WHEEL_HASH")
        if source_sox:
            # Only this exact package may be built; PyPI-reported sdist hash
            # has been verified. No build-time network/dependency resolution.
            subprocess.run([sys.executable,"-m","pip","wheel","--no-deps","--no-index","--no-build-isolation","--wheel-dir",str(wheelhouse),str(p)],check=True,timeout=120)
            built=list(wheelhouse.glob("sox-1.5.0-*.whl"))
            require(len(built)==1,"SOX_WHEEL_BUILD")
            (root/"sox-build-receipt.json").write_text(json.dumps({"sdist_sha256":h,"wheel_sha256":sha(built[0]),"wheel":built[0].name,"setuptools":im.version("setuptools"),"wheel_tool":im.version("wheel")}))
            h=sha(built[0]);p.unlink()
        lock.append(f"{name}=={v} --hash=sha256:{h}")
        resolved[norm]=v
    (root/"requirements.lock").write_text("\n".join(sorted(lock))+"\n")
    overlay=root/"overlay";overlay.mkdir()
    if lock:subprocess.run([sys.executable,"-m","pip","install","--no-index","--find-links",str(wheelhouse),"--require-hashes","--no-deps","--target",str(overlay),"-r",str(root/"requirements.lock")],check=True,timeout=240)
    # Test import in fresh CPU process; don't mutate base interpreter.
    env=dict(os.environ,PYTHONPATH=str(overlay),HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
    probe="import torch,numpy,soundfile,qwen_tts,transformers; import importlib.metadata as m; assert m.version('qwen-tts')=='0.1.1'; assert m.version('transformers')=='4.57.3'; assert m.version('numpy')=="+repr(numpy_version)+"; print('CPU_IMPORT_PASS')"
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
    m={"policy":POLICY,"model":MODEL,"revision":REV,"ref_text_sha256":digest(REF_TEXT),"ref_generator":ref_info,"python":sys.version.split()[0],"machine":platform.machine(),"base":base,"numpy_version":numpy_version,"resolved_overlay":resolved,"dependency_closure":deps,"files":inventory(root)}
    write_json(root/"bundle.json",m)
    verify_bundle(root,sha(root/"bundle.json"))
    require(not final.exists(),"BUNDLE_TARGET_EXISTS")
    os.rename(root,final);syncdir(final.parent)
    verify_bundle(final,sha(final/"bundle.json"))
    print("BUNDLE_READY",final,sha(final/"bundle.json"),flush=True)
if __name__=="__main__":main()
