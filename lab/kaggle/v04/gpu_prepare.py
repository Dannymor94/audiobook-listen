"""Shared public GPU preparation, bounded by outer supervisor. Never changes base torch stack."""
import sys,os,shutil,subprocess,platform,importlib.metadata as im
from pathlib import Path
from urllib.parse import urlparse
from core import *
from runtime_bundle import abi,export_runtime
def ensure_speaker(which=shutil.which,run=subprocess.run,euid=os.geteuid):
    speaker=which("espeak-ng") or which("espeak")
    if speaker and which("sox"):return speaker
    require(which("apt-get"),"APT_UNAVAILABLE")
    prefix=[] if euid()==0 else ["sudo","-n"]
    require(not prefix or which("sudo"),"NO_NONINTERACTIVE_PACKAGE_INSTALL")
    env=dict(os.environ,DEBIAN_FRONTEND="noninteractive")
    run(prefix+["apt-get","-o","Acquire::Retries=0","-o","Acquire::http::Timeout=20","-o","Acquire::https::Timeout=20","update"],check=True,timeout=120,env=env)
    run(prefix+["apt-get","-o","Acquire::Retries=0","-o","Acquire::http::Timeout=20","-o","Acquire::https::Timeout=20","install","-y","--no-install-recommends","espeak-ng","sox"],check=True,timeout=120,env=env)
    speaker=which("espeak-ng") or which("espeak")
    require(speaker and which("sox"),"MISSING_SYSTEM_AUDIO_TOOLS")
    return speaker
def prepare(root):
    root=Path(root);root.mkdir(exist_ok=False)
    speaker=ensure_speaker()
    subprocess.run([speaker,"-v","ru","-s","150","-w",str(root/"reference.wav"),REF_TEXT],check=True,timeout=30)
    ref_info=subprocess.check_output([speaker,"--version"],text=True,timeout=10).splitlines()[0]
    # Select a tested wheel family by Python ABI; no source build of NumPy.
    numpy_version=numpy_pin(sys.version_info)
    print("RUNTIME_TARGET",sys.version.split()[0],"numpy",numpy_version,flush=True)
    # Resolve only dependencies missing/different from the preinstalled CPU image.
    report=root/"resolution.json"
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
    if lock:subprocess.run([sys.executable,"-m","pip","install","--no-index","--find-links",str(wheelhouse),"--require-hashes","--no-deps","--no-compile","--target",str(overlay),"-r",str(root/"requirements.lock")],check=True,timeout=240)
    receipt={"scope":"public_fixture","abi":abi(),"reference_sha256":sha(root/"reference.wav"),"ref_text_sha256":digest(REF_TEXT),"speaker":ref_info,"numpy":numpy_version,"overlay":inventory(overlay),"lock_sha256":sha(root/"requirements.lock"),"base":{k:im.version(k) for k in ("torch","torchaudio")}}
    write_json(root/"runtime.json",receipt)
    return overlay
if __name__=="__main__":
    require(len(sys.argv)==3,"CPU_PREP_AND_EXPORT_PATHS_REQUIRED")
    prepare(Path(sys.argv[1]))
    print("RUNTIME_MANIFEST_SHA256",export_runtime(Path(sys.argv[1]),Path(sys.argv[2])),flush=True)
