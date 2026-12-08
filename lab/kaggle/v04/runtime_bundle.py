"""Frozen public CPU-prepared runtime. No installation on GPU."""
import sys,platform,sysconfig,importlib.metadata as im
from pathlib import Path
from core import *

def abi():
    return {"python":sys.version.split()[0],"machine":platform.machine(),
            "platform":sys.platform,"soabi":sysconfig.get_config_var("SOABI"),
            "libc":list(platform.libc_ver())}

def verify_runtime(root,manifest_sha,actual_abi=None,base=None,which=shutil.which):
    root=Path(root)
    require(isinstance(manifest_sha,str) and re.fullmatch(r"[0-9a-f]{64}",manifest_sha),"RUNTIME_PIN_REQUIRED")
    files=inventory(root)
    require(files.get("runtime.json")==manifest_sha,"RUNTIME_MANIFEST_MISMATCH")
    m=read_json(root/"runtime.json")
    require(m["scope"]=="public_fixture" and m["ref_text_sha256"]==digest(REF_TEXT),"RUNTIME_SCOPE")
    require(m["abi"]==(abi() if actual_abi is None else actual_abi),"RUNTIME_ABI")
    if base is None:base={k:im.version(k) for k in ("torch","torchaudio")}
    require(m["base"]==base,"RUNTIME_BASE_STACK")
    require(which("sox"),"SYSTEM_SOX_REQUIRED")
    require(m["numpy"]==numpy_pin(sys.version_info),"RUNTIME_NUMPY")
    require(not any(k.endswith(".pyc") or "__pycache__" in Path(k).parts for k in m["overlay"]),"RUNTIME_BYTECODE")
    expected={"runtime.json":manifest_sha,"reference.wav":m["reference_sha256"],
              "requirements.lock":m["lock_sha256"]}
    expected.update({"overlay/"+k:v for k,v in m["overlay"].items()})
    require(files==expected,"RUNTIME_INVENTORY")
    require((root/"overlay").is_dir(),"RUNTIME_OVERLAY_REQUIRED")
    return m

def export_runtime(prepared,dst):
    prepared,dst=Path(prepared),Path(dst)
    require(not dst.exists(),"RUNTIME_EXPORT_EXISTS")
    m=read_json(prepared/"runtime.json")
    require(inventory(prepared/"overlay")==m["overlay"],"RUNTIME_SOURCE_CHANGED")
    dst.mkdir()
    for name in ("runtime.json","reference.wav","requirements.lock"):
        shutil.copyfile(prepared/name,dst/name)
    shutil.copytree(prepared/"overlay",dst/"overlay",symlinks=False)
    pin=sha(dst/"runtime.json")
    verify_runtime(dst,pin)
    return pin

if __name__=="__main__":
    require(len(sys.argv)==3,"RUNTIME_VERIFY_ARGUMENTS")
    verify_runtime(Path(sys.argv[1]),sys.argv[2])
    print("FROZEN_RUNTIME_VERIFIED",flush=True)
