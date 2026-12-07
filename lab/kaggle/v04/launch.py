"""Public fixture pipeline. Dry-run default; execution requires external reviewed CAS submitter."""
import argparse,sys,tempfile,os,time
from pathlib import Path
from core import *
from checkpoint import pack
from supervisor import supervise
def contract():
    return {"scope":"public_fixture","default":"audit","gpu_count":2,"worker_gpu_count":1,"provider_timeout":600,"child_timeout":510,"max_chunks":1,"dtype":"float32","release_ready":False,"private_data":False}
def execute_pipeline(tmp,out):
    require(Path("/kaggle/input").is_dir() and not any(Path("/kaggle/input").iterdir()),"NO_INPUTS")
    require(Path("/dev/nvidia0").exists() and Path("/dev/nvidia1").exists(),"T4_ALLOCATION_REQUIRED")
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    sys.dont_write_bytecode=True
    src=Path(__file__).parent;runtime=tmp/"runtime"
    # All stages share outer 510s watchdog; no independent retry or CPU fallback.
    # Children must inherit the outer supervisor process group.
    subprocess.run([sys.executable,str(src/"gpu_prepare.py"),str(runtime)],check=True,timeout=180)
    receipt=tmp/"model-receipt.json"
    env=dict(os.environ,PYTHONPATH=str(runtime/"overlay"),PYTHONDONTWRITEBYTECODE="1")
    subprocess.run([sys.executable,str(src/"model_fetch.py"),str(tmp/"hf-cache"),str(receipt),str(tmp/"model-path.json")],check=True,timeout=120,env=env)
    model=read_json(tmp/"model-path.json")["path"]
    subprocess.run([sys.executable,str(src/"gpu_worker.py"),"--runtime",str(runtime),"--model",str(model),"--model-receipt",str(receipt),"--out",str(out),"--max-chunks","1"],check=True,timeout=300,env=env)
def main():
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("audit","worker","public-gpu"),default="audit");p.add_argument("--tmp");p.add_argument("--out")
    a=p.parse_args()
    if a.mode=="audit":
        print("V04_AUDIT",json.dumps(contract(),sort_keys=True));return
    if a.mode=="worker":
        require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
        require(a.tmp and a.out,"WORKER_PATHS")
        execute_pipeline(Path(a.tmp),Path(a.out));return
    require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
    require(Path("/kaggle/working").is_dir(),"KAGGLE_REQUIRED")
    target=Path("/kaggle/working")
    # Weights and wheelhouse outside persisted output.
    with tempfile.TemporaryDirectory(prefix="qwen-v04-",dir="/tmp") as d:
        tmp=Path(d);out=tmp/"checkpoint"
        e=supervise([sys.executable,__file__,"--mode","worker","--tmp",d,"--out",str(out)],out,510)
        if e["committed_chunks"]:
            plan=read_json(out/"plan/plan.json")
            r=pack(out,target/"checkpoint.zip",plan)
            write_json(target/"checkpoint-receipt.json",r);write_json(target/"plan.json",plan)
        write_json(target/"supervisor-receipt.json",e)
        require(e["worker_state"]=="WORKER_EXIT_OK" and e["committed_chunks"]==1,"PUBLIC_SMOKE_INCOMPLETE")
if __name__=="__main__":main()
