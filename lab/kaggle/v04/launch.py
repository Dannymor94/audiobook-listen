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
def export_checkpoint(out,target,e):
    """Export a verified voice-only or audio checkpoint; always attempt receipt."""
    out,target=Path(out),Path(target)
    e=dict(e);e["export_state"]="NO_CHECKPOINT"
    try:
        if out.is_dir():
            plan=read_json(out/"plan/plan.json")
            voice,done=scan(out,plan)
            e["committed_chunks"]=len(done)
            if voice is not None:
                r=pack(out,target/"checkpoint.zip",plan)
                write_json(target/"checkpoint-receipt.json",r)
                write_json(target/"plan.json",plan)
                e["export_state"]="EXPORTED"
            else:e["export_state"]="NO_VOICE"
        return e
    except Exception as exc:
        e["export_state"]="EXPORT_FAILED"
        e["export_failure"]=type(exc).__name__
        raise
    finally:
        write_json(target/"supervisor-receipt.json",e)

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
    # Persist only small checkpoint staging; never persist weights/wheelhouse.
    # A provider hard kill may still prevent output publication.
    names=("checkpoint.zip","checkpoint.part","checkpoint-receipt.json",
           "supervisor-receipt.json","plan.json",".v04-recovery")
    require(not any((target/n).exists() or (target/n).is_symlink() for n in names),"OUTPUT_TARGET_EXISTS")
    recovery=target/".v04-recovery";recovery.mkdir()
    out=recovery/"checkpoint"
    with tempfile.TemporaryDirectory(prefix="qwen-v04-",dir="/tmp") as d:
        try:
            e=supervise([sys.executable,__file__,"--mode","worker","--tmp",d,"--out",str(out)],out,510)
        except Exception as exc:
            e={"worker_state":"UNKNOWN","failure":type(exc).__name__,"provider_stopped":False,
               "release_ready":False,"committed_chunks":0}
        e=export_checkpoint(out,target,e)
        if e["export_state"]=="EXPORTED":
            shutil.rmtree(recovery);syncdir(target)
        require(e["worker_state"]=="WORKER_EXIT_OK" and e["committed_chunks"]==1 and
                e["export_state"]=="EXPORTED","PUBLIC_SMOKE_INCOMPLETE")
if __name__=="__main__":main()
