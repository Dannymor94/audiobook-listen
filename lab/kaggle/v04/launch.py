"""Public fixture pipeline. Dry-run default; execution requires external reviewed CAS submitter."""
import argparse,sys,tempfile,os,time
from pathlib import Path
from core import *
from checkpoint import pack
from supervisor import supervise
def contract():
    return {"scope":"public_fixture","default":"audit","gpu_count":2,"worker_gpu_count":1,"provider_timeout":600,"child_timeout":510,"max_chunks":1,"dtype":"float32","release_ready":False,"private_data":False}
def prepare_resume(input_root,tmp,source=None,plan_sha=None,archive_sha=None):
    """Stage only one controller-pinned public checkpoint; reject other inputs."""
    from api_plan import verify_download
    input_root,tmp=Path(input_root),Path(tmp)
    require(input_root.is_dir() and not input_root.is_symlink(),"INPUT_ROOT_REQUIRED")
    entries=list(input_root.iterdir())
    if source is None:
        require(plan_sha is None and archive_sha is None and not entries,"NO_INPUTS")
        return None,0
    require(isinstance(source,str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,100}",source),"RESUME_SOURCE")
    require(isinstance(plan_sha,str) and re.fullmatch(r"[0-9a-f]{64}",plan_sha)
            and isinstance(archive_sha,str) and re.fullmatch(r"[0-9a-f]{64}",archive_sha),"RESUME_PINS_REQUIRED")
    folder=input_root/source
    require(entries==[folder] and folder.is_dir() and not folder.is_symlink(),"RESUME_INPUT_INVENTORY")
    require(sha(folder/"checkpoint.zip")==archive_sha,"RESUME_ARCHIVE_MISMATCH")
    staged=tmp/"verified-resume"
    result=verify_download(folder,plan_sha,staged)
    require(result["checkpoint_sha256"]==archive_sha,"RESUME_ARCHIVE_MISMATCH")
    count=result["committed_chunks"]
    require(0<=count<len(PHRASES),"RESUME_ALREADY_COMPLETE")
    return digest(inventory(staged)),count

def worker_command(src,tmp,out,restore_sha=None):
    args=[sys.executable,str(src/"gpu_worker.py"),"--runtime",str(tmp/"runtime"),
          "--model",str(read_json(tmp/"model-path.json")["path"]),
          "--model-receipt",str(tmp/"model-receipt.json"),"--out",str(out),"--max-chunks","1"]
    if restore_sha is not None:
        args+=["--restore",str(tmp/"verified-resume"),"--restore-sha",restore_sha]
    return args

def execute_pipeline(tmp,out,restore_sha=None):
    if restore_sha is None:
        require(Path("/kaggle/input").is_dir() and not any(Path("/kaggle/input").iterdir()),"NO_INPUTS")
    else:
        require(re.fullmatch(r"[0-9a-f]{64}",restore_sha) and digest(inventory(tmp/"verified-resume"))==restore_sha,"RESTORE_DIGEST")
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
    subprocess.run(worker_command(src,tmp,out,restore_sha),check=True,timeout=300,env=env)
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
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("audit","worker","public-gpu"),default="audit");p.add_argument("--tmp");p.add_argument("--out");p.add_argument("--resume-source");p.add_argument("--resume-plan-sha");p.add_argument("--resume-archive-sha");p.add_argument("--restore-sha")
    a=p.parse_args()
    if a.mode=="audit":
        print("V04_AUDIT",json.dumps(contract(),sort_keys=True));return
    if a.mode=="worker":
        require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
        require(a.tmp and a.out,"WORKER_PATHS")
        require(not any((a.resume_source,a.resume_plan_sha,a.resume_archive_sha)),"WORKER_RESUME_ARGUMENTS")
        execute_pipeline(Path(a.tmp),Path(a.out),a.restore_sha);return
    require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
    require(Path("/kaggle/working").is_dir(),"KAGGLE_REQUIRED")
    require(a.restore_sha is None,"SUPERVISOR_RESTORE_ARGUMENT")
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
            restore_sha,prior_count=prepare_resume(Path("/kaggle/input"),Path(d),a.resume_source,a.resume_plan_sha,a.resume_archive_sha)
            argv=[sys.executable,__file__,"--mode","worker","--tmp",d,"--out",str(out)]
            if restore_sha is not None:argv+=["--restore-sha",restore_sha]
            e=supervise(argv,out,510)
        except Exception as exc:
            e={"worker_state":"UNKNOWN","failure":type(exc).__name__,"provider_stopped":False,
               "release_ready":False,"committed_chunks":0}
        e=export_checkpoint(out,target,e)
        if e["export_state"]=="EXPORTED":
            shutil.rmtree(recovery);syncdir(target)
        require(e["worker_state"]=="WORKER_EXIT_OK" and e["committed_chunks"]==prior_count+1 and
                e["export_state"]=="EXPORTED","PUBLIC_SMOKE_INCOMPLETE")
if __name__=="__main__":main()
