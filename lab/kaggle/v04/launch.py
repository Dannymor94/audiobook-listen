"""Public fixture pipeline. Dry-run default; execution requires external reviewed CAS submitter."""
import argparse,sys,tempfile,os,time
from pathlib import Path
from core import *
from checkpoint import pack
from supervisor import supervise
from runtime_bundle import verify_runtime

# Measured timings are still required; these are conservative hard caps.
STAGE_CAPS={"runtime":60,"model":110,"worker":300}
CHILD_TIMEOUT=510
PROVIDER_TIMEOUT=600

def stage_budget(stage,started,clock=time.monotonic):
    remaining=CHILD_TIMEOUT-20-(clock()-started)
    require(remaining>0,"STAGE_BUDGET_EXHAUSTED")
    return min(STAGE_CAPS[stage],remaining)

def contract():
    return {"scope":"public_fixture","default":"audit","gpu_count":2,"worker_gpu_count":1,"provider_timeout":PROVIDER_TIMEOUT,"child_timeout":CHILD_TIMEOUT,"stage_caps":STAGE_CAPS,"prepared_runtime_required":True,"max_chunks":1,"dtype":"float32","release_ready":False,"private_data":False}
def prepare_resume(input_root,tmp,source=None,plan_sha=None,archive_sha=None,runtime_source=None):
    """Stage only one controller-pinned public checkpoint; reject other inputs."""
    from api_plan import verify_download
    input_root,tmp=Path(input_root),Path(tmp)
    require(input_root.is_dir() and not input_root.is_symlink(),"INPUT_ROOT_REQUIRED")
    entries=list(input_root.iterdir())
    if runtime_source is not None:
        require(isinstance(runtime_source,str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,100}",runtime_source),"RUNTIME_SOURCE")
        runtime=input_root/runtime_source
        require(runtime in entries and runtime.is_dir() and not runtime.is_symlink(),"RUNTIME_SOURCE_MISSING")
        entries.remove(runtime)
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

def worker_command(src,tmp,out,restore_sha=None,runtime=None,runtime_sha=None,expected_plan_sha=None,model_receipt_sha=None):
    args=[sys.executable,str(src/"gpu_worker.py"),"--runtime",str(runtime if runtime is not None else tmp/"runtime"),
          "--model",str(read_json(tmp/"model-path.json")["path"]),
          "--model-receipt",str(tmp/"model-receipt.json"),"--out",str(out),"--max-chunks","1"]
    if runtime_sha is not None:args+=["--runtime-sha",runtime_sha]
    if expected_plan_sha is not None:args+=["--expected-plan-sha",expected_plan_sha]
    if model_receipt_sha is not None:args+=["--model-receipt-sha",model_receipt_sha]
    if restore_sha is not None:
        args+=["--restore",str(tmp/"verified-resume"),"--restore-sha",restore_sha]
    return args

def execute_pipeline(tmp,out,restore_sha=None,runtime=None,runtime_sha=None,expected_plan_sha=None,model_receipt_sha=None):
    started=time.monotonic()
    require(runtime is not None and runtime_sha is not None,"PREPARED_RUNTIME_REQUIRED")
    require(all(isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) for x in (expected_plan_sha,model_receipt_sha)),"JOB_PINS_REQUIRED")
    if restore_sha is not None:
        require(re.fullmatch(r"[0-9a-f]{64}",restore_sha) and digest(inventory(tmp/"verified-resume"))==restore_sha,"RESTORE_DIGEST")
    require(Path("/dev/nvidia0").exists() and Path("/dev/nvidia1").exists(),"T4_ALLOCATION_REQUIRED")
    os.environ["PYTHONDONTWRITEBYTECODE"]="1"
    sys.dont_write_bytecode=True
    src=Path(__file__).parent
    # Verify a read-only mount in a bounded child; no pip, apt, or source build.
    stage_start=time.monotonic()
    subprocess.run([sys.executable,str(src/"runtime_bundle.py"),str(runtime),runtime_sha],check=True,timeout=stage_budget("runtime",started))
    print("STAGE_SECONDS runtime",time.monotonic()-stage_start,flush=True)
    receipt=tmp/"model-receipt.json"
    env=dict(os.environ,PYTHONPATH=str(runtime/"overlay"),PYTHONDONTWRITEBYTECODE="1")
    stage_start=time.monotonic()
    subprocess.run([sys.executable,str(src/"model_fetch.py"),str(tmp/"hf-cache"),str(receipt),str(tmp/"model-path.json")],check=True,timeout=stage_budget("model",started),env=env)
    require(digest(read_json(receipt))==model_receipt_sha,"EXPECTED_MODEL_RECEIPT_MISMATCH")
    print("STAGE_SECONDS model",time.monotonic()-stage_start,flush=True)
    stage_start=time.monotonic()
    subprocess.run(worker_command(src,tmp,out,restore_sha,runtime,runtime_sha,expected_plan_sha,model_receipt_sha),check=True,timeout=stage_budget("worker",started),env=env)
    print("STAGE_SECONDS worker",time.monotonic()-stage_start,flush=True)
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
    p=argparse.ArgumentParser();p.add_argument("--mode",choices=("audit","worker","public-gpu"),default="audit");p.add_argument("--tmp");p.add_argument("--out");p.add_argument("--resume-source");p.add_argument("--resume-plan-sha");p.add_argument("--resume-archive-sha");p.add_argument("--restore-sha");p.add_argument("--runtime-source");p.add_argument("--runtime-sha");p.add_argument("--expected-plan-sha");p.add_argument("--model-receipt-sha")
    a=p.parse_args()
    if a.mode=="audit":
        print("V04_AUDIT",json.dumps(contract(),sort_keys=True));return
    if a.mode=="worker":
        require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
        require(a.tmp and a.out,"WORKER_PATHS")
        require(not any((a.resume_source,a.resume_plan_sha,a.resume_archive_sha)),"WORKER_RESUME_ARGUMENTS")
        require(a.runtime_source and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,100}",a.runtime_source),"RUNTIME_SOURCE")
        execute_pipeline(Path(a.tmp),Path(a.out),a.restore_sha,Path("/kaggle/input")/a.runtime_source,a.runtime_sha,a.expected_plan_sha,a.model_receipt_sha);return
    require(os.environ.get("AUDIOBOOK_PUBLIC_GPU_ENTRY")=="reviewed-controller-only","SUBMISSION_DISABLED")
    require(Path("/kaggle/working").is_dir(),"KAGGLE_REQUIRED")
    require(a.restore_sha is None,"SUPERVISOR_RESTORE_ARGUMENT")
    require(a.runtime_source and a.runtime_sha and re.fullmatch(r"[0-9a-f]{64}",a.runtime_sha),"PREPARED_RUNTIME_REQUIRED")
    require(all(isinstance(x,str) and re.fullmatch(r"[0-9a-f]{64}",x) for x in (a.expected_plan_sha,a.model_receipt_sha)),"JOB_PINS_REQUIRED")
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
            argv=[sys.executable,__file__,"--mode","worker","--tmp",d,"--out",str(out),"--runtime-source",a.runtime_source,"--runtime-sha",a.runtime_sha,"--expected-plan-sha",a.expected_plan_sha,"--model-receipt-sha",a.model_receipt_sha]
            if restore_sha is not None:argv+=["--restore-sha",restore_sha]
            e=supervise(argv,out,CHILD_TIMEOUT)
        except Exception as exc:
            e={"worker_state":"UNKNOWN","failure":type(exc).__name__,"provider_stopped":False,
               "release_ready":False,"committed_chunks":0}
        e=export_checkpoint(out,target,e)
        if e["export_state"]=="EXPORTED":
            shutil.rmtree(recovery);syncdir(target)
        require(e["worker_state"]=="WORKER_EXIT_OK" and e["committed_chunks"]==prior_count+1 and
                e["export_state"]=="EXPORTED","PUBLIC_SMOKE_INCOMPLETE")
if __name__=="__main__":main()
