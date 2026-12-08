"""Prepare immutable private job metadata; never execute a provider push."""
from pathlib import Path
import re
from core import require,write_json,sha,digest,inventory,read_json
from checkpoint import unpack
def prepare(folder,account,slug,script,script_sha,reservation):
    folder,script=Path(folder),Path(script)
    require(re.fullmatch("[a-z0-9_-]+",account) and re.fullmatch("audiobook-public-v04-[a-z0-9-]+",slug),"JOB_ID")
    require(sha(script)==script_sha,"CODE_IDENTITY")
    require(reservation["state"]=="SUBMITTING" and reservation["account"]==account and reservation["slug"]==slug,"RESERVATION_IDENTITY")
    require(reservation["data_class"]=="public_fixture" and reservation["code_sha256"]==script_sha,"RESERVATION_SCOPE")
    require(reservation["accelerator"]=="NvidiaTeslaT4" and reservation["timeout_seconds"]==600 and reservation["reserved_seconds"]==1200,"RESERVATION_BOUND")
    require(re.fullmatch("[0-9a-f]{64}",reservation["ledger_tip"]),"LEDGER_TIP")
    require(not folder.exists(),"FRESH_JOB_FOLDER")
    folder.mkdir();(folder/"pilot.py").write_bytes(script.read_bytes())
    meta={"id":account+"/"+slug,"title":slug,"code_file":"pilot.py","language":"python","kernel_type":"script","is_private":True,"enable_gpu":True,"enable_tpu":False,"enable_internet":True,"dataset_sources":[],"competition_sources":[],"kernel_sources":[]}
    write_json(folder/"kernel-metadata.json",meta)
    return {"command":["kaggle","kernels","push","-p",str(folder),"--accelerator","NvidiaTeslaT4","--timeout","600"],"metadata_sha256":sha(folder/"kernel-metadata.json"),"code_sha256":script_sha,"ledger_tip":reservation["ledger_tip"],"execution_enabled":False}
def output_command(ref,dst):
    require(re.fullmatch("[a-z0-9_-]+/[a-z0-9_-]+/[1-9][0-9]*",ref),"EXACT_VERSION_REQUIRED")
    require(not Path(dst).exists(),"OUTPUT_TARGET_EXISTS")
    return ["kaggle","kernels","output",ref,"-p",str(dst),"--file-pattern",r"^(checkpoint\.zip|checkpoint-receipt\.json|supervisor-receipt\.json|plan\.json)$"]

def verify_download(folder, expected_plan_sha256, restore_to):
    """Verify a checkpoint before restoration, not provider terminal state.

    The expected plan identity must come from an independent trusted source,
    never from the downloaded plan or its receipt.
    """
    folder=Path(folder)
    require(isinstance(expected_plan_sha256,str) and re.fullmatch("[0-9a-f]{64}",expected_plan_sha256),"EXPECTED_PLAN_REQUIRED")
    expected={"checkpoint.zip","checkpoint-receipt.json","supervisor-receipt.json","plan.json"}
    require(set(inventory(folder))==expected,"DOWNLOAD_INVENTORY")
    plan=read_json(folder/"plan.json")
    require(digest(plan)==expected_plan_sha256,"EXPECTED_PLAN_MISMATCH")
    receipt=read_json(folder/"checkpoint-receipt.json")
    supervisor=read_json(folder/"supervisor-receipt.json")
    require(receipt["plan_sha256"]==expected_plan_sha256,"RECEIPT_PLAN_MISMATCH")
    require(type(receipt["committed_chunks"]) is int and type(supervisor["committed_chunks"]) is int
            and receipt["committed_chunks"]==supervisor["committed_chunks"],"SUPERVISOR_COUNT_MISMATCH")
    unpack(folder/"checkpoint.zip",receipt,plan,restore_to)
    return {"checkpoint_sha256":receipt["archive_sha256"],"plan_sha256":expected_plan_sha256,
            "committed_chunks":receipt["committed_chunks"],"provider_terminal_verified":False}
