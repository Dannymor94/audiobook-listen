"""Canonical public job intent. A digest is identity, not authorization."""
import re
from core import require

def validate_spec(spec):
    require(type(spec) is dict and set(spec)=={"scope","account","slug","runtime","resume","expected_plan_sha256","model_receipt_sha256"},"JOB_SPEC_FIELDS")
    require(spec["scope"]=="public_fixture","PUBLIC_ONLY")
    require(isinstance(spec["account"],str) and re.fullmatch(r"[a-z0-9_-]+",spec["account"]),"ACCOUNT")
    require(isinstance(spec["slug"],str) and re.fullmatch(r"audiobook-public-v04-[a-z0-9-]+",spec["slug"]),"SLUG")
    def pin(value):
        return isinstance(value,str) and re.fullmatch(r"[0-9a-f]{64}",value)
    def source(row,fields):
        require(type(row) is dict and set(row)==fields,"SOURCE_FIELDS")
        require(isinstance(row["dataset"],str) and re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+",row["dataset"]),"DATASET")
        require(isinstance(row["mount"],str) and re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,100}",row["mount"]),"MOUNT")
    r=spec["runtime"];source(r,{"dataset","mount","manifest_sha256"})
    require(pin(r["manifest_sha256"]) and pin(spec["expected_plan_sha256"]) and pin(spec["model_receipt_sha256"]),"JOB_PINS")
    q=spec["resume"]
    if q is not None:
        source(q,{"dataset","mount","plan_sha256","archive_sha256"})
        require(pin(q["archive_sha256"]) and q["plan_sha256"]==spec["expected_plan_sha256"],"RESUME_PINS")
        require(q["dataset"]!=r["dataset"] and q["mount"]!=r["mount"],"SOURCE_COLLISION")
    return spec

def launch_args(spec):
    s=validate_spec(spec);r=s["runtime"]
    args=["--mode","public-gpu","--runtime-source",r["mount"],"--runtime-sha",r["manifest_sha256"],
          "--expected-plan-sha",s["expected_plan_sha256"],"--model-receipt-sha",s["model_receipt_sha256"]]
    if s["resume"] is not None:
        q=s["resume"];args+=["--resume-source",q["mount"],"--resume-plan-sha",q["plan_sha256"],"--resume-archive-sha",q["archive_sha256"]]
    return args
