"""No new authority: read-only provider probe + fail-closed submission preparation.
Actual push remains disabled until central quota policy and legacy hold are reconciled.
"""
import json,re,subprocess,sys
from pathlib import Path
from core import require
def status(ref):
    require(re.fullmatch(r"[a-z0-9_-]+/[a-z0-9_-]+/[1-9][0-9]*",ref) is not None,"EXACT_VERSION_REQUIRED")
    r=subprocess.run(["kaggle","kernels","status",ref],capture_output=True,text=True,timeout=30)
    require(r.returncode==0,"STATUS_UNKNOWN")
    match=re.search(r'has status "([^"]+)"',r.stdout)
    require(match is not None,"UNPARSED_STATUS")
    return match[1]
def quota():
    r=subprocess.run(["kaggle","quota","--format","json"],capture_output=True,text=True,timeout=30)
    require(r.returncode==0,"QUOTA_UNKNOWN")
    a=[x for x in json.loads(r.stdout) if x["resource"]=="GPU"]
    require(len(a)==1,"QUOTA_AMBIGUOUS")
    return {k:a[0].get(k) for k in ("used","remaining","total","refreshAt")}
def proposed_command(folder,accelerator,timeout_seconds,central_admit):
    require(central_admit.get("allowed") is True,"CENTRAL_ADMISSION_REQUIRED")
    require(type(timeout_seconds) is int and 0<timeout_seconds<=600,"PROVIDER_TIMEOUT")
    # Canonical existing policy allows exactly one verified billed GPU.
    # No T4x2 bypass or invented accounting assumption.
    require(accelerator=="NvidiaL4X1" and central_admit.get("reserved_seconds")==timeout_seconds,"UNQUALIFIED_ACCELERATOR")
    return ["kaggle","kernels","push","-p",str(folder),"--accelerator",accelerator,"--timeout",str(timeout_seconds)]
def main():
    if len(sys.argv)==2 and sys.argv[1]=="quota":print(json.dumps(quota()))
    elif len(sys.argv)==3 and sys.argv[1]=="status":print(status(sys.argv[2]))
    else:raise SystemExit("Read-only quota/status only. Submission remains blocked.")
if __name__=="__main__":main()
