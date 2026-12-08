"""Build a deterministic single Kaggle script. Audit-only default; no live submission."""
import json,sys,hashlib
from pathlib import Path
MODULES=("core.py","checkpoint.py","supervisor.py","gpu_environment.py","dependency_inventory.py","model_fetch.py","gpu_prepare.py","gpu_worker.py","launch.py","api_plan.py","runtime_bundle.py")
def build(root):
    sources={n:(Path(root)/n).read_text() for n in MODULES}
    payload=json.dumps(sources,sort_keys=True,ensure_ascii=True,separators=(",",":"))
    return '''import json, tempfile, subprocess, sys
from pathlib import Path
SOURCES = json.loads('''+repr(payload)+''')
with tempfile.TemporaryDirectory(prefix="v04-code-") as d:
    p=Path(d)
    for n,s in SOURCES.items():
        (p/n).write_text(s,encoding="utf-8")
    subprocess.run([sys.executable,str(p/"launch.py"),"--mode","audit"],check=True)
'''
if __name__=="__main__":
    p=Path(sys.argv[1]);assert not p.exists()
    p.write_text(build(Path(__file__).parent),encoding="utf-8")
    print("SCRIPT_SHA256",hashlib.sha256(p.read_bytes()).hexdigest())
