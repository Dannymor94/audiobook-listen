"""Bounded local child execution; not a provider session-stop API."""
import argparse,fcntl,sys,os,time
from pathlib import Path
from core import *
def supervise(argv,out,seconds,runner=bounded):
    require(type(seconds) is int and 0<seconds<=540,"SUPERVISOR_BOUND")
    out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
    lock=out.parent/(out.name+".lock")
    with lock.open("a") as f:
        try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError("CHECKPOINT_BUSY")
        started=time.monotonic();state="UNKNOWN";failure=None
        try:
            runner(argv,seconds)
            state="WORKER_EXIT_OK"
        except TimeoutError:
            state="WORKER_TIMEOUT";failure="WORKER_DEADLINE"
        except Exception as e:
            state="WORKER_FAILED";failure=type(e).__name__
        evidence={"worker_state":state,"failure":failure,"wall_seconds":time.monotonic()-started,"provider_stopped":False,"release_ready":False,"checkpoint_sha256":None,"committed_chunks":0}
        try:
            if out.is_dir():
                plan=read_json(out/"plan/plan.json")
                _,done=scan(out,plan)
                evidence["checkpoint_sha256"]=digest(inventory(out))
                evidence["committed_chunks"]=len(done)
        except Exception as e:
            evidence["checkpoint_error"]=type(e).__name__
        receipt=out.parent/(out.name+"-supervisor-"+str(time.time_ns())+".json")
        write_json(receipt,evidence)
        print("SUPERVISOR_RECEIPT",receipt,json.dumps(evidence),flush=True)
        return evidence
# Intentionally no __main__ GPU entry. External CAS controller must authorize
# exact provider job + timeout before calling this wrapper.
