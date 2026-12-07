"""V0.3 public pilot integrity and recovery primitives. Standard library only."""
import hashlib,json,os,re,shutil,signal,subprocess,tempfile,time,wave
from pathlib import Path
from datetime import datetime,timezone

POLICY="kaggle-public-pilot-v04"
MODEL="Qwen/Qwen3-TTS-12Hz-1.7B-Base"
REV="fd4b254389122332181a7c3db7f27e918eec64e3"
PHRASES=("На холме стоял замок, а на двери висел замок.",
"В мешке лежала мука, а ожидание было настоящей мукой.",
"В зале звучал орган. Сердце — важный орган.",
"Барсуки спят, а ветер тихо шумит между деревьями.",
"Я открыл каталог и внимательно прочитал договор.",
"Мы делаем выбор и постепенно осваиваем новый навык.")
REF_TEXT="Сегодня тихое утро. Мы смотрим на реку. На берегу растут деревья."
def numpy_pin(version):
    v=tuple(version[:2])
    if v in ((3,11),(3,12)):return "1.26.4"
    if v==(3,13):return "2.2.6"
    raise ValueError("UNQUALIFIED_PYTHON:"+str(v))
def require(ok, msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def canon(x):return json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
def digest(x):return hashlib.sha256(canon(x)).hexdigest()
def syncdir(p):
    fd=os.open(p,os.O_RDONLY)
    try:os.fsync(fd)
    finally:os.close(fd)
def write_json(p,x):
    p=Path(p)
    with p.open("xb") as f:f.write(canon(x));f.flush();os.fsync(f.fileno())
def read_json(p):return json.loads(Path(p).read_text())
def inventory(root):
    root=Path(root);require(root.is_dir() and not root.is_symlink(),"INVALID_ROOT")
    out={}
    for p in sorted(root.rglob("*")):
        require(not p.is_symlink(),"SYMLINK")
        if p.is_file():out[p.relative_to(root).as_posix()]=sha(p)
        else:require(p.is_dir(),"NONREGULAR_FILE")
    return out
def verify_bundle(root,manifest_sha):
    root=Path(root);require(sha(root/"bundle.json")==manifest_sha,"BUNDLE_IDENTITY")
    m=read_json(root/"bundle.json")
    require(m["policy"]==POLICY and m["model"]==MODEL and m["revision"]==REV and m["ref_text_sha256"]==digest(REF_TEXT),"BUNDLE_CONTRACT")
    files=inventory(root);files.pop("bundle.json")
    require(files==m["files"],"BUNDLE_INVENTORY")
    require("reference.wav" in files and "model/config.json" in files and any(k.startswith("model/") and k.endswith(".safetensors") for k in files),"BUNDLE_ASSETS")
    require(not any(k.startswith("model/") and k.endswith((".bin",".pt",".py")) for k in files),"UNSAFE_MODEL_ASSET")
    return m
def plan_for(bundle_sha,source_sha,env,dtype):
    require(dtype in ("float32","float16"),"DTYPE")
    return {"policy":POLICY,"scope":"public_fixture","bundle_sha256":bundle_sha,"source_sha256":source_sha,"environment":env,"model":MODEL,"revision":REV,"dtype":dtype,"attention":"sdpa","language":"Russian","temperature":1.0,"seed_policy":"sha256(plan,id)","cap_policy":"ceil((3000+100*chars)*1.5*12/1000)","phrases":[{"id":f"{i:04d}","sha256":digest(t)} for i,t in enumerate(PHRASES,1)]}
def verify_wav(p):
    with wave.open(str(p),"rb") as w:
        require((w.getnchannels(),w.getsampwidth(),w.getframerate())==(1,2,24000) and w.getnframes()>=2400,"WAV_HEADER")
        n=w.getnframes();raw=w.readframes(n)
        require(len(raw)==n*2,"WAV_TRUNCATED")
    return n
def transaction(root,name,payload,identity):
    """Atomic directory commit of payload and receipt, no replacement of valid work."""
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    require(re.fullmatch(r"(?:[0-9]{4}|voice|plan)",name) is not None,"INVALID_ID")
    target=root/name;require(not target.exists(),"ALREADY_COMMITTED")
    tmp=Path(tempfile.mkdtemp(prefix=".partial-"+name+"-",dir=root))
    try:
        for filename,writer in payload.items():
            require(re.fullmatch(r"[a-z0-9_.-]+",filename) is not None and filename not in (".","..","receipt.json"),"INVALID_FILENAME")
            p=tmp/filename;writer(p)
            with p.open("rb") as f:os.fsync(f.fileno())
        receipt={"identity":identity,"files":inventory(tmp)}
        write_json(tmp/"receipt.json",receipt);syncdir(tmp)
        os.rename(tmp,target);syncdir(root)
        return receipt
    except BaseException:
        # Keep partial forensic evidence, never present it as committed.
        raise
def verify_tx(root,name,identity,expected_files):
    p=Path(root)/name
    require(p.is_dir() and not p.is_symlink(),"MISSING_TRANSACTION")
    r=read_json(p/"receipt.json");files=inventory(p);files.pop("receipt.json")
    require(r["identity"]==identity and r["files"]==files and set(files)==set(expected_files),"TRANSACTION_MISMATCH")
    return r
def identity(plan,kind,cid=None,voice_sha=None):
    return {"plan_sha256":digest(plan),"kind":kind,"id":cid,"voice_sha256":voice_sha}
def scan(root,plan):
    root=Path(root)
    require(root.is_dir() and not root.is_symlink(),"INVALID_CHECKPOINT_ROOT")
    verify_tx(root,"plan",identity(plan,"plan"),{"plan.json"})
    require(read_json(root/"plan/plan.json")==plan,"PLAN_MISMATCH")
    voice=None;done={}
    if (root/"voice").exists():
        verify_tx(root,"voice",identity(plan,"voice"),{"voice.pt"})
        voice=sha(root/"voice/voice.pt")
    valid={r["id"]:r["sha256"] for r in plan["phrases"]}
    for p in root.iterdir():
        if p.name in ("voice","plan"):continue
        if p.name.startswith(".partial-"):
            require(p.is_dir() and not p.is_symlink(),"BAD_PARTIAL")
            continue
        require(p.name in valid and voice is not None,"UNKNOWN_CHECKPOINT_ENTRY")
        verify_tx(root,p.name,identity(plan,"chunk",p.name,voice),{"audio.wav","metrics.json"})
        n=verify_wav(p/"audio.wav");m=read_json(p/"metrics.json")
        require(m["frames"]==n and m["text_sha256"]==valid[p.name] and type(m["elapsed"]) in (int,float) and 0<m["elapsed"]<=600,"METRICS_MISMATCH")
        done[p.name]=m
    return voice,done
def restore(src,dst,plan,expected_tree_sha):
    src,dst=Path(src),Path(dst)
    require(not dst.exists(),"RESTORE_TARGET_EXISTS")
    original=inventory(src)
    require(digest(original)==expected_tree_sha,"CHECKPOINT_DIGEST")
    scan(src,plan)
    tmp=Path(tempfile.mkdtemp(prefix=".restore-",dir=dst.parent))
    # Only committed entries are carried forward; preserve old partials in source.
    for p in src.iterdir():
        if not p.name.startswith(".partial-"):shutil.copytree(p,tmp/p.name,symlinks=False)
    scan(tmp,plan)
    require(inventory(tmp)=={k:v for k,v in original.items() if not k.startswith(".partial-")},"RESTORE_COPY_MISMATCH")
    require(inventory(src)==original,"SOURCE_CHANGED_DURING_RESTORE")
    require(not dst.exists(),"RESTORE_TARGET_EXISTS")
    os.rename(tmp,dst);syncdir(dst.parent)
def bounded(argv,seconds,env=None):
    require(0<seconds<=1800,"TIME_BOUND")
    start=time.monotonic()
    p=subprocess.Popen(argv,env=env,start_new_session=True)
    def kill_group(sig):
        try:os.killpg(p.pid,sig)
        except ProcessLookupError:pass
    try:
        rc=p.wait(timeout=seconds)
    except subprocess.TimeoutExpired:
        kill_group(signal.SIGTERM)
        try:p.wait(timeout=5)
        except subprocess.TimeoutExpired:pass
        kill_group(signal.SIGKILL)
        p.wait()
        raise TimeoutError("WORKER_DEADLINE")
    except BaseException:
        kill_group(signal.SIGKILL);p.wait()
        raise
    # Clean up any inherited-group descendants even if the direct child exited
    # normally or an inner subprocess timed out. No provider-stop claim.
    kill_group(signal.SIGKILL)
    require(rc==0,"WORKER_FAILED:"+str(rc))
    return time.monotonic()-start
