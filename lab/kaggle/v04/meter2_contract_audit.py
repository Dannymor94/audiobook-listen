"""Fetch bounded upstream detector source for inspection, not execution."""
import ast,hashlib,json,sys,urllib.request
from pathlib import Path
REPO="siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
REV="c16b3af3db3095120efc1ebb73f6522442bcb3b1"
FILES=("meter/README.md","meter/meter2.py","scripts/m2_hardcheck.py")
def get(url,limit):
    with urllib.request.urlopen(url,timeout=20) as r:
        assert r.geturl().startswith("https://")
        raw=r.read(limit+1)
    assert 0<len(raw)<=limit
    return raw
def main(out):
    out.mkdir(exist_ok=False)
    info=json.loads(get(f"https://huggingface.co/api/models/{REPO}/revision/{REV}?blobs=true",262144))
    assert info["sha"]==REV
    files={x["rfilename"]:x for x in info["siblings"]}
    result=[]
    print("METER2_FILE_INVENTORY",json.dumps([{"name":k,"size":v.get("size"),"blob":v.get("blobId"),"lfs":v.get("lfs")} for k,v in files.items() if k.startswith("meter/")],ensure_ascii=False),flush=True)
    for name in FILES:
        b=get(f"https://huggingface.co/{REPO}/resolve/{REV}/{name}",131072)
        meta=files[name]
        assert len(b)==meta["size"]
        assert hashlib.sha1(b"blob "+str(len(b)).encode()+b"\0"+b).hexdigest()==meta["blobId"]
        (out/Path(name).name).write_bytes(b)
        row={"name":name,"size":len(b),"sha256":hashlib.sha256(b).hexdigest()}
        if name.endswith(".py"):
            tree=ast.parse(b)
            row["imports"]=[ast.unparse(x) for x in ast.walk(tree) if isinstance(x,(ast.Import,ast.ImportFrom))]
            row["functions"]=[{"name":x.name,"args":ast.unparse(x.args)} for x in ast.walk(tree) if isinstance(x,(ast.FunctionDef,ast.AsyncFunctionDef))]
            row["review_calls"]=[{"line":x.lineno,"call":ast.unparse(x.func)} for x in ast.walk(tree) if isinstance(x,ast.Call) and any(t in ast.unparse(x.func) for t in ("load","exec","eval","subprocess","system","download","request"))]
        result.append(row)
        if name=="meter/meter2.py":
            lines=b.decode().splitlines()
            for i,line in enumerate(lines,1):
                if i<=140 or 295<=i<=435:print(f"METER_SOURCE {i}: {line}",flush=True)
        elif name=="meter/README.md":print("METER_README",b.decode(),flush=True)
    (out/"audit.json").write_text(json.dumps({"repo":REPO,"revision":REV,"source":result,"executed":False,"research_only":True},indent=2))
    print("METER2_SOURCE_AUDIT",json.dumps(result,ensure_ascii=False),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
