"""Fetch the exact public snapshot into ephemeral storage; verify upstream object IDs."""
import hashlib,re,os
from pathlib import Path,PurePosixPath
from core import MODEL,REV,sha,require,write_json
def allowed(p):
    q=PurePosixPath(p)
    return not q.is_absolute() and ".." not in q.parts and q.suffix in (".json",".safetensors",".txt",".model")
def git_blob(p):
    h=hashlib.sha1()
    h.update(("blob "+str(p.stat().st_size)+"\0").encode())
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()
def expected(info):
    require(info.sha==REV,"UPSTREAM_REVISION")
    d={}
    for s in info.siblings:
        if not allowed(s.rfilename):continue
        require(s.rfilename not in d and type(s.size) is int and s.size>0,"UPSTREAM_INVENTORY")
        lfs=s.lfs
        h=(lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)) if lfs else None
        mode="sha256" if h else "git_blob"
        h=h or s.blob_id
        require(re.fullmatch("[0-9a-f]{64}" if mode=="sha256" else "[0-9a-f]{40}",h or ""),"UPSTREAM_DIGEST")
        d[s.rfilename]={"size":s.size,"kind":mode,"digest":h}
    require(len(d)==11 and "model.safetensors" in d and "speech_tokenizer/model.safetensors" in d and "config.json" in d,"UPSTREAM_FILE_SET")
    return d
def verify(root,items):
    root=Path(root)
    require(root.is_dir(),"MODEL_ROOT")
    files={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(files==set(items),"MODEL_FILE_SET")
    out={}
    for name,e in items.items():
        p=root/name
        require(allowed(name) and p.stat().st_size==e["size"],"MODEL_SIZE")
        h=sha(p)
        require((h if e["kind"]=="sha256" else git_blob(p))==e["digest"],"MODEL_HASH")
        out[name]={"size":e["size"],"sha256":h}
    return out
def receipt_for(files):
    return {"model":MODEL,"revision":REV,"files":files,"source":"hf_pinned_revision","ephemeral":True}

def predict_receipt(info,read_small):
    """Derive the exact future receipt without downloading LFS assets.

    Pinned Hugging Face metadata supplies LFS SHA-256 values. Small Git
    blobs must be read and verified against their Git object IDs before
    computing SHA-256. Actual worker still verifies all downloaded bytes.
    """
    items=expected(info)
    limit=16*1024*1024
    small=[(name,e) for name,e in items.items() if e["kind"]=="git_blob"]
    require(all(e["size"]<=limit and not name.endswith(".safetensors") for name,e in small)
            and sum(e["size"] for _,e in small)<=32*1024*1024,"METADATA_READ_BOUND")
    out={}
    for name,e in sorted(items.items()):
        h=e["digest"]
        if e["kind"]=="git_blob":
            raw=read_small(name,e["size"])
            require(type(raw) is bytes and len(raw)==e["size"],"METADATA_SIZE")
            blob=hashlib.sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()
            require(blob==h,"METADATA_GIT_BLOB_MISMATCH")
            h=hashlib.sha256(raw).hexdigest()
        out[name]={"size":e["size"],"sha256":h}
    return receipt_for(out)

def predict_public_receipt():
    from huggingface_hub import HfApi
    from urllib.parse import quote
    from urllib.request import urlopen
    info=HfApi(token=False).model_info(MODEL,revision=REV,files_metadata=True)
    def read_small(name,size):
        url=f"https://huggingface.co/{MODEL}/resolve/{REV}/{quote(name,safe='/')}"
        with urlopen(url,timeout=30) as f:
            require(f.geturl().startswith("https://"),"METADATA_HTTPS_REQUIRED")
            return f.read(size+1)
    return predict_receipt(info,read_small)

def fetch(cache,receipt):
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi(token=False).model_info(MODEL,revision=REV,files_metadata=True)
    items=expected(info)
    root=Path(snapshot_download(MODEL,revision=REV,allow_patterns=sorted(items),cache_dir=str(cache),token=False,max_workers=2))
    require(root.name==REV,"MODEL_REVISION")
    files=verify(root,items)
    write_json(receipt,receipt_for(files))
    return root

if __name__=="__main__":
    import sys
    root=fetch(Path(sys.argv[1]),Path(sys.argv[2]))
    write_json(Path(sys.argv[3]),{"path":str(root)})
