"""Pinned CPU-only meter2 research assets; no upstream code execution."""
import hashlib,json,os,sys,urllib.request
from pathlib import Path
from meter2_head_preflight import MODEL,REV,HEAD_HASH,CTC,download
from core import require
CTC_REV="2329100508896c6d9b157019803ab5601e6f3406"
FILES={"config.json":(1782,"4e6ea0c631be11c63e48c6cb3c7fb9c20525735a"),"preprocessor_config.json":(262,"bb3285bc209d674e3f88646bdfd327bfe43b60da"),"vocab.json":(387,"7605a21c3ef6a87c6bcf8a5e86fc0b27605b082e"),"pytorch_model.bin":(1262093719,"d1cdb1a7921de7d363f967a9b0101a713602e109dba62b6f3f9ae2e0b2df0c1c")}
def main(out):
    from huggingface_hub import hf_hub_download
    out.mkdir(exist_ok=False)
    head=download(f"https://huggingface.co/{MODEL}/resolve/{REV}/meter/head.pt",4232857)
    require(hashlib.sha256(head).hexdigest()==HEAD_HASH and len(head)==4232857,"HEAD_PIN")
    (out/"head.pt").write_bytes(head)
    model=out/"ctc";model.mkdir()
    hashes={}
    for name,(size,expected) in FILES.items():
        p=Path(hf_hub_download(CTC,name,revision=CTC_REV,local_dir=model,token=False))
        require(p==model/name and p.stat().st_size==size,"CTC_FILE")
        with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if name.endswith(".bin"):require(actual==expected,"CTC_WEIGHT_PIN")
        else:require(hashlib.sha1(b"blob "+str(size).encode()+b"\0"+p.read_bytes()).hexdigest()==expected,"CTC_CONFIG_PIN")
        hashes[name]=actual
    (out/"receipt.json").write_text(json.dumps({"ctc_revision":CTC_REV,"head_sha256":HEAD_HASH,"files":hashes,"research_only":True},indent=2))
    print("METER2_ASSETS_VERIFIED",len(hashes),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
