"""Pinned public merged stress checkpoint; research only. No upstream scripts."""
import re,sys
from pathlib import Path
from core import require,sha,write_json
from model_fetch import verify
MODEL="siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
REV="c16b3af3db3095120efc1ebb73f6522442bcb3b1"
NAMES={"config.json","generation_config.json","merges.txt","model.safetensors",
       "preprocessor_config.json","tokenizer_config.json","vocab.json",
       "speech_tokenizer/config.json","speech_tokenizer/configuration.json",
       "speech_tokenizer/model.safetensors","speech_tokenizer/preprocessor_config.json"}
def inventory(info):
    require(info.sha==REV,"CF_REVISION")
    d={}
    for s in info.siblings:
        if s.rfilename not in NAMES:continue
        require(s.rfilename not in d and type(s.size) is int and s.size>0,"CF_INVENTORY")
        lfs=s.lfs
        h=(lfs.get("sha256") if isinstance(lfs,dict) else getattr(lfs,"sha256",None)) if lfs else None
        mode="sha256" if h else "git_blob"
        require(not s.rfilename.endswith(".safetensors") or mode=="sha256","CF_WEIGHT_DIGEST")
        h=h or s.blob_id
        require(re.fullmatch("[0-9a-f]{64}" if mode=="sha256" else "[0-9a-f]{40}",h or ""),"CF_HASH")
        d[s.rfilename]={"size":s.size,"kind":mode,"digest":h}
    require(set(d)==NAMES and sum(e["size"] for e in d.values())<5*1024**3,"CF_FILE_SET_OR_SIZE")
    return d
def main(cache,receipt,path):
    from huggingface_hub import HfApi,snapshot_download
    info=HfApi(token=False).model_info(MODEL,revision=REV,files_metadata=True)
    items=inventory(info)
    root=Path(snapshot_download(MODEL,revision=REV,allow_patterns=sorted(items),cache_dir=str(cache),token=False,max_workers=2))
    require(root.name==REV,"CF_SNAPSHOT")
    files=verify(root,items)
    write_json(receipt,{"model":MODEL,"revision":REV,"files":files,"scope":"public_fixture","research_only":True})
    write_json(path,{"path":str(root)})
    print("CF_CHECKPOINT_VERIFIED",len(files),flush=True)
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
