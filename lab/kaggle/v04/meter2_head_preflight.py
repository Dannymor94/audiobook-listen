"""Research-only meter2 head inspection. No upstream module import."""
import os,sys,hashlib,json,urllib.request,re
from pathlib import Path
from core import require
MODEL="siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf"
REV="c16b3af3db3095120efc1ebb73f6522442bcb3b1"
HEAD_HASH="323ffe740d6dd27f5aff63f1d767c596650399a7e7d544a2937cdb51cec21253"
CTC="jonatasgrosman/wav2vec2-large-xlsr-53-russian"
def download(url,n):
    with urllib.request.urlopen(url,timeout=30) as f:
        require(f.geturl().startswith("https://"),"HTTPS")
        b=f.read(n+1)
    require(0<len(b)<=n,"SIZE_LIMIT")
    return b
def main(out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")=="1","ENV")
    out.mkdir(exist_ok=False)
    b=download(f"https://huggingface.co/{MODEL}/resolve/{REV}/meter/head.pt",4232857)
    require(len(b)==4232857 and hashlib.sha256(b).hexdigest()==HEAD_HASH,"HEAD_PIN")
    p=out/"head.pt";p.write_bytes(b)
    import torch
    require(torch.version.cuda is None and not torch.cuda.is_available(),"CPU")
    unsafe=torch.serialization.get_unsafe_globals_in_checkpoint(str(p))
    print("METER2_HEAD_UNSAFE_GLOBALS",json.dumps(unsafe),flush=True)
    require(not unsafe,"UNSAFE_HEAD_GLOBALS")
    ck=torch.load(p,map_location="cpu",weights_only=True)
    require(type(ck) is dict,"HEAD_TYPE")
    require({"D","model","hidden","drop","nctx","state","feats","mu","sd"}<=set(ck),"HEAD_KEYS")
    feats=ck["feats"]
    require(type(feats) in (list,tuple) and 0<len(feats)<=25 and all(type(x) in (list,tuple) and len(x)==2 and x[0]=="ctc" and type(x[1]) is int and 0<=x[1]<=24 for x in feats),"CTC_ONLY_HEAD")
    require(type(ck["D"]) is int and 0<ck["D"]<=25600,"FEATURE_DIM")
    require(all(torch.is_tensor(ck[k]) and ck[k].numel()==ck["D"] and torch.isfinite(ck[k]).all().item() for k in ("mu","sd")),"NORMALIZATION")
    require((ck["sd"]>0).all().item(),"NORMALIZATION_ZERO")
    require(isinstance(ck["state"],dict) and all(type(k) is str and torch.is_tensor(v) and torch.isfinite(v).all().item() for k,v in ck["state"].items()),"STATE")
    info=json.loads(download(f"https://huggingface.co/api/models/{CTC}?blobs=true",524288))
    require(re.fullmatch("[0-9a-f]{40}",info["sha"]),"CTC_REV")
    files=[{k:x[k] for k in ("rfilename","size","blobId","lfs") if k in x} for x in info["siblings"]]
    result={"research_only":True,"head_sha256":HEAD_HASH,"head_keys":sorted(ck),"head_features":feats,"D":ck["D"],"architecture":ck["model"],"hidden":ck["hidden"],"nctx":ck["nctx"],"state_shapes":{k:list(v.shape) for k,v in ck["state"].items()},"ctc_model":CTC,"ctc_revision":info["sha"],"ctc_inventory":files}
    (out/"receipt.json").write_text(json.dumps(result,indent=2))
    print("METER2_HEAD_SAFE_LOAD_PASS",json.dumps(result,ensure_ascii=False),flush=True)
if __name__=="__main__":main(Path(sys.argv[1]))
