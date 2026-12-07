"""GPU environment qualification; no install and no silent CPU fallback."""
import os,sys,importlib.metadata as im
from pathlib import Path
from core import require,numpy_pin
from dependency_inventory import closure
def qualify(dtype):
    require(dtype in ("float32","float16"),"DTYPE")
    require("torch" not in sys.modules,"FRESH_PROCESS_REQUIRED")
    import torch,torchaudio,numpy,soundfile
    from qwen_tts import Qwen3TTSModel
    require(im.version("qwen-tts")=="0.1.1" and im.version("transformers")=="4.57.3","QWEN_DEPENDENCIES")
    require(im.version("numpy")==numpy_pin(sys.version_info),"NUMPY_ABI")
    require(torch.cuda.is_available() and torch.version.cuda is not None,"CUDA_UNAVAILABLE")
    require(torch.__version__.split("+")[0]==torchaudio.__version__.split("+")[0],"TORCH_AUDIO_ABI")
    require(torch.cuda.device_count()==2,"EXPECTED_T4_X2_ALLOCATION")
    devices=[]
    for i in range(2):
        p=torch.cuda.get_device_properties(i)
        require("T4" in p.name and (p.major,p.minor)==(7,5),"UNQUALIFIED_GPU")
        free,total=torch.cuda.mem_get_info(i)
        require(free>=(12 if dtype=="float32" else 8)*2**30,"GPU_MEMORY_PREFLIGHT")
        # A tiny native allocation and operation, no inference.
        x=torch.ones((8,8),device=f"cuda:{i}",dtype=getattr(torch,dtype))
        require(float((x@x).sum().cpu())==512.0,"CUDA_MATMUL")
        del x
        devices.append({"name":p.name,"capability":[p.major,p.minor],"total_bytes":total,"free_bytes":free})
    return {"python":sys.version.split()[0],"torch":torch.__version__,"torchaudio":torchaudio.__version__,"cuda":torch.version.cuda,"dtype":dtype,"devices":devices,"dependency_closure":closure()}
