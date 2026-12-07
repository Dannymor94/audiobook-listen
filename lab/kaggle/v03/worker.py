"""GPU child. All input paths are public, frozen and supplied by batch controller."""
import os,sys,platform,importlib.metadata as im,math,time,argparse
from pathlib import Path
from core import *
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--bundle",required=True);p.add_argument("--bundle-sha",required=True)
    p.add_argument("--out",required=True);p.add_argument("--dtype",choices=["float32","float16"],default="float32")
    p.add_argument("--restore");p.add_argument("--restore-sha");p.add_argument("--max-chunks",type=int,default=2)
    a=p.parse_args();require(1<=a.max_chunks<=6,"CHUNK_LIMIT")
    bundle=Path(a.bundle);m=verify_bundle(bundle,a.bundle_sha)
    require(m["python"]==sys.version.split()[0] and m["machine"]==platform.machine(),"PYTHON_ABI")
    require(m["base"]=={k:im.version(k) for k in ("torch","torchaudio")},"BASE_VERSION")
    sys.path.insert(0,str(bundle/"overlay"));os.environ["CUDA_VISIBLE_DEVICES"]="0"
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1";os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
    os.environ["PYTHONDONTWRITEBYTECODE"]="1";sys.dont_write_bytecode=True
    from dependency_inventory import closure
    require(closure()==m["dependency_closure"],"TRANSITIVE_DEPENDENCY_MISMATCH")
    import torch,numpy as np,soundfile as sf
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    require(torch.cuda.is_available() and torch.cuda.device_count()==1,"CUDA_NOT_READY")
    require(im.version("qwen-tts")=="0.1.1" and im.version("transformers")=="4.57.3" and im.version("numpy")==m["numpy_version"]==numpy_pin(sys.version_info),"DEPENDENCY_MISMATCH")
    free,total=torch.cuda.mem_get_info()
    require(free>= (12 if a.dtype=="float32" else 8)*2**30,"GPU_MEMORY_PREFLIGHT")
    env={"python":sys.version.split()[0],"torch":torch.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),"qwen":im.version("qwen-tts"),"transformers":im.version("transformers"),"numpy":im.version("numpy"),"soundfile":im.version("soundfile")}
    source_sha=digest({k:sha(Path(__file__).parent/k) for k in ("core.py","worker.py","dependency_inventory.py")})
    plan=plan_for(a.bundle_sha,source_sha,env,a.dtype);out=Path(a.out)
    out.parent.mkdir(parents=True,exist_ok=True)
    if a.restore:
        require(bool(a.restore_sha),"RESTORE_DIGEST_REQUIRED");restore(a.restore,out,plan,a.restore_sha)
    elif not out.exists():
        out.mkdir();transaction(out,"plan",{"plan.json":lambda p:write_json(p,plan)},identity(plan,"plan"))
    voice,done=scan(out,plan)
    if len(done)==len(PHRASES):print("ALREADY_COMPLETE",digest(inventory(out)));return
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=Qwen3TTSModel.from_pretrained(str(bundle/"model"),device_map="cuda:0",dtype=getattr(torch,a.dtype),attn_implementation="sdpa",local_files_only=True)
    if voice:
        data=torch.load(out/"voice/voice.pt",map_location="cpu",weights_only=True)
        prompt=[VoiceClonePromptItem(**d) for d in data["items"]]
    else:
        prompt=model.create_voice_clone_prompt(ref_audio=str(bundle/"reference.wav"),ref_text=REF_TEXT,x_vector_only_mode=False)
        require(len(prompt)==1 and prompt[0].icl_mode and not prompt[0].x_vector_only_mode,"PROMPT_MODE")
        fields=("ref_code","ref_spk_embedding","x_vector_only_mode","icl_mode","ref_text")
        data={"items":[{k:getattr(i,k).detach().cpu() if torch.is_tensor(getattr(i,k)) else getattr(i,k) for k in fields} for i in prompt]}
        transaction(out,"voice",{"voice.pt":lambda p:torch.save(data,p)},identity(plan,"voice"))
        voice=sha(out/"voice/voice.pt")
    require(len(prompt)==1 and prompt[0].icl_mode and not prompt[0].x_vector_only_mode and prompt[0].ref_text==REF_TEXT,"VOICE_IDENTITY")
    count=0
    for row,text in zip(plan["phrases"],PHRASES):
        cid=row["id"]
        if cid in done:continue
        if count>=a.max_chunks:break
        seed=int(digest({"plan":digest(plan),"id":cid})[:8],16);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
        cap=math.ceil((3000+len(text)*100)*1.5*12/1000);t=time.monotonic()
        with torch.inference_mode():wavs,sr=model.generate_voice_clone(text=text,language="Russian",voice_clone_prompt=prompt,temperature=1.,max_new_tokens=cap)
        require(len(wavs)==1 and sr==24000,"AUDIO_CONTRACT")
        w=np.asarray(wavs[0],dtype=np.float32);require(w.ndim==1 and w.size>=2400 and np.isfinite(w).all() and w.size/sr<cap/12*.95,"WAVEFORM_OR_CAP")
        peak=float(np.max(np.abs(w)));rms=float(np.sqrt(np.mean(w*w)))
        require(1e-5<rms and peak<=1,"WAVEFORM_RANGE")
        metrics={"frames":int(w.size),"text_sha256":row["sha256"],"elapsed":time.monotonic()-t,"seed":seed,"peak":peak,"rms":rms}
        def wav_write(p):
            sf.write(p,w,sr,format="WAV",subtype="PCM_16");require(verify_wav(p)==w.size,"WAV_VERIFY")
        transaction(out,cid,{"audio.wav":wav_write,"metrics.json":lambda p:write_json(p,metrics)},identity(plan,"chunk",cid,voice))
        count+=1;print("CHUNK_READY",cid,sha(out/cid/"audio.wav"),flush=True)
    _,done=scan(out,plan)
    sec=sum(v["frames"]/24000 for v in done.values());elapsed=sum(v["elapsed"] for v in done.values())
    print("CHECKPOINT",digest(inventory(out)),json.dumps({"done":len(done),"total":len(PHRASES),"audio_seconds":sec,"inference_seconds":elapsed,"rtf":elapsed/sec if sec else None,"release_ready":False}),flush=True)
if __name__=="__main__":main()
