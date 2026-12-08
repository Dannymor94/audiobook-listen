"""GPU child. All input paths are public, frozen and supplied by batch controller."""
import os,sys,platform,importlib.metadata as im,math,time,argparse
from pathlib import Path
from core import *
from runtime_bundle import verify_runtime
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runtime",required=True);p.add_argument("--runtime-sha",required=True);p.add_argument("--model",required=True);p.add_argument("--model-receipt",required=True)
    p.add_argument("--expected-plan-sha",required=True);p.add_argument("--model-receipt-sha",required=True);p.add_argument("--out",required=True);p.add_argument("--dtype",choices=["float32","float16"],default="float32")
    p.add_argument("--restore");p.add_argument("--restore-sha");p.add_argument("--max-chunks",type=int,default=1)
    a=p.parse_args();require(1<=a.max_chunks<=2,"CHUNK_LIMIT")
    root=Path(a.runtime);m=verify_runtime(root,a.runtime_sha);model_receipt=read_json(a.model_receipt)
    require(m["overlay"]==inventory(root/"overlay") and m["reference_sha256"]==sha(root/"reference.wav"),"RUNTIME_ASSET_MISMATCH")
    require(digest(model_receipt)==a.model_receipt_sha,"EXPECTED_MODEL_RECEIPT_MISMATCH")
    require(model_receipt["model"]==MODEL and model_receipt["revision"]==REV,"MODEL_IDENTITY")
    model_path=Path(a.model)
    require({p.relative_to(model_path).as_posix() for p in model_path.rglob("*") if p.is_file()}==set(model_receipt["files"]),"MODEL_FILES")
    for k,v in model_receipt["files"].items():require(sha(model_path/k)==v["sha256"],"MODEL_CHANGED")
    sys.path.insert(0,str(root/"overlay"));sys.dont_write_bytecode=True
    os.environ["HF_HUB_OFFLINE"]="1";os.environ["TRANSFORMERS_OFFLINE"]="1";os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
    from gpu_environment import qualify
    env=qualify(a.dtype)
    for d in env["devices"]:d.pop("free_bytes")
    import torch,numpy as np,soundfile as sf
    from qwen_tts import Qwen3TTSModel
    from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
    source_sha=digest({k:sha(Path(__file__).parent/k) for k in ("core.py","gpu_worker.py","gpu_environment.py","dependency_inventory.py","gpu_prepare.py","model_fetch.py","checkpoint.py","launch.py","runtime_bundle.py","api_plan.py")})
    plan=plan_for(digest({"runtime":m,"model":model_receipt}),source_sha,env,a.dtype);out=Path(a.out)
    require(digest(plan)==a.expected_plan_sha,"EXPECTED_PLAN_MISMATCH")
    out.parent.mkdir(parents=True,exist_ok=True)
    if a.restore:
        require(bool(a.restore_sha),"RESTORE_DIGEST_REQUIRED");restore(a.restore,out,plan,a.restore_sha)
    elif not out.exists():
        out.mkdir();transaction(out,"plan",{"plan.json":lambda p:write_json(p,plan)},identity(plan,"plan"))
    voice,done=scan(out,plan)
    if len(done)==len(PHRASES):print("ALREADY_COMPLETE",digest(inventory(out)));return
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    model=Qwen3TTSModel.from_pretrained(str(model_path),device_map="cuda:0",dtype=getattr(torch,a.dtype),attn_implementation="sdpa",local_files_only=True)
    if voice:
        data=torch.load(out/"voice/voice.pt",map_location="cpu",weights_only=True)
        prompt=[VoiceClonePromptItem(**d) for d in data["items"]]
    else:
        prompt=model.create_voice_clone_prompt(ref_audio=str(root/"reference.wav"),ref_text=REF_TEXT,x_vector_only_mode=False)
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
