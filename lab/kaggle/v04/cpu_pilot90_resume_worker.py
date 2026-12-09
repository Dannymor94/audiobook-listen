"""Bounded controlled CPU stress comparison; never uses author data."""
import os,sys,time,math,resource
from pathlib import Path
from core import *
from runtime_bundle import verify_runtime

MODEL_PIN="c514869d2b14c055b0bb4d96dda045013437fdc0e8b12e6c720eeb3f8cb909de"
from pilot90_cases import CASES
from pilot90_resume import stage, SOURCE_RUN
def main(runtime,model_dir,receipt_path,out,source):
    runtime,model_dir,receipt_path,out=map(Path,(runtime,model_dir,receipt_path,out))
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("HF_HUB_OFFLINE")=="1","CPU_OFFLINE_REQUIRED")
    m=verify_runtime(runtime,sha(runtime/"runtime.json"))
    receipt=read_json(receipt_path)
    require(digest(receipt)==MODEL_PIN and receipt["model"]==MODEL and receipt["revision"]==REV,"MODEL_PIN")
    require({p.relative_to(model_dir).as_posix() for p in model_dir.rglob("*") if p.is_file()}==set(receipt["files"]),"MODEL_FILES")
    for k,v in receipt["files"].items():require(sha(model_dir/k)==v["sha256"],"MODEL_CHANGED")
    sys.path.insert(0,str(runtime/"overlay"));sys.dont_write_bytecode=True
    import torch,numpy as np,soundfile as sf
    from qwen_tts import Qwen3TTSModel
    require(torch.version.cuda is None and not torch.cuda.is_available(),"CPU_ONLY")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    results=stage(source,out)
    restored={r["id"] for r in results}
    require(len(restored)==17,"RESTORE_COUNT")
    t=time.monotonic()
    model=Qwen3TTSModel.from_pretrained(str(model_dir),device_map="cpu",dtype=torch.float32,attn_implementation="sdpa",local_files_only=True)
    load_s=time.monotonic()-t
    print("CPU_MODEL_LOAD_PASS",round(load_s,2),flush=True)
    t=time.monotonic()
    with torch.inference_mode():
        prompt=model.create_voice_clone_prompt(ref_audio=str(runtime/"reference.wav"),ref_text=REF_TEXT,x_vector_only_mode=False)
    require(len(prompt)==1 and prompt[0].icl_mode and not prompt[0].x_vector_only_mode,"PROMPT_MODE")
    prompt_s=time.monotonic()-t
    print("CPU_PROMPT_PASS",round(prompt_s,2),flush=True)
    for name,text,expected,target,seed in CASES:
        if name in restored:continue
        torch.manual_seed(seed)
        cap=math.ceil((3000+len(expected)*100)*1.5*12/1000)
        t=time.monotonic()
        with torch.inference_mode():
            wavs,sr=model.generate_voice_clone(text=text,language="Russian",voice_clone_prompt=prompt,temperature=1.,max_new_tokens=cap)
        elapsed=time.monotonic()-t
        require(len(wavs)==1 and sr==24000,"AUDIO_CONTRACT")
        a=np.asarray(wavs[0],dtype=np.float32)
        require(a.ndim==1 and a.size>=2400 and np.isfinite(a).all() and a.size/sr<cap/12*.95,"WAVEFORM_OR_CAP")
        peak=float(np.max(np.abs(a)));rms=float(np.sqrt(np.mean(a*a)))
        require(1e-5<rms and peak<=1,"WAVEFORM_RANGE")
        audio=out/(name+".wav");sf.write(audio,a,sr,format="WAV",subtype="PCM_16")
        require(verify_wav(audio)==a.size,"WAV_VERIFY")
        row={"id":name,"text":text,"expected_text":expected,"expected_stress":target,"seed":seed,"max_new_tokens":cap,
             "audio_seconds":a.size/sr,"inference_seconds":elapsed,"rtf":elapsed/(a.size/sr),
             "audio_sha256":sha(audio),"peak":peak,"rms":rms,"lexical_completeness":"UNVERIFIED","stress":"UNVERIFIED"}
        results.append(row)
        write_json(out/(name+".json"),row)
        print("CPU_PILOT90_SAMPLE",json.dumps(row,ensure_ascii=False),flush=True)
    require(len(results)==len(CASES)==20,"COMPLETE_CASES")
    require(all(sha(out/(r["id"]+".wav"))==r["audio_sha256"] for r in results),"FINAL_AUDIO_PIN")
    write_json(out/"evidence.json",{"scope":"public_fixture","device":"cpu","dtype":"float32","model":MODEL,
                "model_receipt_sha256":MODEL_PIN,"runtime_manifest_sha256":sha(runtime/"runtime.json"),
                "prompt_seconds":prompt_s,"load_seconds":load_s,"cases":results,
                "restored_from_run":SOURCE_RUN,"restored_ids":sorted(restored),"new_ids":[r["id"] for r in results if r["id"] not in restored],
                "runtime_scope":"new_takes_only",
                "peak_rss_kib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "pronunciation_verified":False,"gpu_qualified":False,"release_ready":False})
    print("CPU_PILOT90_COMPARISON_TECHNICAL_PASS",len(results),flush=True)
if __name__=="__main__":
    require(len(sys.argv)==6,"ARGUMENTS")
    main(*sys.argv[1:])
