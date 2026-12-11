"""Local-only author reference pilot. Never reads manuscript or changes production cache/output.

prepare: public model assets only, no reference read.
run: offline render of a bounded 2x2 experiment, private output, no upload.
"""
import argparse,hashlib,html,json,math,os,shutil,subprocess,sys,tempfile,time,unittest,wave
from pathlib import Path
from core import MODEL as BASE,REV as BASE_REV
from stress_cf_fetch import MODEL as CF,REV as CF_REV
from private_pilot_preflight import check_ref,check_model,check_output,outside_git,digest,require

CASES=(
 ("flower","В саду́ цвёл и́рис, а над цветко́м кружи́лась ба́бочка."),
 ("candy","Она́ купи́ла сли́вочный ири́с и угости́ла дру́га."),
 ("castle","На холме́ стоя́л ста́рый за́мок, окружённый лесо́м."),
 ("lock","Смотри́тель прове́рил замо́к на воро́тах и убра́л ключ.")
)
ARMS=("base-plain","base-marked","cf-plain","cf-marked")
SEED=211
def cases_for(model):
    return [(f"{case}-{model}-{mode}",marked.replace("\u0301","") if mode=="plain" else marked,marked.replace("\u0301",""),mode) for case,marked in CASES for mode in ("plain","marked")]
def validate_cases():
    allrows=cases_for("base")+cases_for("cf")
    require(len(allrows)==len({r[0] for r in allrows})==16,"CASES")
    for a,b in zip(cases_for("base"),cases_for("cf")):
        require(a[1:]==b[1:],"PAIR_IDENTITY")
    for i in range(0,8,2):
        a,b=cases_for("base")[i:i+2]
        require(a[1]==b[1].replace("\u0301","")==a[2]==b[2] and a[1]!=b[1],"ENCODING_CONTRAST")
def local_only():
    require(not os.environ.get("GITHUB_ACTIONS") and not os.environ.get("KAGGLE_KERNEL_RUN_TYPE") and not os.environ.get("COLAB_RELEASE_TAG"),"LOCAL_ONLY")
def private_dir(p):
    p=p.expanduser().resolve()
    require(outside_git(p),"PRIVATE_WORK_OUTSIDE_GIT_REQUIRED")
    p.mkdir(mode=0o700,parents=True,exist_ok=True)
    require(p.is_dir() and not p.is_symlink() and (p.stat().st_mode & 0o077)==0,"PRIVATE_WORK_PERMISSIONS")
    return p
def prepare(project,work):
    # Public model downloads only. Existing base HF cache may be reused; no chapter data read.
    from model_fetch import fetch
    from stress_cf_fetch import main as fetch_cf
    # Copy no production files; use a separate cache if exact base is not present locally.
    existing=project/"models/hf/hub"
    base_cache=existing if (existing/("models--"+BASE.replace("/","--"))/"snapshots"/BASE_REV).is_dir() else work/"base-cache"
    for key in ("HF_HUB_OFFLINE","TRANSFORMERS_OFFLINE"):os.environ.pop(key,None)
    os.environ.update(HF_HUB_DISABLE_IMPLICIT_TOKEN="1",HF_HUB_DISABLE_TELEMETRY="1")
    base=fetch(base_cache,work/"base-receipt.json")
    fetch_cf(work/"cf-cache",work/"cf-receipt.json",work/"cf-path.json")
    cf=Path(json.loads((work/"cf-path.json").read_text())["path"])
    check_model(base,work/"base-receipt.json",BASE,BASE_REV)
    check_model(cf,work/"cf-receipt.json",CF,CF_REV)
    (work/"model-paths.json").write_text(json.dumps({"base":str(base),"cf":str(cf)}))
    print("PUBLIC_MODELS_VERIFIED",flush=True)
def stage_reference(project,work):
    source=project/"ref";dest=work/"reference"
    require(not dest.exists(),"REFERENCE_ALREADY_STAGED")
    # Publish a fully validated staged reference, not a half-written folder.
    with tempfile.TemporaryDirectory(prefix=".ref-stage-",dir=work) as tmp:
        stage=Path(tmp)/"reference";stage.mkdir(mode=0o700)
        for name in ("ref_ch1.wav","ref_ch1.txt"):
            p=(source/name).resolve(strict=True)
            require(p.is_file() and p.is_relative_to(project.resolve()) and p.stat().st_size<=16*1024*1024,"REF_SOURCE")
            shutil.copyfile(p,stage/name)
        check_ref(stage/"ref_ch1.wav",stage/"ref_ch1.txt")
        stage.rename(dest)
    return dest
def worker(model_name,work,out):
    local_only();validate_cases()
    require(os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("TRANSFORMERS_OFFLINE")=="1" and os.environ.get("CUDA_VISIBLE_DEVICES")=="","OFFLINE_CPU_REQUIRED")
    require(model_name in ("base","cf"),"MODEL")
    model_path=Path(json.loads((work/"model-paths.json").read_text())[model_name])
    model,revision=(BASE,BASE_REV) if model_name=="base" else (CF,CF_REV)
    receipt=work/(model_name+"-receipt.json")
    info=check_model(model_path,receipt,model,revision)
    ref=work/"reference";r=check_ref(ref/"ref_ch1.wav",ref/"ref_ch1.txt")
    import torch,numpy as np,soundfile as sf
    from qwen_tts import Qwen3TTSModel
    require(not torch.cuda.is_available(),"CPU_ONLY")
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    m=Qwen3TTSModel.from_pretrained(str(model_path),device_map="cpu",dtype=torch.float32,attn_implementation="sdpa",local_files_only=True)
    with torch.inference_mode():
        prompt=m.create_voice_clone_prompt(ref_audio=str(ref/"ref_ch1.wav"),ref_text=(ref/"ref_ch1.txt").read_text(encoding="utf-8").strip(),x_vector_only_mode=False)
    require(len(prompt)==1 and prompt[0].icl_mode and not prompt[0].x_vector_only_mode,"PROMPT_MODE")
    rows=[]
    for name,text,expected,mode in cases_for(model_name):
        torch.manual_seed(SEED)
        cap=math.ceil((3000+len(expected)*100)*1.5*12/1000)
        t=time.monotonic()
        with torch.inference_mode():
            wavs,sr=m.generate_voice_clone(text=text,language="Russian",voice_clone_prompt=prompt,temperature=1.,max_new_tokens=cap)
        require(len(wavs)==1 and sr==24000,"AUDIO_CONTRACT")
        a=np.asarray(wavs[0],dtype=np.float32)
        require(a.ndim==1 and a.size>=2400 and np.isfinite(a).all() and a.size/sr<cap/12*.95,"WAVEFORM_OR_CAP")
        require(1e-5<float(np.sqrt(np.mean(a*a))) and float(np.max(np.abs(a)))<=1,"WAVEFORM_RANGE")
        p=out/(name+".wav");require(not p.exists(),"NO_OVERWRITE")
        sf.write(p,a,sr,format="WAV",subtype="PCM_16")
        with wave.open(str(p),"rb") as f:require((f.getnchannels(),f.getsampwidth(),f.getframerate(),f.getnframes())==(1,2,sr,a.size),"WAV_VERIFY")
        rows.append({"id":name,"audio":p.name,"sha256":digest(p),"text":expected,"input":text,"mode":mode,"model":model,"revision":revision,"seed":SEED,"seconds":a.size/sr,"inference_seconds":time.monotonic()-t})
        (out/(name+".json")).write_text(json.dumps(rows[-1],ensure_ascii=False,indent=2))
        print("AUTHOR_PILOT_CLIP",name,flush=True)
    (out/(model_name+"-evidence.json")).write_text(json.dumps({"rows":rows,"reference_sha256":r["audio_sha256"],"reference_text_sha256":r["text_sha256"],"model_receipt_sha256":info["receipt_sha256"],"research_only":True,"release_authorized":False},ensure_ascii=False,indent=2))
def report(work,out):
    e=[json.loads((out/(model+"-evidence.json")).read_text()) for model in ("base","cf")]
    require(len({x["reference_sha256"] for x in e})==1 and len({x["reference_text_sha256"] for x in e})==1,"REFERENCE_IDENTITY")
    rows=[r for x in e for r in x["rows"]]
    require(len(rows)==16 and {r["id"] for r in rows}=={r[0] for r in cases_for("base")+cases_for("cf")},"CASE_SET")
    for r in rows:require(digest(out/r["audio"])==r["sha256"],"FINAL_HASH")
    # Deterministic ordering hides arm labels in UI, while manifest remains local.
    import random
    random.Random(731).shuffle(rows)
    page=['<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Голос автора — A/B</title><style>body{font:16px/1.5 system-ui;max-width:760px;margin:auto;padding:16px}section{border-bottom:1px solid #888;padding:12px}audio{width:100%}select,textarea{font:inherit;margin:4px}</style><h1>Голос автора — закрытый тест</h1><p>Оцени ударения, текст, естественность и сходство с голосом автора. Ничего не отправляется автоматически. Скопируй оценки только без аудиофайлов, если захочешь.</p>']
    for i,r in enumerate(rows,1):
        # IDs contain only blind ordinal on screen, source names visible via browser tools.
        page.append(f'<section data-id="{i}"><h2>Запись {i:02}</h2><p>{html.escape(r["text"])}</p><audio controls preload="metadata" src="{html.escape(r["audio"])}"></audio>')
        for field,title in (("stress","Ударения"),("lexical","Текст"),("naturalness","Естественность"),("identity","Сходство с автором")):
            page.append(f'<label>{title} <select data-field="{field}"><option value="">Не оценено</option><option value="correct">Хорошо</option><option value="wrong">Проблема</option><option value="unclear">Неясно</option></select></label>')
        page.append('<textarea placeholder="Замечания"></textarea></section>')
    page.append('<button id="copy">Показать оценки</button><pre id="result" style="white-space:pre-wrap"></pre><script>document.getElementById("copy").onclick=()=>{const rows=[...document.querySelectorAll("section")].map(s=>({id:Number(s.dataset.id),...Object.fromEntries([...s.querySelectorAll("select")].filter(x=>x.value).map(x=>[x.dataset.field,x.value])),note:s.querySelector("textarea").value}));document.getElementById("result").textContent=JSON.stringify({test:"AUTHOR-LOCAL-AB",ratings:rows},null,2)}</script>')
    (out/"listen.html").write_text("".join(page),encoding="utf-8")
    (out/"blind-key.json").write_text(json.dumps({"research_only":True,"release_authorized":False,"rows":[{"blind_id":i,**r} for i,r in enumerate(rows,1)]},ensure_ascii=False,indent=2))
def run(project,work):
    require((work/"model-paths.json").is_file(),"PREPARE_PUBLIC_MODELS_FIRST")
    out=work/"takes";check_output(out)
    ref=work/"reference"
    if not ref.exists():stage_reference(project,work)
    else:check_ref(ref/"ref_ch1.wav",ref/"ref_ch1.txt")
    out.mkdir(mode=0o700)
    env=dict(os.environ,HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",HF_HUB_DISABLE_TELEMETRY="1",HF_HUB_DISABLE_IMPLICIT_TOKEN="1",CUDA_VISIBLE_DEVICES="",TORCH_FORCE_WEIGHTS_ONLY_LOAD="1")
    for model in ("base","cf"):
        # Local private logs only; never upload or paste raw logs.
        print("AUTHOR_PILOT_STAGE",model,flush=True)
        with (out/(model+".private.log")).open("xb") as log:
            try:
                subprocess.run([sys.executable,str(Path(__file__).resolve()),"_worker",model,str(work),str(out)],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=1800,check=True)
            except subprocess.TimeoutExpired:
                raise ValueError("AUTHOR_PILOT_TIMEOUT_"+model) from None
            except subprocess.CalledProcessError:
                raise ValueError("AUTHOR_PILOT_WORKER_FAILED_"+model) from None
    report(work,out)
    print("AUTHOR_PILOT_TECHNICAL_PASS 16; human review required",flush=True)
class Tests(unittest.TestCase):
    def test_matrix(self):validate_cases()
    def test_source_stage(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);project=root/"project";(project/"ref").mkdir(parents=True)
            work=root/"work";work.mkdir(mode=0o700)
            t=project/"ref/ref_ch1.txt";t.write_text("Это тестовая фраза для проверки.")
            w=project/"ref/ref_ch1.wav"
            with wave.open(str(w),"wb") as f:
                f.setparams((1,2,16000,0,"NONE","not compressed"));f.writeframes(b"\x01\x00"*48000)
            a=stage_reference(project,work)
            self.assertEqual(digest(a/w.name),digest(w))
            self.assertEqual(digest(a/t.name),digest(t))
            with self.assertRaisesRegex(ValueError,"REFERENCE_ALREADY_STAGED"):stage_reference(project,work)
    def test_incomplete_stage(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);project=p/"project";(project/"ref").mkdir(parents=True)
            work=p/"work";work.mkdir()
            with self.assertRaises(FileNotFoundError):stage_reference(project,work)
            self.assertFalse((work/"reference").exists())
    def test_git_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/".git").mkdir()
            with self.assertRaisesRegex(ValueError,"PRIVATE_WORK_OUTSIDE_GIT"):private_dir(p/"work")
    def test_worker_cloud_block(self):
        from unittest.mock import patch
        with patch.dict(os.environ,{"GITHUB_ACTIONS":"true"}):
            with self.assertRaisesRegex(ValueError,"LOCAL_ONLY"):local_only()
def main():
    if sys.argv[1:]==["--test"]:unittest.main(argv=[sys.argv[0]]);return
    local_only();os.umask(0o077);validate_cases()
    if sys.argv[1:2]==["_worker"]:
        require(len(sys.argv)==5,"WORKER_ARGS");worker(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]));return
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("phase",choices=["prepare","run"])
    a.add_argument("--project",type=Path,required=True)
    a.add_argument("--work",type=Path,required=True)
    x=a.parse_args();project=x.project.expanduser().resolve(strict=True)
    require((project/"config.yaml").is_file(),"PROJECT_ROOT")
    work=private_dir(x.work)
    if x.phase=="prepare":prepare(project,work)
    else:run(project,work)
if __name__=="__main__":main()
