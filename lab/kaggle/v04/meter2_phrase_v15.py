"""Independent adaptation of the audited CTC+MLP method. Research only."""
import hashlib,json,math,os,re,sys,wave
from pathlib import Path
from core import require
from meter2_assets import CTC_REV,FILES
from meter2_head_preflight import HEAD_HASH
V=set("аеёиоуыэюя")
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def main(assets,root,blind,out):
    require(os.environ.get("CUDA_VISIBLE_DEVICES")=="" and os.environ.get("HF_HUB_OFFLINE")=="1" and os.environ.get("TORCH_FORCE_WEIGHTS_ONLY_LOAD")=="1","CPU_OFFLINE")
    import torch,torchaudio,numpy as np
    from transformers import Wav2Vec2ForCTC,Wav2Vec2FeatureExtractor
    require(torch.version.cuda is None and not torch.cuda.is_available(),"CPU")
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    receipt=json.loads((assets/"receipt.json").read_text())
    require(receipt["ctc_revision"]==CTC_REV and receipt["head_sha256"]==HEAD_HASH and set(receipt["files"])==set(FILES),"RECEIPT")
    for n,h in receipt["files"].items():require(sha(assets/"ctc"/n)==h,"ASSET_CHANGED")
    hp=assets/"head.pt";require(sha(hp)==HEAD_HASH,"HEAD_CHANGED")
    require(not torch.serialization.get_unsafe_globals_in_checkpoint(hp),"HEAD_GLOBALS")
    require(not torch.serialization.get_unsafe_globals_in_checkpoint(assets/"ctc/pytorch_model.bin"),"CTC_GLOBALS")
    ck=torch.load(hp,map_location="cpu",weights_only=True)
    require(ck["D"]==2048 and ck["model"]=="mlp" and ck["hidden"]==256 and ck["nctx"]==0 and [tuple(f) for f in ck["feats"]]==[("ctc",12),("ctc",19)],"HEAD_CONTRACT")
    net=torch.nn.Module()
    net.norm=torch.nn.LayerNorm(2048)
    net.proj=torch.nn.Sequential(torch.nn.Dropout(ck["drop"]),torch.nn.Linear(4096,256),torch.nn.GELU(),torch.nn.Dropout(ck["drop"]))
    net.out=torch.nn.Linear(256,1)
    net.load_state_dict(ck["state"],strict=True);net.eval()
    mu,sd=ck["mu"],ck["sd"]
    require(mu.numel()==2048 and sd.numel()==2048 and torch.isfinite(mu).all().item() and torch.isfinite(sd).all().item() and (sd>0).all().item(),"NORMALIZATION")
    model=Wav2Vec2ForCTC.from_pretrained(str(assets/"ctc"),local_files_only=True,use_safetensors=False,weights_only=True,trust_remote_code=False).eval()
    proc=Wav2Vec2FeatureExtractor.from_pretrained(str(assets/"ctc"),local_files_only=True)
    vocab=json.loads((assets/"ctc/vocab.json").read_text())
    blank=model.config.pad_token_id
    require(type(blank) is int and "|" in vocab and vocab["|"]!=blank,"VOCAB")
    def tok(c):
        for x in (c.lower(),c.upper(),c.lower().replace("ё","е"),c.upper().replace("Ё","Е")):
            if x in vocab:return vocab[x]
        raise ValueError("unmapped letter "+c)
    print("METER2_CPU_MODELS_READY",flush=True)
    def predict(row):
        require(set(row)=={"id","audio","sha256","target","text"},"BLIND_SCHEMA")
        p=(root/row["audio"]).resolve();require(p.is_relative_to(root.resolve()) and sha(p)==row["sha256"],"AUDIO_PIN")
        words=re.findall(r"[а-яё]+",row["text"].lower())
        require(words.count(row["target"])==1,"TARGET")
        i=words.index(row["target"]);ids=[];offset=[]
        for j,w in enumerate(words):
            if j:ids.append(vocab["|"])
            offset.append(len(ids));ids.extend(tok(c) for c in w)
        require(blank not in ids,"BLANK_TARGET")
        with wave.open(str(p),"rb") as f:
            require(f.getnchannels()==1 and f.getsampwidth()==2 and f.getframerate()==24000,"WAV")
            y=torch.from_numpy(np.frombuffer(f.readframes(f.getnframes()),dtype="<i2").copy()).float()/32768
        raw=y.numpy().copy()
        require(raw.size>=2400 and np.isfinite(raw).all() and np.max(np.abs(raw))>1e-5,"SIGNAL")
        # Short-window impulse candidates, not an artifact classifier.
        win=240; candidates=[]
        for start in range(0,len(raw)-win,win):
            b=raw[start:start+win];d=np.abs(np.diff(b));rms=float(np.sqrt(np.mean(b*b)))
            candidates.append({"seconds":(start+int(d.argmax())+1)/24000,"peak_delta":float(d.max()),"rms":rms,"delta_rms_ratio":float(d.max()/max(rms,1e-4))})
        transients=[]
        for z in sorted(candidates,key=lambda x:x["peak_delta"],reverse=True):
            if all(abs(z["seconds"]-x["seconds"])>=0.05 for x in transients):transients.append(z)
            if len(transients)==8:break
        y=torchaudio.functional.resample(y,24000,16000)
        with torch.inference_mode():
            inp=proc(y.numpy(),sampling_rate=16000,return_tensors="pt").input_values
            o=model(inp,output_hidden_states=True)
            # Unconstrained CTC decoding; no reference text in this decode.
            from itertools import groupby
            inv={v:k for k,v in vocab.items()}
            chars=[inv.get(k,"<unk>") for k,_ in groupby(o.logits[0].argmax(-1).tolist()) if k!=blank]
            transcript="".join(chars).replace("|"," ").strip().lower()
            lp=o.logits.log_softmax(-1)
            path,prob=torchaudio.functional.forced_align(lp,torch.tensor([ids],dtype=torch.int32),blank=blank)
            spans=torchaudio.functional.merge_tokens(path[0],prob[0].exp(),blank=blank)
            require([s.token for s in spans]==ids,"ALIGNMENT_TOKEN_MISMATCH")
            report=[]
            for j,word in enumerate(words):
                ss=spans[offset[j]:offset[j]+len(word)]
                require(len(ss)==len(word),"WORD_SPAN")
                confidence=float(sum(z.score for z in ss)/len(ss))
                # CTC token spans are approximate anchors, not measured phoneme boundaries.
                letters=[{"letter":c,"start":int(z.start)*0.02,"end":int(z.end)*0.02,"confidence":float(z.score)} for c,z in zip(word,ss)]
                pos=[k for k,c in enumerate(word) if c in V]
                anchors=[letters[k] for k in pos]
                result={"word":word,"index":j,"start":letters[0]["start"],"end":letters[-1]["end"],"alignment":confidence,"letters":letters,"vowel_anchors":anchors,"observed_vowel":None}
                if len(pos)>=2:
                    h=[]
                    for k in pos:
                        z=ss[k]
                        require(0<=z.start<z.end<=o.logits.shape[1],"VOWEL_SPAN")
                        h.append(torch.cat([o.hidden_states[k][0,z.start:z.end].mean(0).half().float() for k in (12,19)]))
                    x=net.norm((torch.stack(h)-mu)/sd)
                    relative=x-x.mean(0,keepdim=True)
                    logits=net.out(net.proj(torch.cat([x,relative],dim=-1))).squeeze(-1)
                    scores=logits.softmax(-1)
                    require(torch.isfinite(scores).all().item(),"SCORES")
                    vals,idx=scores.sort(descending=True)
                    margin=float(vals[0]-vals[1]);best=int(idx[0])+1
                    result.update(observed_vowel=best if confidence>=0.5 and margin>=0.15 else None,raw_best=best,margin=margin,scores=scores.tolist(),raw_logits=logits.tolist())
                report.append(result)
            for z in transients:
                z["near_words"]=[w["word"] for w in report if w["start"]-0.1<=z["seconds"]<=w["end"]+0.1]
            return {"words":report,"ctc_transcript":transcript,"transient_candidates":transients,"audio_seconds":len(raw)/24000,"observed_vowel":report[i]["observed_vowel"]}
    data=json.loads(blind.read_text());require(data["scope"]=="full" and len(data["rows"])==12,"DATASET")
    results=[]
    for row in data["rows"]:
        try:r=predict(row)
        except Exception as e:r={"observed_vowel":None,"error":type(e).__name__+": "+str(e)[:160]}
        results.append({"id":row["id"],"sha256":row["sha256"],**r})
        print("PHRASE_DIAGNOSTIC",json.dumps(results[-1],ensure_ascii=False),flush=True)
    out.write_text(json.dumps({"schema":"phrase-diagnostics-v1","scope":"full","rows":results,"research_only":True},indent=2))
    require(any(x.get("words") for x in results),"PHRASE_DIAGNOSTIC_ALL_FAILED")
if __name__=="__main__":main(*map(Path,sys.argv[1:]))
