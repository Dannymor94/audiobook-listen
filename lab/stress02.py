import gc
import hashlib
import re
import json
import os
from pathlib import Path
import resource
import sys
import time

# Public synthetic fixture only; no author or book data.
OUT = Path("result")
OUT.mkdir(exist_ok=True)
SPEC = json.loads("[{\"id\":\"01\",\"text\":\"В мешк+е мук+а. Жизнь как м+ука. В з+але орг+ан. С+ердце +это +орган.\",\"targets\":[\"мука\",\"орган\"]},{\"id\":\"02\",\"text\":\"В мешк+е м+ука. Жизнь как мук+а. В з+але +орган. С+ердце +это орг+ан.\",\"targets\":[\"мука\",\"орган\"]},{\"id\":\"03\",\"text\":\"Я пл+ачу от б+оли. Я плач+у за бил+ет. На стен+е п+олки. На пар+аде полк+и.\",\"targets\":[\"плачу\",\"полки\"]},{\"id\":\"04\",\"text\":\"Я плач+у от б+оли. Я пл+ачу за бил+ет. На стен+е полк+и. На пар+аде п+олки.\",\"targets\":[\"плачу\",\"полки\"]},{\"id\":\"05\",\"text\":\"Он звон+ит. Катал+ог и догов+ор. Т+орты и щав+ель. Так крас+ивее.\",\"targets\":[\"звонит\",\"каталог\",\"договор\",\"торты\",\"щавель\",\"красивее\"]},{\"id\":\"06\",\"text\":\"Мы д+елаем в+ыбор. Н+авык в+ажен. Барсук+и спят. Он г+олоден. Встр+етил нах+ала, п+онял нам+ерение.\",\"targets\":[\"делаем\",\"навык\",\"барсуки\",\"голоден\",\"нахала\",\"намерение\"]}]")
CASES = {c["id"]: c["text"] for c in SPEC}
VOWELS = "аеёиоуыэюя"
def describe_case(c):
    targets = []
    words = re.findall(r"[А-Яа-яЁё+]+", c["text"])
    for idx, marked in enumerate(words):
        word = marked.replace("+", "").lower()
        if word not in c["targets"]:
            continue
        assert marked.count("+") == 1
        pos = marked.index("+")
        assert marked[pos+1].lower() in VOWELS
        expected = 1 + sum(ch.lower() in VOWELS for ch in marked[:pos])
        vowels = [i for i,ch in enumerate(word) if ch in VOWELS]
        targets.append({"word":word,"word_index":idx,"expected":expected,
                        "options":[word[:i]+word[i].upper()+word[i+1:] for i in vowels]})
    assert len(targets) == (4 if c["id"] in ("01","02","03","04") else 6)
    return targets
TARGETS = {c["id"]: describe_case(c) for c in SPEC}
assert sum(map(len, TARGETS.values())) == 28
for a,b in (("01","02"),("03","04")):
    assert CASES[a].replace("+","") == CASES[b].replace("+","")
    assert len(CASES[a]) == len(CASES[b])
    assert all(x["word_index"]==y["word_index"] and x["expected"]!=y["expected"] for x,y in zip(TARGETS[a],TARGETS[b]))
REF = "Сег+одня т+ихое +утро. Мы см+отрим на р+еку. "
SEED = 42
STEPS = 16
report = {"scope": "public synthetic reference; pronunciation research only", "seed": SEED,
          "steps": STEPS, "model_revision": "f582b6e5897fe8a5835059405a8439d13bdf7684",
          "test": "CPU-STRESS-02", "workflow_run": int(os.environ.get("GITHUB_RUN_ID","0")), "status": "STARTED", "acoustic_verified": False, "cases": []}

def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def persist():
    tmp = OUT / "report.tmp"
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(OUT / "report.json")

def report_failure(kind, value, tb):
    report["status"] = "FAILED_PARTIAL" if report["cases"] else "FAILED_NO_AUDIO"
    report["error"] = kind.__name__ + ": " + str(value)
    try:
        persist()
    finally:
        sys.__excepthook__(kind, value, tb)

sys.excepthook = report_failure

persist()
import torch
import torchaudio
import soundfile as sf
from f5_tts.model import CFM, DiT
from f5_tts.model.utils import get_tokenizer, convert_char_to_pinyin, list_str_to_idx
from vocos import Vocos
import numpy as np

assert not torch.cuda.is_available()
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.manual_seed(SEED)
assets = Path(os.environ["ASSETS"])
vocab, size = get_tokenizer(str(assets / "vocab.txt"), "custom")
assert "+" in vocab and vocab["+"] != 0
tokens = {}
for key, text in CASES.items():
    inp = REF + text
    chars = convert_char_to_pinyin([inp])[0]
    assert "".join(chars) == inp, repr(chars)
    assert all(c in vocab for c in chars), set(chars) - vocab.keys()
    ids = list_str_to_idx([chars], vocab)[0].tolist()
    assert ids.count(vocab["+"]) == inp.count("+")
    tokens[key] = ids
assert tokens["01"] != tokens["02"] and tokens["03"] != tokens["04"]
report["token_gate"] = "PASS"
report["vocab_sha256"] = digest(assets / "vocab.txt")
report["marker_id"] = vocab["+"]
report["input_token_ids"] = tokens
persist()
print("TOKEN_GATE_PASS", vocab["+"], flush=True)

checkpoint = assets / "espeech_tts_rlv2.pt"
report["model_sha256"] = digest(checkpoint)
assert report["model_sha256"] == "2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c"
vocoder_path = assets / "vocos"
assert digest(vocoder_path / "pytorch_model.bin") == "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
report["reference_sha256"] = digest(assets / "reference.wav")
audio, sr = sf.read(assets / "reference.wav", dtype="float32")
assert audio.ndim == 1 and 1 <= len(audio) / sr <= 10
audio = torch.from_numpy(audio).unsqueeze(0)
if sr != 24000:
    audio = torchaudio.functional.resample(audio, sr, 24000)
rms = audio.square().mean().sqrt().item()
assert rms > 0.001
gain = max(1.0, 0.1 / rms)
audio *= gain
ref_frames = audio.shape[-1] // 256

start = time.monotonic()
model = CFM(transformer=DiT(dim=1024, depth=22, heads=16, ff_mult=2, text_dim=512,
                           conv_layers=4, text_num_embeds=size, mel_dim=100),
            mel_spec_kwargs={"n_fft": 1024, "hop_length": 256, "win_length": 1024,
                             "n_mel_channels": 100, "target_sample_rate": 24000,
                             "mel_spec_type": "vocos"},
            odeint_kwargs={"method": "euler"}, vocab_char_map=vocab)
ckpt = torch.load(str(checkpoint), map_location="cpu", weights_only=True, mmap=True)
state = {k.removeprefix("ema_model."): v for k,v in ckpt["ema_model_state_dict"].items() if k not in ("initted", "step")}
for k in ("mel_spec.mel_stft.mel_scale.fb", "mel_spec.mel_stft.spectrogram.window"):
    state.pop(k, None)
model.load_state_dict(state, strict=True)
del ckpt, state
gc.collect()
model.eval()
vocoder = Vocos.from_hparams(str(vocoder_path / "config.yaml"))
vocoder.load_state_dict(torch.load(vocoder_path / "pytorch_model.bin", map_location="cpu", weights_only=True), strict=True)
vocoder.eval()
report["load_seconds"] = round(time.monotonic() - start, 3)
persist()
print("MODEL_LOAD_PASS", report["load_seconds"], flush=True)
for key, text in CASES.items():
    start = time.monotonic()
    duration = ref_frames + int(ref_frames * len(text.encode("utf-8")) / len(REF.encode("utf-8")))
    assert ref_frames < duration <= 1800
    with torch.inference_mode():
        generated, trajectory = model.sample(cond=audio, text=torch.tensor([tokens[key]], dtype=torch.long),
                       duration=duration, steps=STEPS, cfg_strength=2.0, sway_sampling_coef=-1.0, seed=SEED)
        del trajectory
        mel = generated[:, ref_frames:, :].float().permute(0, 2, 1)
        wave = vocoder.decode(mel).squeeze().cpu().numpy() / gain
    assert wave.ndim == 1 and 0.5 < len(wave) / 24000 < 20
    assert np.isfinite(wave).all() and np.sqrt(np.mean(wave**2)) > 0.001
    raw_peak = float(np.max(np.abs(wave)))
    listen_gain = min(1.0, 0.95 / raw_peak)
    wave = wave * listen_gain
    assert np.isfinite(wave).all() and np.max(np.abs(wave)) <= 0.951
    assert float(np.sqrt(np.mean(wave**2))) > 0.0001, "INAUDIBLE_AFTER_GAIN"
    print("LEVEL", key, raw_peak, listen_gain, flush=True)
    path = OUT / (key + ".wav")
    tmp_wav = OUT / (key + ".tmp.wav")
    sf.write(tmp_wav, wave, 24000, subtype="PCM_16")
    tmp_wav.replace(path)
    data, rate = sf.read(path)
    assert rate == 24000 and data.shape == wave.shape
    report["cases"].append({"id": key, "input": text, "targets": TARGETS[key],
                            "raw_peak": raw_peak, "listen_gain": listen_gain,
                            "seconds": len(wave)/24000, "elapsed": round(time.monotonic()-start,3),
                            "sha256": digest(path)})
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["status"] = "PARTIAL"
    persist()
    print("WAV_READY", key, report["cases"][-1], flush=True)
assert len(report["cases"]) == 6
report["status"] = "GENERATED_UNRATED"
persist()
# Public, UI-facing manifest deliberately omits expected stress and marked input.
order = ["04", "01", "06", "02", "05", "03"]
by_id = {c["id"]:c for c in report["cases"]}
manifest = {"test":"CPU-STRESS-02","model":"ESpeech RL-V2","workflow_run":report["workflow_run"],
            "status":"GENERATED_UNRATED","total_targets":28,
            "samples":[{"id":key,"label":chr(65+i),"text":CASES[key].replace("+",""),
                        "audio":key+".wav","sha256":by_id[key]["sha256"],"seconds":by_id[key]["seconds"],
                        "targets":[{k:v for k,v in t.items() if k!="expected"} for t in TARGETS[key]]}
                       for i,key in enumerate(order)]}
(OUT / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print("BATCH_READY", len(manifest["samples"]), manifest["total_targets"], flush=True)

