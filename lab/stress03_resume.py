import gc
import hashlib
import re
import json
import os
from pathlib import Path
import resource
import shutil
import wave as wavfile
import sys
import time

# Public synthetic fixture only; no author or book data.
OUT = Path("result")
OUT.mkdir(exist_ok=True)
SPEC = json.loads("[{\"id\":\"01\",\"label\":\"A1\",\"text\":\"Я плач+у от б+оли.\",\"targets\":[\"плачу\"]},{\"id\":\"02\",\"label\":\"A2\",\"text\":\"Я пл+ачу за бил+ет.\",\"targets\":[\"плачу\"]},{\"id\":\"03\",\"label\":\"A3\",\"text\":\"На стен+е полк+и.\",\"targets\":[\"полки\"]},{\"id\":\"04\",\"label\":\"A4\",\"text\":\"На пар+аде п+олки.\",\"targets\":[\"полки\"]},{\"id\":\"05\",\"label\":\"B1\",\"text\":\"В мешк+е мук+а.\",\"targets\":[\"мука\"]},{\"id\":\"06\",\"label\":\"B2\",\"text\":\"Жизнь как м+ука.\",\"targets\":[\"мука\"]},{\"id\":\"07\",\"label\":\"B3\",\"text\":\"В з+але орг+ан.\",\"targets\":[\"орган\"]},{\"id\":\"08\",\"label\":\"B4\",\"text\":\"С+ердце +это +орган.\",\"targets\":[\"орган\"]},{\"id\":\"09\",\"label\":\"C1\",\"text\":\"Мы д+елаем в+ыбор.\",\"targets\":[\"делаем\"]},{\"id\":\"10\",\"label\":\"C2\",\"text\":\"Н+авык в+ажен.\",\"targets\":[\"навык\"]},{\"id\":\"11\",\"label\":\"C3\",\"text\":\"Барсук+и спят.\",\"targets\":[\"барсуки\"]},{\"id\":\"12\",\"label\":\"C4\",\"text\":\"Он г+олоден.\",\"targets\":[\"голоден\"]},{\"id\":\"13\",\"label\":\"C5\",\"text\":\"Встр+етил нах+ала.\",\"targets\":[\"нахала\"]},{\"id\":\"14\",\"label\":\"C6\",\"text\":\"П+онял нам+ерение.\",\"targets\":[\"намерение\"]},{\"id\":\"15\",\"label\":\"D1\",\"text\":\"В мешк+е м+ука.\",\"targets\":[\"мука\"]},{\"id\":\"16\",\"label\":\"D2\",\"text\":\"Жизнь как мук+а.\",\"targets\":[\"мука\"]},{\"id\":\"17\",\"label\":\"D3\",\"text\":\"В з+але +орган.\",\"targets\":[\"орган\"]},{\"id\":\"18\",\"label\":\"D4\",\"text\":\"С+ердце +это орг+ан.\",\"targets\":[\"орган\"]},{\"id\":\"19\",\"label\":\"E1\",\"text\":\"Он звон+ит.\",\"targets\":[\"звонит\"]},{\"id\":\"20\",\"label\":\"E2\",\"text\":\"Вот катал+ог.\",\"targets\":[\"каталог\"]},{\"id\":\"21\",\"label\":\"E3\",\"text\":\"Вот догов+ор.\",\"targets\":[\"договор\"]},{\"id\":\"22\",\"label\":\"E4\",\"text\":\"Т+орты гот+овы.\",\"targets\":[\"торты\"]},{\"id\":\"23\",\"label\":\"E5\",\"text\":\"Щав+ель раст+ёт.\",\"targets\":[\"щавель\"]},{\"id\":\"24\",\"label\":\"E6\",\"text\":\"Так крас+ивее.\",\"targets\":[\"красивее\"]},{\"id\":\"25\",\"label\":\"F1\",\"text\":\"Я пл+ачу от б+оли.\",\"targets\":[\"плачу\"]},{\"id\":\"26\",\"label\":\"F2\",\"text\":\"Я плач+у за бил+ет.\",\"targets\":[\"плачу\"]},{\"id\":\"27\",\"label\":\"F3\",\"text\":\"На стен+е п+олки.\",\"targets\":[\"полки\"]},{\"id\":\"28\",\"label\":\"F4\",\"text\":\"На пар+аде полк+и.\",\"targets\":[\"полки\"]}]")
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
    assert len(targets) == 1
    return targets
TARGETS = {c["id"]: describe_case(c) for c in SPEC}
assert sum(map(len, TARGETS.values())) == 28
PAIRS = [["01","25"],["02","26"],["03","27"],["04","28"],["05","15"],["06","16"],["07","17"],["08","18"]]
for a,b in PAIRS:
    assert CASES[a].replace("+","") == CASES[b].replace("+","")
    assert len(CASES[a]) == len(CASES[b])
    assert TARGETS[a][0]["expected"] != TARGETS[b][0]["expected"]
REF = "Сег+одня т+ихое +утро. Мы см+отрим на р+еку. "
SEED = 42
STEPS = 16
report = {"scope": "public synthetic reference; pronunciation research only", "seed": SEED,
          "steps": STEPS, "model_revision": "f582b6e5897fe8a5835059405a8439d13bdf7684",
          "test": "CPU-STRESS-03", "workflow_run": int(os.environ.get("GITHUB_RUN_ID","0")), "status": "STARTED", "acoustic_verified": False, "cases": []}

def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

# Recover exact source run, never silently regenerate completed cases.
SOURCE_RUN = 47420707660
SOURCE_ARTIFACT = 15889627873
EXPECTED = json.loads("{\"10\":\"f2dcf083221ce8177c5bd6e3866dae08fd9beedd6bce80ad89a016040e3b979a\",\"11\":\"cbd65e498020b9a983e7e84c2f83fb4c17bff55a6ed53d18c364acb248fb47d3\",\"12\":\"564e9e60758d8b43137e996c11f2e0a304974ed7e9944844032d55a2bd2705b5\",\"13\":\"9d9160cf22c1848958d4d8ed2e59fe460fa8c6320ce19f6f02df176f98f68450\",\"14\":\"aaa6f2c118519f1facf9901a28d40ef22a36e0afa993f5b47dca2c6fab90e4db\",\"15\":\"e0fe357144c8612afde45317e72da9643d0f00ad4691e708b64f81b34c22eee7\",\"16\":\"88dcd11d7910588f86892961e1067d8d2f6e82ff542d749e3aab971efa3820f0\",\"17\":\"5ded883ce22c8a69c562918bf7d105d4b3a01b2163aa04c1dc73e480f57c8b98\",\"18\":\"5900a780e8c43c3f5d93785919c495b347677ad66539cb587a8174bc6e5e2fe0\",\"19\":\"932ec6a95b2e03f76a709a94a88df11da7e0deee13c35c28b2cabb409a41b606\",\"20\":\"df42f4ad3c35cdef5c3b509d072ccb6759c42b18e81033ae9a7dfb1cf0b1a843\",\"21\":\"34226d0a91e8b1a9b71eab62ca93c2b68655a0b0c430f963993a2cfa61ace918\",\"22\":\"653481c0bafb260e277a43d07c71bede58521a4fd94b677f303ae53b8bad2188\",\"23\":\"866fda0f556ed6b61d25e8e70c5c24f0992258cb39c83b3ce1f40ef8a0391fd4\",\"24\":\"c7860f167b550b20edfe0f06a53e83fa85bd01c0ccc6bb37cc56e7ee4b155e72\",\"25\":\"abdab5c0d177ae63b69eaed6e7082bf05e942ec1ff1e7476190e9678ff398b80\",\"26\":\"cc195ea5af3e272f40235a327f6ea9b97f8b63ffb224e68086544de168a55d7b\",\"27\":\"0258ef5ba3418994559283d18db813ee4f46b78e73b108c04c8bdf67dde59770\",\"01\":\"82022cab9ac28531fcf79bf5a74946b70b76c1348654fbcaca60499afd62539d\",\"02\":\"6210a431a9e28bbed2c5a95f86f67c6f0c271992ff3fd410b321f0d2312cd9b2\",\"03\":\"66e3db80641d99704eaaf6a6f86b237e338b75ad66da9fafd716293743632065\",\"04\":\"cfcfe0c52f82ff3ca3ed3854930053f8e4c4d0c28b7ad8b9134328005050a0ef\",\"05\":\"79d079c14ba7c5a0a10d14d1aa8c9100e44460ee95bfd06d8d1a68b9faa98dc9\",\"06\":\"6ee0bad9b7d68f9351676cda4d9bcc4705fbf72260541cc5adf222791585217a\",\"07\":\"7e117d3f6ea19e08a398d7ec8bc59cc7eb071a7071de801c1f098dfc6092c2df\",\"08\":\"deb75ff7159f2cf5b7f6e8874476570364dab36caf139bca56656989caa567aa\",\"09\":\"52e4033c1104063cf1058606e0a5ff0e4cd1aea39909ea6b86c91031dd9b1b97\"}")
previous_dir = Path(os.environ["RUNNER_TEMP"]) / "stress03-recovery"
previous = json.loads((previous_dir / "report.json").read_text())
assert previous["test"] == report["test"] and previous["workflow_run"] == SOURCE_RUN
assert previous["status"] == "PARTIAL" and previous["seed"] == SEED and previous["steps"] == STEPS
assert previous["model_revision"] == report["model_revision"] and previous["token_gate"] == "PASS"
assert len(previous["cases"]) == 27 and {c["id"] for c in previous["cases"]} == set(EXPECTED)
for c in previous["cases"]:
    key = c["id"]
    f = previous_dir / (key + ".wav")
    assert c["input"] == CASES[key] and c["targets"] == TARGETS[key]
    assert c["sha256"] == EXPECTED[key] == digest(f)
    with wavfile.open(str(f), "rb") as wav:
        assert wav.getnchannels() == 1 and wav.getsampwidth() == 2 and wav.getframerate() == 24000
        assert abs(wav.getnframes()/24000-c["seconds"]) < 1e-6
    shutil.copyfile(f, OUT / f.name)
    report["cases"].append({**c, "source_run": SOURCE_RUN})
report["recovery"] = {"source_run": SOURCE_RUN, "source_artifact": SOURCE_ARTIFACT, "reused":27, "missing":["28"]}
report["status"] = "PARTIAL"
print("RECOVERY_VERIFIED", len(report["cases"]), flush=True)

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
assert all(tokens[a] != tokens[b] for a,b in PAIRS)
report["token_gate"] = "PASS"
report["vocab_sha256"] = digest(assets / "vocab.txt")
report["marker_id"] = vocab["+"]
report["input_token_ids"] = tokens
assert previous["input_token_ids"] == tokens and previous["vocab_sha256"] == report["vocab_sha256"]
persist()
print("TOKEN_GATE_PASS", vocab["+"], flush=True)

checkpoint = assets / "espeech_tts_rlv2.pt"
report["model_sha256"] = digest(checkpoint)
assert report["model_sha256"] == "2422df03cd4e939411edae06ab063b89340f70a6dee8cdeab812c4add1bdaa6c"
vocoder_path = assets / "vocos"
assert digest(vocoder_path / "pytorch_model.bin") == "97ec976ad1fd67a33ab2682d29c0ac7df85234fae875aefcc5fb215681a91b2a"
report["reference_sha256"] = digest(assets / "reference.wav")
assert previous["reference_sha256"] == report["reference_sha256"], "REFERENCE_CHANGED"
assert previous["model_sha256"] == report["model_sha256"]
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
    if key in EXPECTED:
        continue
    assert key == "28"
    start = time.monotonic()
    duration = ref_frames + max(95, int(1.35 * ref_frames * len(text.encode("utf-8")) / len(REF.encode("utf-8"))))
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
    report["cases"].append({"id": key, "input": text, "targets": TARGETS[key], "source_run": report["workflow_run"],
                            "raw_peak": raw_peak, "listen_gain": listen_gain,
                            "seconds": len(wave)/24000, "elapsed": round(time.monotonic()-start,3),
                            "sha256": digest(path)})
    report["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    report["status"] = "PARTIAL"
    persist()
    print("WAV_READY", key, report["cases"][-1], flush=True)
assert len(report["cases"]) == 28
assert {c["id"]:c["sha256"] for c in report["cases"] if c["id"] in EXPECTED} == EXPECTED
assert sum(c["source_run"] == report["workflow_run"] for c in report["cases"]) == 1
report["status"] = "GENERATED_UNRATED"
persist()
# Public, UI-facing manifest deliberately omits expected stress and marked input.
order = [c["id"] for c in SPEC]
labels = {c["id"]:c["label"] for c in SPEC}
by_id = {c["id"]:c for c in report["cases"]}
manifest = {"test":"CPU-STRESS-03","model":"ESpeech RL-V2","workflow_run":report["workflow_run"],
            "status":"GENERATED_UNRATED","total_targets":28,
            "samples":[{"id":key,"label":labels[key],"text":CASES[key].replace("+",""),
                        "audio":key+".wav","sha256":by_id[key]["sha256"],"seconds":by_id[key]["seconds"],
                        "targets":[{k:v for k,v in t.items() if k!="expected"} for t in TARGETS[key]]}
                       for i,key in enumerate(order)]}
(OUT / "manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
print("BATCH_READY", len(manifest["samples"]), manifest["total_targets"], flush=True)

