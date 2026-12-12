# License and Gamebox return gate — 2026-12-12

## License evidence
- Base Qwen3-TTS 1.7B, exact snapshot fd4b254389122332181a7c3db7f27e918eec64e3: Apache-2.0 metadata verified at https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/tree/fd4b254389122332181a7c3db7f27e918eec64e3 . Provisional production candidate only; verify installed artifacts and preserve notices.
- Stress-CF: indexed model card at https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf states biggest-ru-book training material has no declared license. Exact pinned revision c16b3af README inaccessible in this review. Research only pending rights clarification, not a finding of infringement.
- RUAccent upstream https://github.com/Den4ikAI/ruaccent declares MIT for v1. Verify installed version and model/dictionary assets separately.
- Silero Stress https://github.com/snakers4/silero-stress/blob/master/LICENSE MIT. Distinguish from Silero TTS. Current TTS LICENSE_CIS is MIT; older licensing page describes noncommercial conditions. Do not apply newer terms retroactively to unidentified training versions.
- Whisper code and weights MIT https://github.com/openai/whisper/blob/main/README.md?plain=1 ; faster-whisper code MIT https://github.com/SYSTRAN/faster-whisper/blob/master/LICENSE . Verify exact local converted checkpoint.
- Russian CTC model https://huggingface.co/jonatasgrosman/wav2vec2-large-xlsr-53-russian declares Apache-2.0 and identifies Common Voice and CSS10. Verify exact snapshot.
- Meter2: indexed Stress-CF model card https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf?hardware=apple-m1-16gb explicitly recommends research use because its head used Silero-rendered training audio under noncommercial terms. Research only.
- Dictionary redistribution requires separate source/attribution review. Confirm author voice and manuscript rights, cover rights before release. No music for initial book. Not a legal clearance.

## Exact V15 retrospective
Source main b61f0b217da736789896478452769cfff2b532d4, run 48840428876. Seven ratings joined by exact audio SHA256 to manifest and QC. Stress 5 correct/2 wrong as submitted. Clip 9 ambiguous; preserve original rating; exclude from binary comparison. Six unambiguous: target classifier match on 5/5 human-correct and 1/1 explicit human defect (flower iris; margin 0.9999988079 and alignment 0.8471977487). All-marked-word check would flag that clip because another word (саду) mismatched, not because it detected the target error. Four explicitly lexical-correct ratings all have Whisper disagreement. Never regenerate solely on ASR mismatch. Tiny selected synthetic-reference retrospective, no independent generalization evidence. No automatic acceptance.

## Gamebox return gate
1. Stop workers; inspect hardware, disk, model/ref/latents and backups; run book readiness and generation context diagnostics in research branch. No overwrite of cache.
2. Resolve legacy unreceipted WAVs, stale manifests, queue conflicts and source omissions; verify actual local license inventory. Compare short private author-voice samples; no external upload or effects.
3. Human checks stress, missing words, rhythm, voice, artifacts. Base production candidate only; CF/Meter2 remain research. No approval based on acoustic confidence, dictionary agreement, ASR or hashes alone.
4. Transaction mode off: context worker revalidation, cache compatibility, disk retention and real power-loss testing unresolved. Do not activate transaction mode or requeue interrupted work until resolved.
5. Owner approves bounded chapter render only after author-voice pilot, then selective repair, exact candidate assembly and final listening. Full book export separate approval.

Matrix CI 48951526335 and K04 48951526318 success; structural tests only. Earlier dictionary evidence not exhaustively independently reverified. 46 source-supported, 50 secondary, 4 variant holds as previously recorded; not 100 certified gold labels. No new render or actual local inventory.
