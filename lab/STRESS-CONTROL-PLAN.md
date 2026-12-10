# STRESS-CONTROL — next research gate

Baseline: V08 human review 7/10, contextual 3/6, ordinary 4/4. Small diagnostic
sample only. V09-existing reuses six immutable Qwen CPU candidates; not a new
model test. Distinguish transcription accuracy from human stress labels.

## Candidate interventions
1. Keep original text immutable. Separate context-aware expected stress from
   model input. Compare current RUAccent and independent Silero Stress or
   Accentik on a held-out gold set; disagreement becomes review, not majority vote.
2. On identical public synthetic sentences and fixed voice reference, compare
   base plain, uppercase, combining acute U+0301, and stress-trained Qwen.
   Candidate: https://huggingface.co/siriusfreak/qwen3-tts-12hz-1.7b-ru-stress-cf
   (35 MB LoRA or merged checkpoint; upstream claims 96% counter-dictionary
   control, not independently verified; pin full revision and hashes, check
   data licensing before production; meter2 research-only caveat).
   Alternative: https://huggingface.co/sknyazev/qwen3-tts-12hz-1.7b-ru-stress-gguf
   (quantized route; separately qualify runtime/voice).
3. Research acoustic verifier meter2 with human gold and out-of-sample speakers,
   independently verify alignment, per-vowel decision, false accepts and
   abstentions. Never replace human labels with ASR exactness. License review.
4. Retry only failed chunks, never alter original wording; preserve accepted
   audio and cache identity. Explicit terminal review for unresolved cases.

## Gates (proposed, not measured)
- Regression: all 10 V08 cases pass lexical and human stress checks.
- Held-out: 60 contextual targets (including both meanings) plus 40 ordinary
  targets, at least two seeds; separate report for both categories; proposed
  >=98% human-correct, no unreviewed uncertain or failed item in release.
- Author voice and naturalness: local paired blind acceptance, no public voice
  upload. No full book render authorization until accepted.
- CPU first, no new GPU launch while canonical ledger is UNKNOWN. No paid
  resources, no hidden dependency or model switch.
