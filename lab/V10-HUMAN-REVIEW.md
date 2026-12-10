# V10 human stress review — 2026-12-10

Six human ratings supplied by the owner; all six exact audio SHA-256 identities match the published manifest. All six target stresses rated correct. Lexical human ratings were not supplied; do not infer acceptance of full phrases.

| Metric | V08 matched contexts | V10 CF + acute |
|---|---:|---:|
| Human target stress | 3/6 | 6/6 |
| ASR lexical exact (normalized) | 6/6 | 4/6 |

All three earlier failures (01, 04, 05) repaired; three matched previously correct contexts still correct. 03 and 06 remain lexical review/repair candidates. Model and explicit stress encoding changed together, so this is not an isolated causal ablation. Six samples, one seed, synthetic reference: no generalization, author voice, licensing or production release claim.

V11: test 12 new public sentences (five contrastive pairs, two ordinary stress cases) and two seed73 repairs of V10 lexical disagreements; same pinned CF checkpoint, U+0301 input, unchanged expected text, CPU only. Preserve V10 audio and ratings. Independent ASR + human stress and lexical labels required; choose only candidates passing both. Later separate base+acute/CF+plain ablation, independently held-out larger evaluation, acoustic verifier validation, license review, and local author-voice acceptance. Research only; no full book render or GPU authorization.
