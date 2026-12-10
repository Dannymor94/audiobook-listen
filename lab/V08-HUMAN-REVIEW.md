# V08 human stress review — 2026-12-10

Source run 48397834646; exact excerpt SHA-256 values match published manifest.
User returned ten labels, no notes. 7/10 correct; 3/6 contextual homographs or
inflected homographs correct; 4/4 ordinary lexical stress correct.
All three errors: 01 castle (за́мок), 04 suffering (му́ку), 05 instrument (орга́н).
Do not infer which wrong syllable was heard: the reviewer did not specify it.

The selected V07 preview was ranked solely by lexical ASR exactness, CER/WER,
then ID, not stress. The pinned original QC rows show 01 and 04 have two
lexically exact candidates (plain, uppercase); 05 uppercase is not lexically
exact. On tie, plain sorts before uppercase. 03 was repaired using seed73,
with both retry candidates exact and plain selected by tie-break.
A correct text transcription cannot certify correct stress.
This is a diagnostic of public synthetic Qwen samples, not book accuracy or
author voice quality. No release authorization.

Next: pair review of the three failures, using the existing immutable WAVs.
Compare heard stress separately from lexical completeness. If none pass both
criteria, use bounded CPU A/B with alternate encoding, then a held-out
contextual test; do not globally replace homographs or accept word-specific
overfitting. Preserve existing accepted samples and hashes.
