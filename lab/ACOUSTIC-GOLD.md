# Acoustic stress detector qualification
22 human labels, 14 correct and 8 wrong, exact audio hashes.
12 full phrases (7 correct, 5 wrong) can be passed to full-text forced alignment;
10 excerpts (7 correct, 3 wrong) require separate target alignment. Never pass a
full sentence as transcript of its excerpt. All share project contexts, so
this is diagnostic, not independent validation. No exact observed syllable
provided for negative human labels: score correct vs incorrect only.

Detector outputs observed vowel index (1-based), or null for abstention.
Expected vowel and human label are used only by the scorer, not prediction.
Reject duplicate/missing IDs, mismatched audio hashes, invalid vowel index.
Report coverage, false accepts, false rejects and abstention separately.
Even a diagnostic pass cannot authorize production. Independent held-out data,
alignment checks and license clearance required.

Candidates: meter2 upstream (research-only, Silero noncommercial outputs);
TeraAnaly acoustic stress+CTC, independently review API, weights and license.
No executable third-party detector imported or run in this change.
