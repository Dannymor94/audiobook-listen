# V11 next stage and detector qualification
V11 rerender 48645389437 is in progress. Do not select or publish the lost first run.
QC implementation is prepared for exact rerender run/job; the independent
log pins must be populated after successful artifact transport and before QC.
ASR model and scoring follow V10; no automatic stress acceptance.
Meter2 source inspection runs independently, downloads only three small
text files at a pinned upstream revision, verifies Git blob identities and
parses AST without executing third-party source or loading pickle weights.
Research only. After audit decide safe loading, alignment and CPU test on
the 12 full human-rated clips. Excerpt calibration separately. 
