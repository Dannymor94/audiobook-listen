# Meter2 contract audit: follow-up
Run 48646369577 PASS static inspection. Shipped head 4,232,857 bytes,
SHA-256 323ffe740d6dd27f5aff63f1d767c596650399a7e7d544a2937cdb51cec21253.
Source explicitly calls torch.load(weights_only=False), not acceptable.
Source uses CTC alignment with unmarked text, zero-based best vowel,
posterior margin and alignment confidence; below confidence threshold abstain.
Source catches exceptions and returns empty results: adapter must report failures
and never convert them to passes. Shipped head reportedly CTC-only; check actual
feature metadata before deciding whether second encoder needed.
Preflight verifies head bytes, disallows unsafe globals, weights_only=True,
validates numeric state and normalization, records actual CTC revision and
inventory without downloading full CTC model. No upstream code execution.
Research-only license gate; no production use or claimed detector accuracy.
