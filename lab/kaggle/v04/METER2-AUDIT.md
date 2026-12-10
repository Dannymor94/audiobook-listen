# Meter2 static audit findings
Run 48645888538 succeeded: 3 pinned text files verified, AST only.
meter2.py contains unpinned from_pretrained calls for CTC and Wav2Vec2-BERT,
a torch.load head, and judge/judge_multi. Upstream hardcheck uses
torch.package.PackageImporter.load_pickle; do not execute it.
Next inspect exact loading paths, model inventory, observed-vowel convention,
alignment failure and confidence behavior. Pin dependency snapshots, use
weights_only=True for supported tensor-only head or refuse, offline CPU.
No unreviewed upstream code or remote downloads during inference. Detector
does not become release gate until independent validation and licensing.
