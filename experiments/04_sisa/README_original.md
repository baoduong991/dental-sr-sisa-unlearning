# Reviewer #3 — reproducible classifier-level SISA experiment

## Setup
Python 3.10+, `pip install -r requirements.txt`. Extract `Secondpart.rar` with a RAR5-compatible tool (7-Zip / unrar) into a directory containing `train`, `valid`, `test` with `imgs/` and `_annotations.coco.json`.

## Run
```
python -m unittest -v test_sisa.py
python run_experiment.py --root /path/to/Secondpart --out evidence_results --forget 8
```
For class-level deletion sensitivity, repeat `--forget 1`, etc., with a **fresh invocation** per class. Output: `metrics.csv`, `verification.json`, `split_audit.json`, `manifest.json`, and per-split `.npz` probabilities.

## Scientific interpretation
- Each expert sees only its own disjoint classes. A uniform, **fixed and non-learned** mixture of conditional class probabilities yields a normalized multiclass distribution. It is a valid mathematical mixture but **not a calibrated posterior** and can perform worse than a global classifier. Do not present it as original SISA probability averaging with common class support.
- Singleton shards are constant-label experts, not LogisticRegression fits. Empty shards are excluded and weights renormalized.
- Deletion retrains only the affected expert; unaffected experts are unchanged. The reference retrains **the same sharded architecture** from scratch on retained data. This is a deterministic algorithmic exactness check under the model's assumptions, not a privacy guarantee.
- The reference is NOT a global Logistic Regression model. Add a separate global LR baseline if desired; do not confuse model architecture comparisons with forgetting verification.
- This is **tooth-crop raw-image classifier-level unlearning only**. It does NOT demonstrate unlearning of a super-resolution network, and does NOT establish a gain from SR. To study SR impact, train SR exclusively on allowed training radiographs, generate split-aligned SR crops, and rerun the identical classifier protocol.
- Filename stems are only heuristic radiograph identifiers; split audit does not establish patient-level separation. An independent source-radiograph ID manifest is required before making a definitive source-disjoint claim.
- A zero probability for a deleted label is by design, NOT evidence of forgetting. Comparison with the scratch reference checks equivalence only. Membership inference, calibrated probabilities, clinical validity, and privacy remain unverified.
- Timing is wall-clock; benchmark multiple independent runs on specified hardware and report distributions before publication.
- Do not use this prototype's outputs as final paper evidence without independent inspection, rerun, and audit.
