# Reviewer #3 — Source-radiograph-disjoint verification (Part 2)

## Scope and unchanged baseline
This audit reads the original Part 2 Roboflow COCO split and image files. It does not modify the split, classifier, SISA architecture, labels, or metrics.

## Observations
- 42 train images (1,255 annotated crops); 12 validation images (378); 6 test images (178).
- 828 unique cross-split image pairs compared.
- No cross-split collisions in the parsed pre-Roboflow filename stem, SHA-256 of file bytes, or SHA-256 of decoded RGB pixel bytes.
- Perceptual screen: 262 pairs have pHash Hamming distance <=12 or dHash distance <=10 (64-bit). These are **candidates**, not established duplicates. Panoramic radiographs have similar global anatomy, so false positives are expected.
- Closest candidate pHash distance: 6/64; closest dHash distance: 2/64. Inspect the contact sheet and CSV rather than inferring identity from hash alone.
- COCO metadata reports Roboflow export version 5, created 2024-07-15, but has no original radiograph accession, study UID, patient ID, or provenance mapping.

## Supported statement
"We audited the original Part 2 split at the radiograph-file level. The 42/12/6 training/validation/test radiograph files had no cross-split collisions in pre-export filename stems, SHA-256 file hashes, or decoded-pixel hashes. We additionally screened 828 cross-split pairs using perceptual hashes and manually flagged candidates for provenance review. Because authoritative source-radiograph and patient identifiers were unavailable, the audit cannot establish definitive source- or patient-level independence."

## Required before claiming definitive source disjointness
Obtain an authoritative mapping from each Roboflow-exported image to its original radiograph identifier, or obtain original radiographs and a documented matching procedure. Verify unique source IDs across train/validation/test, and regenerate all downstream evaluation if overlap is found. Do not interpret 262 perceptual candidate pairs as confirmed leakage.

## Reproduction
`python audit.py --root /path/to/secondpart_extracted --out /path/to/results`
Requires Python, Pillow, NumPy and SciPy. Outputs image_manifest.csv, perceptual_candidates.csv, closest_cross_split_pairs.csv, audit_summary.json, and a manually generated top20_visual_review.jpg.
