# Phase 2 measured evidence — 2026-11-21

Experiment: class-aware independent LR experts, fixed uniform mixture; forget class 8. Actual run on extracted Secondpart.rar.

Data: train 1255 tooth crops / 42 filename stems; validation 378 / 12; test 178 / 6. Filename-stem overlaps across splits: none. Patient/source disjointness not independently established.

After forgetting class 8: retained train 1132, validation 341, test 162. Test retained accuracy 0.2345679012, macro-F1 0.2272270030. Validation retained accuracy 0.2580645161, macro-F1 0.2580522435. Train retained accuracy 0.2985865724, macro-F1 0.3142447349.

Localized vs independently re-fitted same sharded architecture: prediction agreement 1.0, mean L1 probability difference 0, max absolute probability difference 0 on train/validation/test.

One-run timings: localized 0.072286151 seconds; full reference 1.15787857 seconds; speedup 16.017986. Timing is NOT repeated benchmark.

Critical: low retained accuracy. This experiment cannot support strong classification utility claims. No SR network evaluated, no MIA, no proof of patient-level split or privacy deletion. This is classifier-only deterministic reference equivalence, not whole pipeline forgetting. Zero accuracy on forgotten class is expected because deleted class is absent from output vocabulary and is NOT independent forgetting proof.

Reproduce: python run_experiment.py --root /path/to/extracted/Secondpart --out evidence_run --forget 8
