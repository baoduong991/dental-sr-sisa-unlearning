# A Unified Framework for Super-Resolution and Class-Level Unlearning in Panoramic Dental Radiographs

## Experimental Results

### Table 5. Super-resolution performance comparison

Evaluation on six held-out radiographs from Subset 3.

| Method | PSNR (dB) | SSIM |
|---|---:|---:|
| Bicubic ×4 | 39.2848 | 0.9851 |
| SRNet (epoch 6) | 30.9798 | 0.8688 |

### Table 6. Quantitative comparison of reconstruction fidelity

Evaluation on 107 panoramic radiographs from Subset 1 using synthetic bicubic ×4 degradation.

| Method | PSNR (dB) | SSIM | Canny-edge Dice |
|---|---:|---:|---:|
| Bicubic ×4 | 32.8427 | 0.8928 | 0.2415 |
| SRNet ×4 | 28.3076 | 0.5439 | 0.0667 |
| ESRGAN ×4 | 26.6222 | 0.6720 | 0.0657 |
| SwinIR ×4 | 30.4644 | 0.8692 | 0.2529 |

ESRGAN and SwinIR values are reported as in the manuscript; their complete 107-image raw outputs have not been located in the available archive. Training conditions were not matched across methods. Reconstruction metrics do not establish clinical validity.

### Table 7. Retained-class classification performance

Class-8 removal, three shards, 162 retained test crops from six radiographs. Values include radiograph-clustered 95% bootstrap confidence intervals (12,000 replicates).

| Input condition | Accuracy (%) | Macro-F1 (%) |
|---|---:|---:|
| Original | 23.46 [20.99, 26.11] | 22.72 [18.10, 26.36] |
| Bicubic ×4 | 26.54 [21.95, 31.25] | 27.47 [21.04, 31.83] |
| SRNet ×4 | 22.84 [16.46, 30.36] | 22.65 [14.02, 31.22] |

None of the paired accuracy comparisons reached statistical significance at the 0.05 level.

### Table 8. Localized SISA versus scratch classifier retraining

Original-image inputs, class-8 removal from Shard 3.

| Metric | Localized SISA | Scratch retraining |
|---|---:|---:|
| Retained accuracy (%) | 23.46 | 23.46 |
| Prediction agreement | 100% | Reference |
| Retraining time (s), 8 runs | 0.0710 ± 0.0030 | 1.1384 ± 0.0318 |
| Relative elapsed time (%) | 6.24 | 100 |
| Speedup | 16.04× | 1× |

Timing covers classifier retraining only, excluding preprocessing, feature extraction and SR inference. Scratch retraining uses the same sharded architecture. Times are mean ± SD; speedup is reproduced as reported in the manuscript.

### Table 9. Exploratory forgotten-class membership inference ROC-AUC

| Input | Attack score | Before | After | Scratch |
|---|---|---:|---:|---:|
| Original | Maximum confidence | 0.5025 | 0.3684 | 0.3684 |
| Original | Negative entropy | 0.6153 | 0.5036 | 0.5036 |
| Bicubic ×4 | Maximum confidence | 0.5142 | 0.3435 | 0.3435 |
| Bicubic ×4 | Negative entropy | 0.3984 | 0.4299 | 0.4299 |
| SRNet ×4 | Maximum confidence | 0.4136 | 0.3267 | 0.3267 |
| SRNet ×4 | Negative entropy | 0.3404 | 0.3288 | 0.3288 |

These exploratory results do not establish formal privacy guarantees. SRNet remains unchanged during classifier unlearning.

### Table 10. Shard-configuration ablation

Original inputs, class-8 removal, eight timing repetitions per configuration.

| Shards (K) | Accuracy (%) | Macro-F1 (%) | Localized retraining (s) | Scratch retraining (s) | Relative time (%) | Speedup |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 37.65 | 37.17 | 3.4304 ± 0.3125 | 5.7845 ± 0.3918 | 59.30 | 1.69× |
| 3 | 22.84 | 22.04 | 0.2282 ± 0.0243 | 2.8504 ± 0.2996 | 8.01 | 12.49× |
| 5 | 14.20 | 3.55 | 0.0001 ± 0.0000 | 0.7498 ± 0.0700 | 0.0147 | 6793.79× |

K = 5 involves direct shard removal rather than conventional classifier retraining. Table 10 is a separate ablation; the precise cause of the predictive-metric discrepancy between its K = 3 row and Table 7 Original remains unresolved. Both reported results are retained.

### Table 11. Sensitivity analysis of sequential class-level unlearning

| Removal sequence | Removed classes | Retained test crops | Accuracy (%) | Macro-F1 (%) | Agreement (%) |
|---|---|---:|---:|---:|---:|
| 8→6→3 | 8 | 162 | 23.46 | 22.72 | 100 |
| 8→6→3 | 8,6 | 137 | 17.52 | 4.97 | 100 |
| 8→6→3 | 8,6,3 | 113 | 34.51 | 32.78 | 100 |
| 3→6→8 | 3 | 154 | 24.03 | 22.08 | 100 |
| 3→6→8 | 3,6 | 129 | 12.40 | 3.68 | 100 |
| 3→6→8 | 3,6,8 | 113 | 34.51 | 32.78 | 100 |
| 8→7→2 | 8 | 162 | 23.46 | 22.72 | 100 |
| 8→7→2 | 8,7 | 143 | 16.08 | 4.62 | 100 |
| 8→7→2 | 8,7,2 | 119 | 19.33 | 6.48 | 100 |
| 1→4→8 | 1 | 155 | 21.94 | 19.78 | 100 |
| 1→4→8 | 1,4 | 132 | 14.39 | 4.19 | 100 |
| 1→4→8 | 1,4,8 | 116 | 16.38 | 5.63 | 100 |

Agreement refers to identical predictions between localized and same-architecture scratch retraining. Retained test sets and class spaces vary across scenarios.

These are manuscript-reported proof-of-concept results, not an independent rerun. Source-radiograph and patient-level independence have not been established.

## Running the experiments

Run commands from the repository root on Linux/macOS (or use a Colab runtime for the notebooks). The archived scripts are not a turnkey pipeline: adjust the hard-coded `/mnt/data/` paths to your local workspace before execution. Keep the recorded `results/` directory backed up; some scripts overwrite their output files. The following commands are based on the archived source interfaces, not newly validated end-to-end runs.

### Environment and data

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Download the [Panoramic Dental X-ray Dataset v3](https://data.mendeley.com/datasets/73n3kz2k4k/3). Preserve the original Subset 2 split (42/12/6 radiographs). Extract `Secondpart.rar` into `data/subset2_coco/`, so each of `train/`, `valid/`, and `test/` contains `_annotations.coco.json` and `imgs/`. Obtain the author SRNet epoch-6 checkpoint `best_continued.pt` from the separate checkpoint archive. Do not substitute the preliminary epoch-2 checkpoint. Package versions are not pinned; record the runtime and library versions for each rerun.

### Table 5 — SRNet reconstruction

In `experiments/01_srnet/native_eval.py`, set the model import path to `legacy/original_repository/model/`, the Subset 3 image directory, the epoch-6 checkpoint path, the output directory, and the preliminary checkpoint ZIP containing `manifest.json` (used for the original six validation filenames). The original archive is `Part3_SR_Preliminary_Trained_Checkpoint.zip`; the recorded manifest is also available as `results/srnet/preliminary_manifest.json` if the manifest-loading line is adapted.

```bash
python experiments/01_srnet/native_eval.py
```

Recorded evidence: `results/table5/`. No retraining is needed to evaluate the epoch-6 checkpoint.

### Table 6 — Reconstruction fidelity

For Bicubic and SRNet, open `notebooks/Table6_Structural_Fidelity_Reproduction.ipynb` in Colab, set `DATA_DIR`, `CHECKPOINT`, and `OUTPUT`, then select **Runtime → Run all**. Alternatively, prepare `part_01.zip` and `Table6_SRNet_Epoch6_Checkpoint.zip` (containing `best_continued.pt` at the ZIP root), adjust paths in the script, and run:

```bash
python experiments/02_reconstruction_table6/run_table6.py
```

For ESRGAN and SwinIR, open `notebooks/R3_06_ESRGAN_SwinIR_Checkpoints_Colab.ipynb`. Upload `part_01.zip`, `ESRGAN_SRx4_DF2KOST_official-ff704c30.pth`, and `001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth` to `/content/`. Run the setup and inference cells after checking checkpoint compatibility and the upstream implementation. Obtain third-party weights separately from [BasicSR](https://github.com/XPixelGroup/BasicSR) and [SwinIR](https://github.com/JingyunLiang/SwinIR), subject to their licenses. The alternative `R3_06_ESRGAN_SwinIR_107_Images.ipynb` expects a different ESRGAN checkpoint; do not interchange them without verification. Full baseline raw outputs are not included in the available archive.

### Tables 7 and 9 — Classification, statistics and membership inference

In `run_sr_mu_cpu.py` and `run_full_branch_predictions.py`, adjust `ROOT` to the extracted Subset 2 directory, the `run_experiment` import path to `experiments/04_sisa/`, the `train` import path to `legacy/original_repository/model/`, the checkpoint path to the epoch-6 weights, and `OUT` to separate output directories. In `cluster_analysis.py`, set `root` to the output of `run_sr_mu_cpu.py` and choose an output directory.

```bash
python experiments/04_sisa/run_sr_mu_cpu.py
python experiments/06_statistics/cluster_analysis.py
python experiments/05_mia/run_full_branch_predictions.py
```

Then run the MIA analysis, replacing the example directory with the actual `OUT` of `run_full_branch_predictions.py`. That script produces both the post-unlearning NPZ files and the before/after/scratch NPZ files required by the analysis.

```bash
python experiments/05_mia/analyze_joint_forgetting.py \
  --input runs/full_predictions \
  --full-predictions runs/full_predictions \
  --output runs/mia --forget 8
```

Recorded evidence: `results/statistics/` and `results/mia/`. The statistics script uses 12,000 radiograph-clustered bootstrap replicates.

### Table 8 — Localized versus scratch retraining

```bash
python experiments/04_sisa/run_experiment.py \
  --root data/subset2_coco --out runs/table8_single --forget 8
```

This command checks localized/scratch agreement and measures one timing pair; it does not reproduce the eight-run summary by itself. Repeat the classifier-only timing protocol eight times, recording both times from each `verification.json` in separate output directories. The original eight-run evidence is in `results/table8/benchmark_runs.csv`. Runtime depends on hardware and software settings.

### Table 10 — Shard configuration

Set `data` in `experiments/08_table10_shards/run_ablation_8runs.py` to the absolute path of `data/subset2_coco`, or place the extracted dataset in the script's sibling `dataset/` directory.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python experiments/08_table10_shards/run_ablation_8runs.py
```

The script runs K = 2, 3, 5 with eight timing repetitions per configuration and writes `table10_results.csv`, `timing_raw_8runs.csv`, and `protocol.json` to its sibling `results/` directory.

### Table 11 — Sequential class removal

```bash
python experiments/09_table11_sequential/reproduce_table11.py
```

The script expects `data/subset2_coco/` and runs the sequence `[8, 6, 3]` by default. To evaluate the other sequences, change `forget_sequence` to `[3, 6, 8]`, `[8, 7, 2]`, or `[1, 4, 8]` and rerun separately. Back up or rename the output CSV and protocol JSON after each run to avoid overwriting results. The recorded combined 12-scenario results are in `results/table11/table11_sequence_sensitivity.csv`.

### Dataset split audit (optional)

```bash
python experiments/07_source_audit/audit.py \
  --root data/subset2_coco --out runs/source_audit
```

The audit checks cross-split duplicates and candidate perceptual matches; it does not establish patient-level independence.

## Model Checkpoints

The model checkpoints used in the experiments are available through [GitHub Releases](https://github.com/baoduong991/dental-sr-sisa-unlearning/releases).

Download the required checkpoints and place them in the corresponding checkpoint directory before running the experiments.
