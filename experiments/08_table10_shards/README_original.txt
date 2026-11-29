Table 10 repeated timing experiment (8 repetitions each for K=2,3,5).
Requires the extracted Secondpart dataset with train/valid/test COCO annotations and imgs directories.
Place dataset at a sibling folder named dataset (or edit data=root/'dataset' in run_ablation_8runs.py).
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python run_ablation_8runs.py
The script saves table10_results.csv, timing_raw_8runs.csv, protocol.json in results/.
CAUTION: Timing is CPU wall-clock classifier only; K=5 class-8 shard is removed without refitting.
Do not mix these CPU timings with the prior Table 8 measurements from a different runtime.
Accuracy uses 162 retained test tooth crops and fixed 42/12/6 radiograph splits.
