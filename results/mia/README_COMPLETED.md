# R3-01/R3-04: Completed three-branch MIA, 21 Nov 2026

Status: EXECUTED. The earlier README.md described the missing experiment before execution; this file supersedes that status.

## Protocol
- Part 2 Secondpart.rar: 42 train, 12 validation, 6 test radiographs; 1,255 train and 178 test tooth crops, including 123 train and 16 test forgotten class-8 crops.
- Same class-disjoint SISA shards [[1,2,5],[4,7],[3,6,8]], Logistic Regression C=0.1, max_iter=2000, random_state=42.
- Same class-8 deletion for Original, Bicubic x4, SRNet x4. SRNet checkpoint `best_continued.pt` restored from `Reviewer3_SR_Continuation.zip`.
- Pre (before) = trained on all classes; after = localized retraining of affected shard; scratch = retrain all three shards from retained classes.
- Score-based MIA: train members vs test nonmembers, class-stratified forgotten and retained cohorts; ROC-AUC of maximum confidence and negative entropy. Test labels used only for evaluation.
- Primary table: `joint_mia_auc.csv`, 36 entries (3 inputs x 3 stages x 2 cohorts x 2 scores).
- `full_predictions/`: 36 NPZ files of labels, predictions, class probabilities, source filename for train/valid/test, before/after/scratch. These support independent recalculation.

## Reproduction
1. Restore source Part2 dataset to `/mnt/data/secondpart_extracted` (train/valid/test with `imgs` and `_annotations.coco.json`).
2. Restore source repository under `/mnt/data/sr_training_work/dental-sr-sisa-unlearning-main` and baseline under `/mnt/data/Phase2_Final_Evidence`.
3. Restore SR checkpoint to `/mnt/data/Reviewer3_SR_Continuation/best_continued.pt`.
4. `python run_full_branch_predictions.py`
5. `python analyze_joint_forgetting.py --input /mnt/data/Reviewer3_Consolidated_Code_2026-11-21/04_sr_mu_ablation --full-predictions /mnt/data/Reviewer3_R301_Full_Outputs --output .`

## Cautions
- Existing original-branch AUCs from the previous independent run differ slightly at the 4th decimal; this report uses the internally consistent single rerun across all three branches.
- Score-based MIA AUCs are exploratory, not formal forgetting or privacy guarantees. No SR weights were unlearned.
- Six test radiographs and 16 forgotten test crops; no clustered CI for MIA; source/patient disjointness unverified.
- All three branches have after/scratch identical predictions and class probabilities in this rerun.
- SRNet underperforms Bicubic for PSNR and downstream retained utility; no SR improvement claim.
