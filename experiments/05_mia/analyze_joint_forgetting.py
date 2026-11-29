#!/usr/bin/env python3
"""Auditable R3-01 summary from stored post-unlearning predictions.
Optional --full-predictions directory containing {mode}_{stage}_{split}.npz
for stage before,after,scratch and split train,test enables per-branch MIA.
No inference of unavailable pre-unlearning scores.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score, f1_score,roc_auc_score
MODES=('original','bicubic_x4','proposed_sr')
def get(path):
 with np.load(path,allow_pickle=False) as z:return {k:z[k] for k in z.files}
def mia(members,nonmembers):
 if len(members)<2 or len(nonmembers)<2:return None
 return float(roc_auc_score(np.r_[np.ones(len(members)),np.zeros(len(nonmembers))],np.r_[members,nonmembers]))
def scores(p):
 p=np.asarray(p);return {'max_confidence':p.max(axis=1),'negative_entropy':np.sum(p*np.log(np.clip(p,1e-12,1)),axis=1)}
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--input',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--full-predictions',type=Path);ap.add_argument('--forget',type=int,default=8);a=ap.parse_args()
 a.output.mkdir(parents=True,exist_ok=True);rows=[];mia_rows=[]
 for mode in MODES:
  z=get(a.input/f'{mode}_test.npz');mask=z['y']!=a.forget
  assert len(z['y'])==len(z['pred'])==len(z['filename'])==len(z['proba'])
  assert a.forget not in z['classes']
  assert np.allclose(z['proba'].sum(axis=1),1,atol=1e-8)
  row={'mode':mode,'forgotten_class':a.forget,'test_radiographs':len(set(z['filename'])),'retained_test_crops':int(mask.sum()),'forgotten_test_crops':int((~mask).sum()),'retained_accuracy':float(accuracy_score(z['y'][mask],z['pred'][mask])),'retained_macro_f1':float(f1_score(z['y'][mask],z['pred'][mask],labels=z['classes'],average='macro',zero_division=0)),'forgotten_class_prediction_rate_after':float(np.mean(z['pred'][~mask]==a.forget)),'forgotten_class_probability_after':'not in output class space','pre_unlearning_metrics':'NOT AVAILABLE in stored post-only NPZ','scratch_agreement':'verified in metrics.csv; scratch prediction arrays not saved'}
  rows.append(row)
  if a.full_predictions:
   d={}
   for stage in ('before','after','scratch'):
    for split in ('train','test'):
     p=a.full_predictions/f'{mode}_{stage}_{split}.npz'
     if not p.exists():raise FileNotFoundError(p)
     d[stage,split]=get(p)
   for stage in ('before','after','scratch'):
    tr=d[stage,'train'];te=d[stage,'test'];
    if not np.array_equal(tr['y'],d['before','train']['y']) or not np.array_equal(te['y'],d['before','test']['y']):raise ValueError('Different class labels across stages')
    for cohort in ('forgotten','retained'):
     mt=(tr['y']==a.forget) if cohort=='forgotten' else (tr['y']!=a.forget)
     nt=(te['y']==a.forget) if cohort=='forgotten' else (te['y']!=a.forget)
     for score in ('max_confidence','negative_entropy'):
      mia_rows.append({'mode':mode,'stage':stage,'cohort':cohort,'score':score,'auc':mia(scores(tr['proba'])[score][mt],scores(te['proba'])[score][nt]),'n_members':int(mt.sum()),'n_nonmembers':int(nt.sum())})
   for split in ('train','test'):
    after=d['after',split];scratch=d['scratch',split]
    if not np.array_equal(after['classes'],scratch['classes']):raise AssertionError('Class space mismatch')
    agreement=float(np.mean(after['pred']==scratch['pred']));maxdiff=float(np.max(np.abs(after['proba']-scratch['proba'])))
    if agreement!=1 or maxdiff>1e-10:raise AssertionError(f'{mode} {split}: scratch mismatch')
 with (a.output/'joint_retained_utility.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 if mia_rows:
  with (a.output/'joint_mia_auc.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=mia_rows[0].keys());w.writeheader();w.writerows(mia_rows)
 (a.output/'summary.json').write_text(json.dumps({'rows':rows,'per_branch_mia_computed':bool(mia_rows),'notes':['Post-unlearning predictions only in existing archive; no pre-unlearning per-branch MIA can be inferred.','Forgotten class absent from post-unlearning output; zero forgotten-class predictions is by design, not privacy proof.','Existing baseline MIA applies to original branch only, not Bicubic or SRNet.','Six test radiographs, source/patient-disjointness unverified.','MIA ROC-AUC on tooth crops ignores within-radiograph correlation; interpret as exploratory.']},indent=2))
 print(json.dumps({'rows':rows,'mia_rows':len(mia_rows)},indent=2))
if __name__=='__main__':main()
