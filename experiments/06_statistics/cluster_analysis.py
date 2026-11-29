import numpy as np,pandas as pd,json,itertools,hashlib
from pathlib import Path
from sklearn.metrics import f1_score
from scipy.stats import binomtest
root=Path('/mnt/data/Reviewer3_SR_MU_CPU_Completed');out=Path('/mnt/data/Reviewer3_Clustered_Statistics');out.mkdir(exist_ok=True)
modes=['original','bicubic_x4','proposed_sr'];data={m:dict(np.load(root/f'{m}_test.npz')) for m in modes}
a=data[modes[0]];keep=a['y']!=8; y=a['y'][keep]; ids=a['filename'][keep]; labels=np.unique(y); clusters=np.unique(ids); pred={m:data[m]['pred'][keep] for m in modes}
for m in modes:
 assert np.array_equal(a['y'],data[m]['y']) and np.array_equal(a['filename'],data[m]['filename'])
assert len(clusters)==6 and len(y)==162,(len(clusters),len(y))
cluster_idx=[np.flatnonzero(ids==c) for c in clusters]
def metrics(index,p):
 yy=y[index];pp=p[index];return np.array([np.mean(yy==pp),f1_score(yy,pp,labels=labels,average='macro',zero_division=0)])
point={m:metrics(np.arange(len(y)),pred[m]) for m in modes}
rng=np.random.default_rng(20261121);B=12000
boot={m:np.empty((B,2)) for m in modes}
for b in range(B):
 draw=rng.integers(0,len(clusters),size=len(clusters));ix=np.concatenate([cluster_idx[k] for k in draw])
 for m in modes:boot[m][b]=metrics(ix,pred[m])
comparisons=[('bicubic_x4','original'),('proposed_sr','original'),('proposed_sr','bicubic_x4')]
rows=[]
for m in modes:
 for j,metric in enumerate(['accuracy','macro_f1']):
  lo,hi=np.percentile(boot[m][:,j],[2.5,97.5]);rows.append(dict(kind='method',method_a=m,method_b='',metric=metric,estimate=point[m][j],ci_low=lo,ci_high=hi,bootstrap_replicates=B,clusters=len(clusters)))
for ma,mb in comparisons:
 for j,metric in enumerate(['accuracy','macro_f1']):
  d=boot[ma][:,j]-boot[mb][:,j];lo,hi=np.percentile(d,[2.5,97.5]);rows.append(dict(kind='paired_difference',method_a=ma,method_b=mb,metric=metric,estimate=point[ma][j]-point[mb][j],ci_low=lo,ci_high=hi,bootstrap_replicates=B,clusters=len(clusters)))
pd.DataFrame(rows).to_csv(out/'clustered_bootstrap_95ci.csv',index=False)
# Exact paired cluster-level randomization: swap predictions of two methods for any subset of 6 clusters; 2^6 possible.
pr=[]
for ma,mb in comparisons:
 observed=point[ma]-point[mb];perms=np.zeros((2**len(clusters),2))
 for i,mask in enumerate(itertools.product([0,1],repeat=len(clusters))):
  pa=pred[ma].copy();pb=pred[mb].copy()
  for k,flip in enumerate(mask):
   if flip:pa[cluster_idx[k]]=pred[mb][cluster_idx[k]];pb[cluster_idx[k]]=pred[ma][cluster_idx[k]]
  perms[i]=metrics(np.arange(len(y)),pa)-metrics(np.arange(len(y)),pb)
 for j,metric in enumerate(['accuracy','macro_f1']):
  p=(np.abs(perms[:,j])>=abs(observed[j])-1e-12).mean()
  pr.append(dict(method_a=ma,method_b=mb,metric=metric,observed_difference=observed[j],exact_two_sided_p=p,permutations=len(perms),test='paired radiograph-cluster prediction-swap randomization'))
pd.DataFrame(pr).to_csv(out/'paired_exact_randomization.csv',index=False)
cluster_rows=[]
for k,c in enumerate(clusters):
 ix=cluster_idx[k];r={'radiograph':str(c),'retained_crops':len(ix)}
 for m in modes:r[m+'_accuracy']=metrics(ix,pred[m])[0]
 cluster_rows.append(r)
pd.DataFrame(cluster_rows).to_csv(out/'cluster_breakdown.csv',index=False)
np.savez_compressed(out/'bootstrap_distributions.npz',**{m:boot[m] for m in modes})
report=['# Radiograph-clustered statistical analysis','',f'Input: original/bicubic_x4/proposed_sr test NPZ; {len(clusters)} radiographs, {len(y)} retained crops; forgotten class 8 excluded.','',f'Paired cluster bootstrap: {B} draws with replacement of 6 radiographs, seed 20261121. Percentile 95% CI. All crops within a radiograph resampled together.','Exact paired cluster randomization: 2^6=64 swaps of whole-radiograph method predictions; two-sided p-values. Exploratory; no multiplicity correction.','Macro-F1 computed on fixed 7 retained labels, zero_division=0.','', '## Confidence intervals','',pd.DataFrame(rows).to_markdown(index=False,floatfmt='.4f'),'', '## Paired tests','',pd.DataFrame(pr).to_markdown(index=False,floatfmt='.4f'),'', '## Limitations','', '- Only 6 radiographs; intervals and p-values have low resolution and may be unstable.','- The six images are treated as independent clusters, but source/patient independence has not been established.','- These are within-test uncertainty estimates, not an external generalization guarantee.','- No multiple-comparison correction; no significant superiority should be claimed without further validation.','- 95% percentile cluster bootstrap may under-cover with six clusters.','- The test is exploratory and does not establish equivalence or noninferiority.']
(out/'REPORT.md').write_text('\n'.join(report))
(out/'EVIDENCE_LEDGER_ADDENDUM.md').write_text('Reviewer #3 statistics: paired radiograph-cluster bootstrap 95% CIs and exact cluster-level prediction-swap comparisons completed on 6 Part 2 test radiographs (162 retained crops). Refer to REPORT.md and CSVs. Baseline and saved predictions unchanged. Source/patient independence unverified.\n')
print(pd.DataFrame(rows).to_string(index=False));print(pd.DataFrame(pr).to_string(index=False))
