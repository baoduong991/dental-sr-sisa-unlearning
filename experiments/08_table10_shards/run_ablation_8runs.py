import json,time,csv,sys,platform
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
from base import load_coco,Sharded
root=Path(__file__).parent; data=root/'dataset';out=root/'results';out.mkdir(exist_ok=True)
sets={s:load_coco(data,s) for s in ('train','valid','test')}
X,y,_,_=sets['train'];forget=8
configs={2:[[1,2,5],[4,7,3,6,8]],3:[[1,2,5],[4,7],[3,6,8]],5:[[2,5],[1],[4,7],[3,6],[8]]}
rows=[];raw=[]
for K,groups in configs.items():
 print('running K',K,flush=True)
 original=Sharded(groups).fit(X,y)
 local=Sharded(groups).fit(X,y);local.delete_class(X,y,forget)
 scratch=Sharded(groups).fit(X[y!=forget],y[y!=forget])
 xx,yy,_,_=sets['test'];keep=yy!=forget
 a=local.predict(xx);b=scratch.predict(xx)
 agreement=float(np.mean(a==b));pdiff=float(np.max(np.abs(local.predict_proba(xx)-scratch.predict_proba(xx))))
 acc=float(accuracy_score(yy[keep],a[keep])*100);f1=float(f1_score(yy[keep],a[keep],labels=sorted(set(y)-{forget}),average='macro',zero_division=0)*100)
 for run in range(8):
  # prefit outside timing, so localized measures ONLY affected shard retrain
  model=Sharded(groups).fit(X,y)
  t=time.perf_counter();model.delete_class(X,y,forget);loc=time.perf_counter()-t
  t=time.perf_counter();ref=Sharded(groups).fit(X[y!=forget],y[y!=forget]);full=time.perf_counter()-t
  raw.append({'K':K,'run':run+1,'localized_s':loc,'scratch_s':full})
  print(' ',run+1,round(loc,4),round(full,4),flush=True)
 sub=[r for r in raw if r['K']==K]
 loc=np.array([r['localized_s'] for r in sub]);full=np.array([r['scratch_s'] for r in sub]);ratio=100*loc.mean()/full.mean()
 rows.append({'K':K,'groups':str(groups),'test_retained_n':int(keep.sum()),'accuracy_pct':acc,'macro_f1_pct':f1,'prediction_agreement_pct':agreement*100,'max_probability_diff':pdiff,'localized_mean_s':loc.mean(),'localized_sd_s':float(loc.std(ddof=1)),'scratch_mean_s':full.mean(),'scratch_sd_s':float(full.std(ddof=1)),'relative_elapsed_pct':ratio,'speedup':full.mean()/loc.mean()})
for filename,arr in [('table10_results.csv',rows),('timing_raw_8runs.csv',raw)]:
 with (out/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=arr[0].keys());w.writeheader();w.writerows(arr)
(out/'protocol.json').write_text(json.dumps({'dataset':'Secondpart.rar','input':'Original grayscale tooth crops 64x64','split_counts':{s:{'radiographs':len(sets[s][3]) if False else len(set(m['file'] for m in sets[s][3])),'tooth_crops':len(sets[s][1])} for s in sets},'groups':configs,'forget_class':8,'repeats':8,'note':'timings CPU wall-clock classifier only; eight repetitions per configuration; K5 affected shard becomes empty; not directly comparable to prior environment; no patient disjoint verification','python':platform.python_version()},indent=2))
print(json.dumps(rows,indent=2),flush=True)
