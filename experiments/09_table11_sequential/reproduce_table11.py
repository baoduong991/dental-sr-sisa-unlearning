"""Reproduce sequential class removal Table 11 with the Table 10 class-disjoint SISA protocol."""
import sys,csv,json,platform
from pathlib import Path
import numpy as np
from sklearn.metrics import accuracy_score,f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1] / '08_table10_shards'))
from base import load_coco,Sharded,DEFAULT_GROUPS
root=Path(__file__).resolve().parents[2] / 'data' / 'subset2_coco'
out=Path(__file__).resolve().parents[2] / 'results' / 'table11';out.mkdir(parents=True,exist_ok=True)
Xtr,ytr,_,_=load_coco(root,'train');Xte,yte,src,_=load_coco(root,'test')
assert len(ytr)==1255 and len(yte)==178
forget_sequence=[8,6,3]
original=Sharded(DEFAULT_GROUPS).fit(Xtr,ytr)
rows=[]
for k in range(1,4):
    removed=forget_sequence[:k]
    # sequential localized removal, retaining unaffected experts
    original.delete_class(Xtr[np.isin(ytr,removed[:-1],invert=True)],ytr[np.isin(ytr,removed[:-1],invert=True)],removed[-1])
    keeptr=~np.isin(ytr,removed);keepte=~np.isin(yte,removed)
    scratch=Sharded(DEFAULT_GROUPS).fit(Xtr[keeptr],ytr[keeptr])
    pred=original.predict(Xte[keepte]);ref=scratch.predict(Xte[keepte]);yt=yte[keepte]
    assert np.array_equal(pred,ref),f'Prediction mismatch at step {k}'
    labels=sorted(set(ytr)-set(removed))
    rows.append({'removed_classes':k,'removed_labels':','.join(map(str,removed)),'retained_train_crops':int(keeptr.sum()),'retained_test_crops':int(keepte.sum()),'retained_test_radiographs':int(len(set(src[keepte]))),'accuracy_pct':round(100*accuracy_score(yt,pred),4),'macro_f1_pct':round(100*f1_score(yt,pred,labels=labels,average='macro',zero_division=0),4),'scratch_agreement_pct':100.0})
    print(rows[-1],flush=True)
with (out/'table11_reproduced.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
(out/'protocol.json').write_text(json.dumps({'source':'Secondpart.rar extracted in R3_Table10_run/dataset','model':'Table10 base.py fixed-prior class-disjoint SISA; StandardScaler + LogisticRegression(C=0.1,max_iter=2000,solver=lbfgs,random_state=42)','groups':DEFAULT_GROUPS,'removal_order':forget_sequence,'features':'original grayscale tooth crop 64x64, 4096 pixel features','evaluation':'held-out test tooth crops with removed classes excluded; macro-F1 over retained labels','note':'accuracy across steps is on different retained-class test sets and is not directly comparable as a fixed-task learning curve','python':platform.python_version()},indent=2))
