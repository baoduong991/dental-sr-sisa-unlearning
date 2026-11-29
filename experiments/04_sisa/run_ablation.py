"""Classifier-only input-quality ablation; unchanged SISA LR, same split, labels, boxes.
Bicubic x4 down-up is a degradation proxy, NOT a trained SR model.
"""
import argparse, json, csv, sys, hashlib
from pathlib import Path
import numpy as np, cv2
from sklearn.metrics import accuracy_score, f1_score
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'Phase2_Final_Evidence'))
from run_experiment import Sharded, DEFAULT_GROUPS

def load(root,split,mode):
    folder=Path(root)/split; d=json.loads((folder/'_annotations.coco.json').read_text())
    images={x['id']:x for x in d['images']}; cache={}; feats=[]; labels=[]; ids=[]
    for a in sorted(d['annotations'],key=lambda v:(v['image_id'],v['id'])):
        c=int(a['category_id'])
        if c==0:continue
        im=images[a['image_id']]; name=im['file_name']
        if name not in cache:
            g=cv2.imread(str(folder/'imgs'/name),cv2.IMREAD_GRAYSCALE)
            if g is None:raise FileNotFoundError(name)
            if mode=='bicubic_x4':
                h,w=g.shape; low=cv2.resize(g,(max(1,w//4),max(1,h//4)),interpolation=cv2.INTER_CUBIC)
                g=cv2.resize(low,(w,h),interpolation=cv2.INTER_CUBIC)
            cache[name]=g
        g=cache[name]; x,y,w,h=map(float,a['bbox'])
        x1=max(0,int(np.floor(x)));y1=max(0,int(np.floor(y)));x2=min(g.shape[1],int(np.ceil(x+w)));y2=min(g.shape[0],int(np.ceil(y+h)))
        if x2<=x1 or y2<=y1:raise ValueError(a['id'])
        crop=cv2.resize(g[y1:y2,x1:x2],(64,64),interpolation=cv2.INTER_AREA if max(x2-x1,y2-y1)>64 else cv2.INTER_LINEAR)
        feats.append(crop.astype('float32').ravel()/255);labels.append(c);ids.append(name)
    return np.stack(feats),np.array(labels),np.array(ids)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',required=True);ap.add_argument('--out',required=True);ap.add_argument('--forget',type=int,default=8);a=ap.parse_args()
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);rows=[]
    for mode in ('original','bicubic_x4'):
        ds={s:load(a.root,s,mode) for s in ('train','valid','test')}
        X,y,_=ds['train']; before=Sharded(DEFAULT_GROUPS).fit(X,y)
        localized=Sharded(DEFAULT_GROUPS).fit(X,y);localized.delete_class(X,y,a.forget)
        scratch=Sharded(DEFAULT_GROUPS).fit(X[y!=a.forget],y[y!=a.forget])
        for split,(xx,yy,ids) in ds.items():
            mask=yy!=a.forget; pred=localized.predict(xx);ref=scratch.predict(xx)
            proba=localized.predict_proba(xx); refproba=scratch.predict_proba(xx)
            assert np.array_equal(pred,ref) and np.allclose(proba,refproba,atol=1e-12)
            labels=[c for c in localized.classes() if c!=a.forget]
            rows.append(dict(mode=mode,split=split,retained_n=int(mask.sum()),retained_accuracy=float(accuracy_score(yy[mask],pred[mask])),retained_macro_f1=float(f1_score(yy[mask],pred[mask],labels=labels,average='macro',zero_division=0)),scratch_agreement=float(np.mean(pred==ref)),max_probability_difference=float(np.max(np.abs(proba-refproba)))))
            np.savez_compressed(out/f'{mode}_{split}.npz',y=yy,filename=ids,pred=pred,proba=proba,classes=localized.classes())
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (out/'manifest.json').write_text(json.dumps({'groups':DEFAULT_GROUPS,'forget':a.forget,'baseline':'unchanged Sharded LR C=0.1, seed=42','bicubic':'downsample x4 then upsample x4 with INTER_CUBIC on exported images; proxy only, not learned SR','limitations':['No trained SR checkpoint available','Exported image is not necessarily true HR','No SR quality metrics or clinical validity demonstrated','Source independence still unconfirmed']},indent=2))
    print(json.dumps(rows,indent=2))
if __name__=='__main__':main()
