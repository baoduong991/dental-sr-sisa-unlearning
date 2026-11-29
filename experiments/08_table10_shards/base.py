"""Class-disjoint, independently trained SISA experts with fixed-prior mixture.
This is exact classifier-level deletion relative to the SAME architecture retrained from scratch.
NOT proof of erasure from any upstream SR model.
"""
import argparse, csv, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import sklearn

DEFAULT_GROUPS=[[1,2,5],[4,7],[3,6,8]]

def expert_fit(X,y):
    labels=np.unique(y)
    if len(labels)==0:return None
    if len(labels)==1:return ('constant',int(labels[0]))
    clf=make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=2000,solver='lbfgs',random_state=42))
    clf.fit(X,y)
    return ('lr',clf)

def local_proba(expert,X,labels):
    out=np.zeros((len(X),len(labels)),dtype=float)
    if expert is None:return out
    kind,m=expert
    if kind=='constant':out[:,labels.index(m)]=1.
    else:
        p=m.predict_proba(X)
        for j,c in enumerate(m.classes_):out[:,labels.index(int(c))]=p[:,j]
    return out

class Sharded:
    def __init__(self,groups):
        self.groups=[list(map(int,g)) for g in groups]
        flat=[c for g in self.groups for c in g]
        if len(set(flat))!=len(flat):raise ValueError('Overlapping shard labels')
        self.experts=[None]*len(groups)
    def fit(self,X,y):
        if not set(np.unique(y)).issubset(set(sum(self.groups,[]))):raise ValueError('Unassigned class')
        for i,g in enumerate(self.groups):self.experts[i]=expert_fit(X[np.isin(y,g)],y[np.isin(y,g)])
        return self
    def delete_class(self,X,y,forgotten):
        """Only the affected expert is rebuilt from remaining training examples."""
        matches=[i for i,g in enumerate(self.groups) if forgotten in g]
        if len(matches)!=1:raise ValueError('Forget class must map to exactly one shard')
        i=matches[0];g=self.groups[i]
        keep=np.isin(y,g)&(y!=forgotten)
        self.experts[i]=expert_fit(X[keep],y[keep]);return i
    def classes(self):return sorted({int(c) for g,e in zip(self.groups,self.experts) if e is not None for c in ( [e[1]] if e[0]=='constant' else e[1].classes_)})
    def predict_proba(self,X):
        labels=self.classes()
        active=[e for e in self.experts if e is not None]
        if not active:raise ValueError('No active experts')
        # Fixed, uniform priors are not learned on forget data; valid mixture,
        # but do not interpret as calibrated posterior probabilities.
        p=sum((local_proba(e,X,labels) for e in active),np.zeros((len(X),len(labels))))/len(active)
        if not np.allclose(p.sum(axis=1),1):raise AssertionError('Probability normalization failure')
        return p
    def predict(self,X):return np.asarray(self.classes())[self.predict_proba(X).argmax(axis=1)]

def load_coco(root,split):
    import cv2
    folder=Path(root)/split
    data=json.loads((folder/'_annotations.coco.json').read_text(encoding='utf-8'))
    imgs={i['id']:i for i in data['images']}
    features=[];labels=[];source=[];metadata=[]
    for a in sorted(data['annotations'],key=lambda v:(v['image_id'],v['id'])):
        cid=int(a['category_id'])
        if cid==0:continue
        im=imgs[a['image_id']];name=im['file_name'];path=folder/'imgs'/name
        gray=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
        if gray is None:raise FileNotFoundError(path)
        x,y,w,h=map(float,a['bbox']);x1=max(0,int(np.floor(x)));y1=max(0,int(np.floor(y)))
        x2=min(gray.shape[1],int(np.ceil(x+w)));y2=min(gray.shape[0],int(np.ceil(y+h)))
        if x2<=x1 or y2<=y1:raise ValueError(f'Invalid bounding box: {a["id"]}')
        crop=cv2.resize(gray[y1:y2,x1:x2],(64,64),interpolation=cv2.INTER_AREA if max(x2-x1,y2-y1)>64 else cv2.INTER_LINEAR)
        features.append(crop.astype('float32').ravel()/255);labels.append(cid)
        # Heuristic filename stem, not verified radiograph or patient identifier
        sid=name.split('_jpg.rf.')[0];source.append(sid)
        metadata.append({'split':split,'file':name,'source_heuristic':sid,'annotation_id':a['id'],'label':cid})
    return np.stack(features),np.asarray(labels),np.asarray(source),metadata

def metric(y,p,labels):
    if len(y)==0:return {'n':0,'accuracy':None,'macro_f1':None}
    return {'n':int(len(y)),'accuracy':float(accuracy_score(y,p)),'macro_f1':float(f1_score(y,p,labels=labels,average='macro',zero_division=0))}

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def run(args):
    root=Path(args.root);out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    groups=json.loads(args.groups)
    sets={s:load_coco(root,s) for s in ('train','valid','test')}
    audit={}
    for s in sets:
        audit[s]={'instances':len(sets[s][1]),'unique_filename_stems':len(set(sets[s][2])), 'class_counts':{str(int(k)):int(v) for k,v in zip(*np.unique(sets[s][1],return_counts=True))}}
    for s,t in [('train','valid'),('train','test'),('valid','test')]:
        overlap=sorted(set(sets[s][2])&set(sets[t][2]));audit[f'{s}_{t}_overlap']=overlap
        if overlap and not args.allow_overlap:raise RuntimeError(f'Filename-stem overlap {s}/{t}: {overlap[:10]}')
    X,y,_,_=sets['train'];forget=int(args.forget)
    if forget not in y:raise ValueError('Forgotten class absent from train')
    t=time.perf_counter();original=Sharded(groups).fit(X,y);initial_seconds=time.perf_counter()-t
    keep=y!=forget
    t=time.perf_counter();affected=original.delete_class(X,y,forget);localized_seconds=time.perf_counter()-t
    t=time.perf_counter();reference=Sharded(groups).fit(X[keep],y[keep]);full_seconds=time.perf_counter()-t
    # Independently compare all experts, including unaffected ones, through their predictions
    all_labels=sorted(set(sum(groups,[])))
    rows=[];verification={}
    for split,(xx,yy,_,_) in sets.items():
        pu=original.predict_proba(xx);pr=reference.predict_proba(xx)
        if original.classes()!=reference.classes():raise AssertionError('Label mismatch')
        pred=original.predict(xx);pred_ref=reference.predict(xx)
        for name,prediction in [('localized',pred),('scratch_reference',pred_ref)]:
            rows.append({'split':split,'model':name,'subset':'all',**metric(yy,prediction,all_labels)})
            rows.append({'split':split,'model':name,'subset':'retained',**metric(yy[yy!=forget],prediction[yy!=forget],[c for c in all_labels if c!=forget])})
            rows.append({'split':split,'model':name,'subset':'forgotten',**metric(yy[yy==forget],prediction[yy==forget],[forget])})
        verification[split]={'prediction_agreement':float(np.mean(pred==pred_ref)),'mean_probability_l1':float(np.abs(pu-pr).sum(axis=1).mean()),'max_probability_abs_diff':float(np.abs(pu-pr).max())}
        np.savez_compressed(out/f'{split}_predictions.npz',y=yy,classes=np.asarray(original.classes()),localized_probs=pu,reference_probs=pr,localized_pred=pred,reference_pred=pred_ref)
    with open(out/'metrics.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    verification.update({'forget_class':forget,'affected_shard_index':affected,'forgotten_train_count':int((~keep).sum()),'retained_train_count':int(keep.sum()),'initial_train_seconds':initial_seconds,'localized_retrain_seconds':localized_seconds,'full_retrain_seconds':full_seconds,'speedup_ratio':full_seconds/localized_seconds if localized_seconds>0 else None,'scope':'classifier only; no SR forgetting; no privacy guarantee','MIA':'not performed'})
    (out/'verification.json').write_text(json.dumps(verification,indent=2))
    (out/'split_audit.json').write_text(json.dumps(audit,indent=2))
    manifest={'python':platform.python_version(),'numpy':np.__version__,'sklearn':sklearn.__version__,'groups':groups,'seed':42,'input_coco_sha256':{s:sha(root/s/'_annotations.coco.json') for s in sets},'script_sha256':sha(Path(__file__)),'platform':platform.platform(),'source_id_status':'filename heuristic only; patient disjointness not proven','protocol':'fixed-prior class-disjoint independent experts'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    print(json.dumps(verification,indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',default='evidence_results');p.add_argument('--forget',type=int,default=8);p.add_argument('--groups',default=json.dumps(DEFAULT_GROUPS));p.add_argument('--allow-overlap',action='store_true',help='Diagnostics only; invalid for publication');run(p.parse_args())
if __name__=='__main__':main()
