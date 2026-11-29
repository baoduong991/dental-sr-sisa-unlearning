
"""Post-training score-based membership inference audit; baseline remains unchanged.
Train members vs test nonmembers. Test labels NEVER used to train classifiers.
Report class-conditional results and bootstrap CIs, not privacy guarantees.
"""
import argparse,sys,json,csv,platform,hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score
import sklearn
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def score_features(model,X):
    prob=model.predict_proba(X)
    return {'max_confidence':prob.max(axis=1),
            'negative_entropy':np.sum(prob*np.log(np.clip(prob,1e-12,1)),axis=1)}
def auc_ci(member,nonmember,seed=42,B=1000):
    # Scores higher => more likely member; balanced AUC unaffected by prevalence.
    a=np.asarray(member);b=np.asarray(nonmember)
    if len(a)<2 or len(b)<2:return None
    labels=np.r_[np.ones(len(a)),np.zeros(len(b))]
    observed=float(roc_auc_score(labels,np.r_[a,b]))
    rng=np.random.default_rng(seed)
    vals=[]
    for _ in range(B):
        aa=rng.choice(a,len(a),replace=True);bb=rng.choice(b,len(b),replace=True)
        vals.append(roc_auc_score(labels,np.r_[aa,bb]))
    return {'auc':observed,'ci95_percentile':[float(x) for x in np.percentile(vals,[2.5,97.5])],
            'n_members':len(a),'n_nonmembers':len(b),
            'bootstrap_unit':'tooth crop; not independent radiograph'}
def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--root',required=True);pa.add_argument('--out',required=True)
    pa.add_argument('--forget',type=int,default=8);pa.add_argument('--bootstrap',type=int,default=1000)
    pa.add_argument('--baseline-source',default='/mnt/data/Phase2_Final_Evidence')
    args=pa.parse_args()
    sys.path.insert(0,args.baseline_source)
    from run_experiment import load_coco,Sharded,DEFAULT_GROUPS
    out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    sets={s:load_coco(args.root,s) for s in ['train','valid','test']}
    X,y,_,_=sets['train']
    before=Sharded(DEFAULT_GROUPS).fit(X,y)
    after=Sharded(DEFAULT_GROUPS).fit(X,y)
    after.delete_class(X,y,args.forget)
    ref=Sharded(DEFAULT_GROUPS).fit(X[y!=args.forget],y[y!=args.forget])
    assert after.classes()==ref.classes()
    rows=[];summary={}
    for name,model in [('before',before),('after',after),('scratch_reference',ref)]:
        a=score_features(model,sets['train'][0]);b=score_features(model,sets['test'][0])
        summary[name]={}
        for cohort in ['retained','forgotten']:
            ma=sets['train'][1]!=args.forget if cohort=='retained' else sets['train'][1]==args.forget
            mb=sets['test'][1]!=args.forget if cohort=='retained' else sets['test'][1]==args.forget
            summary[name][cohort]={}
            for score in a:
                r=auc_ci(a[score][ma],b[score][mb],seed=42,B=args.bootstrap)
                summary[name][cohort][score]=r
                rows.append({'model':name,'cohort':cohort,'score':score,**r})
        np.savez_compressed(out/f'{name}_mia_scores.npz',
            train_y=sets['train'][1],test_y=sets['test'][1],
            train_max_confidence=a['max_confidence'],test_max_confidence=b['max_confidence'],
            train_negative_entropy=a['negative_entropy'],test_negative_entropy=b['negative_entropy'])
    # Per-class AUC removes some class-composition confounding.
    for name,model in [('before',before),('after',after),('scratch_reference',ref)]:
        a=score_features(model,sets['train'][0]);b=score_features(model,sets['test'][0])
        summary[name]['per_class']={}
        for c in sorted(set(sets['train'][1])&set(sets['test'][1])):
            ma=sets['train'][1]==c;mb=sets['test'][1]==c
            summary[name]['per_class'][str(int(c))]=auc_ci(a['max_confidence'][ma],b['max_confidence'][mb],seed=42,B=args.bootstrap)
    # Check all score vectors equal post and scratch
    assert np.array_equal(score_features(after,sets['test'][0])['max_confidence'],score_features(ref,sets['test'][0])['max_confidence'])
    summary['protocol']={'membership':'train tooth crops vs test tooth crops; class-stratified cohort',
                         'attack':'unsupervised threshold score, evaluated by ROC-AUC; no attack threshold selected on test',
                         'models':'baseline LR-SISA before, localized deletion, scratch reference',
                         'forget_class':args.forget,'seed':42,'bootstrap':args.bootstrap,
                         'limitations':['Bootstrap treats crops as independent; radiograph-clustered CI needed',
                         'Pre/post score distributions are not a certified privacy measure',
                         'Class-level deletion means forgotten-class loss is undefined post deletion',
                         'No patient-disjoint split verified','No SR-network forgetting']}
    summary['environment']={'python':platform.python_version(),'sklearn':sklearn.__version__,
        'baseline_sha256':sha(Path(args.baseline_source)/'run_experiment.py'),
        'annotation_sha256':{s:sha(Path(args.root)/s/'_annotations.coco.json') for s in sets}}
    (out/'mia_results.json').write_text(json.dumps(summary,indent=2))
    with (out/'mia_summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['model','cohort','score','auc','ci95_low','ci95_high','n_members','n_nonmembers'])
        w.writeheader()
        for r in rows:w.writerow({'model':r['model'],'cohort':r['cohort'],'score':r['score'],'auc':r['auc'],
             'ci95_low':r['ci95_percentile'][0],'ci95_high':r['ci95_percentile'][1],
             'n_members':r['n_members'],'n_nonmembers':r['n_nonmembers']})
    print(json.dumps({m:{co:{k:v['auc'] for k,v in summary[m][co].items()} for co in ('retained','forgotten')} for m in ('before','after','scratch_reference')},indent=2))
if __name__=='__main__':main()
