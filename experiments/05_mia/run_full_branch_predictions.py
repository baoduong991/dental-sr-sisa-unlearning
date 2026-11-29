# R3-01: original runner augmented ONLY to save pre/after/scratch predictions for each mode.
# Requires original dataset extraction, Phase2_Final_Evidence, SRNet model and checkpoint at original absolute paths.
import sys,json,csv,time,hashlib
from pathlib import Path
import numpy as np,cv2,torch
from sklearn.metrics import accuracy_score,f1_score
sys.path.insert(0,'/mnt/data/Phase2_Final_Evidence')
sys.path.insert(0,'/mnt/data/sr_training_work/dental-sr-sisa-unlearning-main/model')
from run_experiment import Sharded,DEFAULT_GROUPS
from train import SRNet
ROOT=Path('/mnt/data/secondpart_extracted');OUT=Path('/mnt/data/Reviewer3_R301_Full_Outputs');OUT.mkdir(exist_ok=True)
torch.set_num_threads(2);torch.manual_seed(42)
model=SRNet().eval();checkpoint=Path('/mnt/data/Reviewer3_SR_Continuation/best_continued.pt');model.load_state_dict(torch.load(checkpoint,map_location='cpu',weights_only=True))
@torch.no_grad()
def sr_infer(gray):
 h,w=gray.shape
 # Make LR dimensions equal to those used in bicubic branch, then reconstruct at 4x, resize back to exact original geometry.
 low=cv2.resize(gray,(max(1,w//4),max(1,h//4)),interpolation=cv2.INTER_CUBIC)
 H,W=low.shape; result=np.empty((H*4,W*4),dtype=np.float32)
 tile=96; halo=8
 for y in range(0,H,tile):
  y0=max(0,y-halo);y1=min(H,y+tile+halo)
  # process full width in chunks too
  for x in range(0,W,tile):
   x0=max(0,x-halo);x1=min(W,x+tile+halo)
   patch=torch.from_numpy(low[y0:y1,x0:x1].astype(np.float32)[None,None]/255.)
   pred=model(patch)[0,0].numpy();hh=min(tile,H-y);ww=min(tile,W-x)
   result[y*4:(y+hh)*4,x*4:(x+ww)*4]=pred[(y-y0)*4:(y-y0+hh)*4,(x-x0)*4:(x-x0+ww)*4]
 return cv2.resize(np.clip(result*255,0,255).astype(np.uint8),(w,h),interpolation=cv2.INTER_LINEAR)
def load(split,mode):
 folder=ROOT/split;d=json.loads((folder/'_annotations.coco.json').read_text());images={a['id']:a for a in d['images']}
 cache={};features=[];labels=[];ids=[]
 for a in sorted(d['annotations'],key=lambda z:(z['image_id'],z['id'])):
  c=int(a['category_id'])
  if c==0:continue
  name=images[a['image_id']]['file_name']
  if name not in cache:
   g=cv2.imread(str(folder/'imgs'/name),cv2.IMREAD_GRAYSCALE)
   if g is None:raise FileNotFoundError(name)
   if mode=='bicubic_x4':
    h,w=g.shape;g=cv2.resize(cv2.resize(g,(max(1,w//4),max(1,h//4)),interpolation=cv2.INTER_CUBIC),(w,h),interpolation=cv2.INTER_CUBIC)
   elif mode=='proposed_sr':g=sr_infer(g)
   cache[name]=g
  g=cache[name];x,y,w,h=map(float,a['bbox']);x1=max(0,int(np.floor(x)));y1=max(0,int(np.floor(y)));x2=min(g.shape[1],int(np.ceil(x+w)));y2=min(g.shape[0],int(np.ceil(y+h)))
  if x2<=x1 or y2<=y1:raise ValueError(a['id'])
  crop=cv2.resize(g[y1:y2,x1:x2],(64,64),interpolation=cv2.INTER_AREA if max(x2-x1,y2-y1)>64 else cv2.INTER_LINEAR)
  features.append(crop.astype('float32').ravel()/255);labels.append(c);ids.append(name)
 return np.stack(features),np.asarray(labels),np.asarray(ids)
rows=[]
for mode in ('original','bicubic_x4','proposed_sr'):
 t=time.monotonic();ds={s:load(s,mode) for s in ('train','valid','test')};X,y,_=ds['train'];forget=8
 before=Sharded(DEFAULT_GROUPS).fit(X,y);loc=Sharded(DEFAULT_GROUPS).fit(X,y);loc.delete_class(X,y,forget);ref=Sharded(DEFAULT_GROUPS).fit(X[y!=forget],y[y!=forget]);assert loc.classes()==ref.classes()
 for split,(xx,yy,ids) in ds.items():
  for stage,estimator in [('before',before),('after',loc),('scratch',ref)]:
   np.savez_compressed(OUT/f'{mode}_{stage}_{split}.npz',y=yy,filename=ids,pred=estimator.predict(xx),proba=estimator.predict_proba(xx),classes=np.asarray(estimator.classes()))
  mask=yy!=forget;pred=loc.predict(xx);rpred=ref.predict(xx);prob=loc.predict_proba(xx);rprob=ref.predict_proba(xx)
  assert np.array_equal(pred,rpred) and np.allclose(prob,rprob,atol=1e-12)
  classes=[c for c in loc.classes() if c!=forget]
  rows.append({'mode':mode,'split':split,'retained_n':int(mask.sum()),'retained_accuracy':float(accuracy_score(yy[mask],pred[mask])),'retained_macro_f1':float(f1_score(yy[mask],pred[mask],labels=classes,average='macro',zero_division=0)),'scratch_agreement':float(np.mean(pred==rpred)),'max_probability_difference':float(np.max(np.abs(prob-rprob)))})
  np.savez_compressed(OUT/f'{mode}_{split}.npz',y=yy,filename=ids,pred=pred,proba=prob,classes=loc.classes())
 print(mode,'elapsed',round(time.monotonic()-t,2),flush=True)
with (OUT/'metrics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
(OUT/'manifest.json').write_text(json.dumps({'baseline':'unchanged Phase2_Final_Evidence/run_experiment.py: class-disjoint 3-shard LR, C=0.1, max_iter=2000, random_state=42','forget_class':8,'checkpoint':str(checkpoint),'checkpoint_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest(),'sr':'Part2 exported image -> bicubic downsample x4 -> SRNet inference x4 (32x32 LR tiles, halo 8) -> align to original dimensions -> original COCO bounding boxes -> grayscale 64x64 crop','limits':['SRNet checkpoint underperforms Bicubic in native Part3 validation PSNR/SSIM','Part2 original export is not independently verified high-resolution ground truth','Only 6 Part2 test radiographs','No SR model unlearning','Source/patient identity unconfirmed']},indent=2))
print(json.dumps(rows,indent=2),flush=True)
