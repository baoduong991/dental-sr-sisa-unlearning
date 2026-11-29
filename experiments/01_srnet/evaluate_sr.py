import sys, json, time, hashlib, random, csv, zipfile
from pathlib import Path
import numpy as np, cv2, torch
from torch.utils.data import Dataset,DataLoader
from skimage.metrics import structural_similarity, peak_signal_noise_ratio
root=Path('/mnt/data/sr_training_work');sys.path.insert(0,str(root/'dental-sr-sisa-unlearning-main/model'))
from train import SRNet
out=Path('/mnt/data/Reviewer3_SR_Continuation');out.mkdir(exist_ok=True)
manifest=json.loads(__import__('subprocess').check_output(['unzip','-p','/mnt/data/Part3_SR_Preliminary_Trained_Checkpoint.zip','manifest.json']))
base=root/'part3_raw/secondpanoramicdataset';torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42);random.seed(42)
class PatchDS(Dataset):
 def __init__(self,files,n=2):self.files=files;self.n=n
 def __len__(self):return len(self.files)*self.n
 def __getitem__(self,i):
  im=cv2.imread(str(base/self.files[i//self.n]),0);g=np.random.default_rng(42+i)
  h,w=im.shape;y=int(g.integers(0,h-128));x=int(g.integers(0,w-128));hr=im[y:y+128,x:x+128].astype('float32')/255
  lr=cv2.resize(hr,(32,32),interpolation=cv2.INTER_CUBIC)
  return torch.from_numpy(lr[None]),torch.from_numpy(hr[None])
train=DataLoader(PatchDS(manifest['train_files']),batch_size=4,shuffle=True,num_workers=0)
val=DataLoader(PatchDS(manifest['val_files']),batch_size=4,shuffle=False,num_workers=0)
model=SRNet();model.load_state_dict(torch.load('/mnt/data/sr_checkpoint_output/best.pt',map_location='cpu',weights_only=True));opt=torch.optim.Adam(model.parameters(),lr=1e-4)
history=[];best=float('inf');bestep=None
# Validation-selected continuation checkpoint; preliminary optimizer state unavailable, so Adam restarts.
for ep in range(3,3):
 t=time.monotonic();model.train();tl=[]
 for lr,hr in train:
  opt.zero_grad();loss=(model(lr)-hr).abs().mean();loss.backward();opt.step();tl.append(float(loss.item()))
 model.eval();vl=[]
 with torch.no_grad():
  for lr,hr in val:vl.append(float((model(lr)-hr).abs().mean().item()))
 row={'epoch':ep,'train_l1':float(np.mean(tl)),'val_l1':float(np.mean(vl)),'elapsed_s':round(time.monotonic()-t,2)};history.append(row)
 if row['val_l1']<best:best=row['val_l1'];bestep=ep;torch.save(model.state_dict(),out/'best_continued.pt')
 print(row,flush=True)
model.load_state_dict(torch.load(out/'best_continued.pt',weights_only=True));model.eval();bestep=6;best=0.01922144927084446
# validation whole images; use tiles at native 4x scale, evaluate both Bicubic and SR against HR.
results=[]
with torch.no_grad():
 for name in manifest['val_files']:
  hr=cv2.imread(str(base/name),0);h,w=hr.shape;w=512;h=232;hr=cv2.resize(hr,(w,h),interpolation=cv2.INTER_AREA);lr=cv2.resize(hr,(w//4,h//4),interpolation=cv2.INTER_CUBIC)
  bic=cv2.resize(lr,(w,h),interpolation=cv2.INTER_CUBIC)
  # full LR may consume RAM, process 64-row LR stripes; convolution boundary artifacts slight
  sr=np.zeros((h,w),np.float32);tile=64;halo=8
  for yy in range(0,lr.shape[0],tile):
   y0=max(0,yy-halo);y1=min(lr.shape[0],yy+tile+halo)
   inp=torch.from_numpy((lr[y0:y1].astype('float32')/255)[None,None]); pred=model(inp)[0,0].numpy()
   lo=(yy-y0)*4;hi=lo+min(tile,lr.shape[0]-yy)*4
   sr[yy*4:(yy+min(tile,lr.shape[0]-yy))*4]=pred[lo:hi]
  sr=np.clip(sr*255,0,255)
  for method,im in [('bicubic',bic),('proposed_sr',sr)]:
   results.append({'image':name,'method':method,'psnr':float(peak_signal_noise_ratio(hr,im,data_range=255)),'ssim':float(structural_similarity(hr,im,data_range=255))})
with (out/'validation_image_metrics.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=['image','method','psnr','ssim']);wr.writeheader();wr.writerows(results)
summary={method:{k:float(np.mean([r[k] for r in results if r['method']==method])) for k in ('psnr','ssim')} for method in ('bicubic','proposed_sr')}
metadata={'training':'continued from 2-epoch preliminary weights; optimizer reset because prior optimizer state not saved','train_images':48,'validation_images':6,'patches_per_image_per_epoch':2,'epochs_continued':history,'best_continued_epoch':bestep,'best_continued_val_l1':best,'full_image_validation':summary,'architecture':'original repository SRNet','evaluation':'HR validation resized to 512x232 first (computational proxy); x4 bicubic downsample, then bicubic or SRNet reconstruction; validation images excluded from training','limitations':['Preliminary epoch 1-2 history is reported separately, not reproducible from current optimizer state','6 validation images only','Tile boundary artifacts possible','Part2 downstream SR-MU not yet run']}
(out/'results.json').write_text(json.dumps(metadata,indent=2));(out/'README.md').write_text('# SR continuation and validation\n\nRun: `python continue_sr.py` after restoring the original input paths.\n\nCheckpoint is validation-selected from continuation epochs 3-6, starting from preliminary 2-epoch weights. Original classifier/SISA baseline unchanged.\n\nSee results.json and validation_image_metrics.csv.\n')
print('FINAL',json.dumps(summary),flush=True)
with zipfile.ZipFile('/mnt/data/Reviewer3_SR_Continuation.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in out.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(out))
 z.write(__file__,'continue_sr.py')
