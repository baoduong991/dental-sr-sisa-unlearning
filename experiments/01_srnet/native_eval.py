import sys,json,csv,time,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from skimage.metrics import peak_signal_noise_ratio,structural_similarity
root=Path('/mnt/data/sr_training_work');sys.path.insert(0,str(root/'dental-sr-sisa-unlearning-main/model'))
from train import SRNet
out=Path('/mnt/data/Reviewer3_SR_Native_Resolution');out.mkdir(exist_ok=True)
manifest=json.loads(__import__('subprocess').check_output(['unzip','-p','/mnt/data/Part3_SR_Preliminary_Trained_Checkpoint.zip','manifest.json']))
model=SRNet();ck=Path('/mnt/data/Reviewer3_SR_Continuation/best_continued.pt');model.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));model.eval();torch.set_num_threads(2)
base=root/'part3_raw/secondpanoramicdataset';rows=[];tic=time.monotonic()
with torch.inference_mode():
 for name in manifest['val_files']:
  hr=cv2.imread(str(base/name),cv2.IMREAD_GRAYSCALE);H,W=hr.shape;H-=H%4;W-=W%4;hr=hr[:H,:W]
  lr=cv2.resize(hr,(W//4,H//4),interpolation=cv2.INTER_CUBIC)
  bic=cv2.resize(lr,(W,H),interpolation=cv2.INTER_CUBIC)
  sr=np.empty((H,W),dtype=np.float32)
  # Tile with halo: output center from model predictions with shared context
  tile=64;halo=12
  for y in range(0,lr.shape[0],tile):
   for x in range(0,lr.shape[1],tile):
    ey=min(y+tile,lr.shape[0]);ex=min(x+tile,lr.shape[1]);y0=max(0,y-halo);x0=max(0,x-halo);y1=min(lr.shape[0],ey+halo);x1=min(lr.shape[1],ex+halo)
    inp=torch.from_numpy(lr[y0:y1,x0:x1].astype(np.float32)[None,None]/255)
    pred=model(inp)[0,0].numpy()
    sr[4*y:4*ey,4*x:4*ex]=pred[4*(y-y0):4*(ey-y0),4*(x-x0):4*(ex-x0)]
  sr=np.clip(sr*255,0,255)
  for method,img in [('bicubic',bic),('proposed_sr',sr)]:
   rows.append({'image':name,'height':H,'width':W,'method':method,'psnr':float(peak_signal_noise_ratio(hr,img,data_range=255)),'ssim':float(structural_similarity(hr,img,data_range=255))})
  print(name, 'done',round(time.monotonic()-tic,1),flush=True)
with (out/'native_image_metrics.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)
summary={m:{k:float(np.mean([r[k] for r in rows if r['method']==m])) for k in ('psnr','ssim')} for m in ('bicubic','proposed_sr')}
result={'summary':summary,'n_validation_images':len(manifest['val_files']),'full_resolution':True,'crop':'bottommost 1 pixel cropped from original 1309 height to ensure dimensions divisible by 4','degradation':'cv2.INTER_CUBIC downsample x4','bicubic':'cv2.INTER_CUBIC upsample x4','inference':'SRNet tiled LR 64x64 with 12-pixel halo, sigmoid output clipped to [0,255]','checkpoint_sha256':hashlib.sha256(ck.read_bytes()).hexdigest(),'elapsed_seconds':time.monotonic()-tic,'limitations':['No original Part 3 LR acquisition images; synthetic x4 degradation','6 validation radiographs only','Training used randomly cropped 128x128 HR patches','Checkpoint selected by patch validation L1, not full-image PSNR/SSIM','Part 2 downstream ablation pending']}
(out/'native_results.json').write_text(json.dumps(result,indent=2))
print('SUMMARY',json.dumps(result,indent=2),flush=True)
