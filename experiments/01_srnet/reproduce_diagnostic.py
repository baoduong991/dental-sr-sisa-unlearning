import sys,json,csv,hashlib
from pathlib import Path
import cv2,numpy as np,torch
from skimage.metrics import peak_signal_noise_ratio as psnr,structural_similarity as ssim
root=Path('/mnt/data/sr_training_work');sys.path.insert(0,str(root/'dental-sr-sisa-unlearning-main/model'))
from train import SRNet
out=Path('/mnt/data/Reviewer3_SR_Diagnostics');out.mkdir(exist_ok=True)
manifest=json.loads(__import__('subprocess').check_output(['unzip','-p','/mnt/data/Part3_SR_Preliminary_Trained_Checkpoint.zip','manifest.json']))
base=root/'part3_raw/secondpanoramicdataset'
torch.set_num_threads(2);m=SRNet();ck='/mnt/data/Reviewer3_SR_Continuation/best_continued.pt';m.load_state_dict(torch.load(ck,map_location='cpu',weights_only=True));m.eval()
rows=[]
with torch.inference_mode():
 for name in manifest['val_files']:
  hr=cv2.imread(str(base/name),0);h,w=hr.shape;hr=hr[:h//4*4,:w//4*4]
  lr=cv2.resize(hr,(hr.shape[1]//4,hr.shape[0]//4),interpolation=cv2.INTER_CUBIC)
  bic=cv2.resize(lr,(hr.shape[1],hr.shape[0]),interpolation=cv2.INTER_CUBIC)
  # exactly matched 32->128 patch inference, tiled non-overlap (diagnostic)
  sr=np.zeros_like(hr,dtype=np.float32)
  for y in range(0,lr.shape[0],32):
   for x in range(0,lr.shape[1],32):
    inp=torch.from_numpy(lr[y:y+32,x:x+32].astype(np.float32)[None,None]/255)
    pred=m(inp)[0,0].numpy()*255
    hh=min(pred.shape[0],sr.shape[0]-y*4);ww=min(pred.shape[1],sr.shape[1]-x*4)
    sr[y*4:y*4+hh,x*4:x*4+ww]=pred[:hh,:ww]
  sr=np.clip(sr,0,255)
  for method,im in [('bicubic',bic),('sr_patch32',sr)]:
   rows.append({'image':name,'method':method,'psnr':float(psnr(hr,im,data_range=255)),'ssim':float(ssim(hr,im,data_range=255)),'mae':float(np.mean(np.abs(hr.astype(np.float32)-im.astype(np.float32)))),'mean':float(im.mean()),'std':float(im.std())})
  print(name,round(rows[-2]['psnr'],2),round(rows[-1]['psnr'],2),flush=True)
with (out/'diagnostic_metrics.csv').open('w',newline='') as f:
 wr=csv.DictWriter(f,fieldnames=rows[0].keys());wr.writeheader();wr.writerows(rows)
summary={method:{k:float(np.mean([r[k] for r in rows if r['method']==method])) for k in ('psnr','ssim','mae','mean','std')} for method in ('bicubic','sr_patch32')}
summary['checkpoint_sha256']=hashlib.sha256(Path(ck).read_bytes()).hexdigest()
(out/'summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
