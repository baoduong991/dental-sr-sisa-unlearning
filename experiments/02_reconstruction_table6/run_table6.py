import zipfile,io,os,time,hashlib,json
from pathlib import Path
import numpy as np,cv2,torch,pandas as pd
from scipy.stats import t
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import torch.nn as nn
out=Path('/mnt/data/Table6_Results');out.mkdir(exist_ok=True)
torch.set_num_threads(4)
class SRNet(nn.Module):
 def __init__(self):
  super().__init__();self.model=nn.Sequential(nn.Conv2d(1,64,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(64,64,3,padding=1),nn.ReLU(inplace=True),nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(64,64,3,padding=1),nn.ReLU(inplace=True),nn.Upsample(scale_factor=2,mode='nearest'),nn.Conv2d(64,64,3,padding=1),nn.ReLU(inplace=True),nn.Conv2d(64,1,3,padding=1),nn.Sigmoid())
 def forward(self,x):return self.model(x)
with zipfile.ZipFile('/mnt/data/Table6_SRNet_Epoch6_Checkpoint.zip') as z: raw=z.read('best_continued.pt')
model=SRNet().eval();model.load_state_dict(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True),strict=True)
def predict(lr,tile=96,halo=12):
 h,w=lr.shape;res=np.zeros((h*4,w*4),np.uint8)
 with torch.inference_mode():
  for y in range(0,h,tile):
   for x in range(0,w,tile):
    y0=max(0,y-halo);y1=min(h,y+tile+halo);x0=max(0,x-halo);x1=min(w,x+tile+halo)
    p=torch.from_numpy(lr[y0:y1,x0:x1].astype('float32')/255)[None,None]
    pr=model(p)[0,0].numpy();hh=min(tile,h-y);ww=min(tile,w-x)
    res[y*4:(y+hh)*4,x*4:(x+ww)*4]=np.uint8(np.clip(np.rint(pr[(y-y0)*4:(y-y0+hh)*4,(x-x0)*4:(x-x0+ww)*4]*255),0,255))
 return res
def edge(hr,pr):
 a=cv2.Canny(hr,100,200)>0;b=cv2.Canny(pr,100,200)>0
 return float((2*np.logical_and(a,b).sum()+1e-8)/(a.sum()+b.sum()+1e-8))
with zipfile.ZipFile('/mnt/data/part_01.zip') as z:
 names=sorted(n for n in z.namelist() if n.lower().endswith(('.jpg','.jpeg','.png','.tif','.tiff')) and not n.startswith('__MACOSX'))
 print('images',len(names),flush=True)
 rows=[];start=time.time()
 for i,n in enumerate(names):
  hr=cv2.imdecode(np.frombuffer(z.read(n),np.uint8),cv2.IMREAD_GRAYSCALE)
  h,w=hr.shape;hr=hr[:h//4*4,:w//4*4];lr=cv2.resize(hr,(hr.shape[1]//4,hr.shape[0]//4),interpolation=cv2.INTER_CUBIC)
  bic=cv2.resize(lr,(hr.shape[1],hr.shape[0]),interpolation=cv2.INTER_CUBIC)
  sr=predict(lr)
  for name,pr in [('Bicubic x4',bic),('SRNet epoch 6',sr)]:
   rows.append(dict(image=n,method=name,psnr=peak_signal_noise_ratio(hr,pr,data_range=255),ssim=structural_similarity(hr,pr,data_range=255),edgesim=edge(hr,pr)))
  if (i+1)%5==0 or i==0:
   pd.DataFrame(rows).to_csv(out/'table6_per_image_partial.csv',index=False)
   print(i+1,'/',len(names),'elapsed',round(time.time()-start,1),'sec',flush=True)
 df=pd.DataFrame(rows);df.to_csv(out/'table6_per_image.csv',index=False)
 summary=[]
 for method,g in df.groupby('method',sort=False):
  d={'Method':method,'N':len(g)}
  for metric in ['psnr','ssim','edgesim']:
   v=g[metric].to_numpy();mean=v.mean();sd=v.std(ddof=1);ci=t.ppf(.975,len(v)-1)*sd/np.sqrt(len(v));d[metric+'_mean']=mean;d[metric+'_sd']=sd;d[metric+'_ci_lower']=mean-ci;d[metric+'_ci_upper']=mean+ci
  summary.append(d)
 pd.DataFrame(summary).to_csv(out/'table6_summary.csv',index=False)
 with open(out/'run_metadata.json','w') as f:json.dump({'dataset_zip_sha256':hashlib.sha256(Path('/mnt/data/part_01.zip').read_bytes()).hexdigest(),'checkpoint_sha256':hashlib.sha256(raw).hexdigest(),'images':len(names),'torch':torch.__version__,'opencv':cv2.__version__,'edge_definition':'Canny 100,200 Dice','lpips':'not computed: package unavailable'},f,indent=2)
 print(pd.DataFrame(summary).to_string(index=False),flush=True)
