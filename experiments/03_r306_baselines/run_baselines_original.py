import os,sys,types,zipfile,io,csv,time,hashlib,argparse
import numpy as np,cv2,torch
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy.stats import t
ROOT='/mnt/data'; sys.path.insert(0,ROOT+'/r306_src/SwinIR-main')
# Offline compatibility shim for timm.layers, using PyTorch equivalents at inference.
timm=types.ModuleType('timm'); models=types.ModuleType('timm.models'); layers=types.ModuleType('timm.models.layers')
class DropPath(torch.nn.Module):
 def __init__(self,drop_prob=0.): super().__init__();self.drop_prob=drop_prob
 def forward(self,x): return x
layers.DropPath=DropPath; layers.to_2tuple=lambda x: x if isinstance(x,tuple) else (x,x);layers.trunc_normal_=torch.nn.init.trunc_normal_
sys.modules.update({'timm':timm,'timm.models':models,'timm.models.layers':layers})
from models.network_swinir import SwinIR
# Load BasicSR RRDB implementation with its two local helpers (avoid importing unrelated training-only deps).
from torch import nn
from torch.nn import functional as F
src=open(ROOT+'/r306_src/BasicSR-master/basicsr/archs/rrdbnet_arch.py').read()
src=src[src.index('class ResidualDenseBlock'):]
class DummyRegistry:
 def register(self):return lambda c:c
ARCH_REGISTRY=DummyRegistry()
def default_init_weights(module_list,scale=1):pass
def make_layer(block,n,**kwargs):return nn.Sequential(*[block(**kwargs) for _ in range(n)])
def pixel_unshuffle(x,scale):return F.pixel_unshuffle(x,scale)
exec(src,globals())

def load_models():
 a=torch.load(ROOT+'/ESRGAN_SRx4_DF2KOST_official-ff704c30.pth',map_location='cpu',weights_only=False)['params']
 es=RRDBNet(3,3,scale=4,num_feat=64,num_block=23,num_grow_ch=32);es.load_state_dict(a,strict=True);es.eval()
 b=torch.load(ROOT+'/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth',map_location='cpu',weights_only=False)['params']
 sw=SwinIR(upscale=4,in_chans=3,img_size=64,window_size=8,img_range=1.,depths=[6,6,6,6,6,6],embed_dim=180,num_heads=[6,6,6,6,6,6],mlp_ratio=2,upsampler='pixelshuffle',resi_connection='1conv');sw.load_state_dict(b,strict=True);sw.eval()
 return es,sw

def predict(model,lr,tile=64,overlap=12,window=1):
 # Tile with overlapping inference and crop central region to minimize seams.
 h,w=lr.shape; step=tile-2*overlap
 result=np.zeros((h*4,w*4),np.float32); weight=np.zeros_like(result)
 for y in range(0,h,step):
  for x in range(0,w,step):
   y0=max(0,y-overlap);x0=max(0,x-overlap);y1=min(h,y+step+overlap);x1=min(w,x+step+overlap)
   patch=lr[y0:y1,x0:x1];ph,pw=patch.shape
   # Pad to multiple of window; reflect may fail if pad exceeds dim; use replicate.
   pad_h=(-ph)%window;pad_w=(-pw)%window
   rgb=np.repeat(patch[:,:,None],3,axis=2).transpose(2,0,1).copy()
   z=torch.from_numpy(rgb).unsqueeze(0).float()/255.
   z=F.pad(z,(0,pad_w,0,pad_h),mode='replicate')
   with torch.inference_mode():o=model(z).clamp(0,1)[0,:,:ph*4,:pw*4]
   o=(o[0]*.299+o[1]*.587+o[2]*.114).numpy()*255.
   yy0=y*4;xx0=x*4;yy1=min(h,y+step)*4;xx1=min(w,x+step)*4
   cy0=(y-y0)*4;cx0=(x-x0)*4
   result[yy0:yy1,xx0:xx1]=o[cy0:cy0+yy1-yy0,cx0:cx0+xx1-xx0]
   weight[yy0:yy1,xx0:xx1]=1
 assert np.all(weight==1)
 return np.clip(result,0,255).astype(np.uint8)

def metrics(hr,pred):
 p=peak_signal_noise_ratio(hr,pred,data_range=255)
 s=structural_similarity(hr,pred,data_range=255)
 a=cv2.Canny(hr,100,200)>0;b=cv2.Canny(pred,100,200)>0
 e=2*np.logical_and(a,b).sum()/(a.sum()+b.sum()) if (a.sum()+b.sum()) else 1.
 return float(p),float(s),float(e)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--limit',type=int,default=107);ap.add_argument('--method',choices=['ESRGAN','SwinIR','both'],default='both');args=ap.parse_args()
 torch.set_num_threads(min(4,os.cpu_count() or 2))
 es,sw=load_models(); print('CHECKPOINTS STRICTLY LOADED',flush=True)
 with zipfile.ZipFile(ROOT+'/part_01.zip') as z: names=sorted(n for n in z.namelist() if n.lower().endswith(('.jpg','.png','.jpeg')) and not n.startswith('__MACOSX/'))
 os.makedirs(ROOT+'/R3_06_Results',exist_ok=True)
 out=ROOT+'/R3_06_Results/baselines_per_image.csv';old=[]
 if os.path.exists(out):
  with open(out) as f:old=list(csv.DictReader(f))
 done={(r['filename'],r['method']) for r in old};rows=old[:]
 methods={'ESRGAN':(es,1),'SwinIR':(sw,8)}
 for i,name in enumerate(names[:args.limit]):
  hr=np.asarray(Image.open(io.BytesIO(z.read(name))).convert('L')) if False else None
  with zipfile.ZipFile(ROOT+'/part_01.zip') as z:hr=np.asarray(Image.open(io.BytesIO(z.read(name))).convert('L'))
  H,W=hr.shape;hr=hr[:H//4*4,:W//4*4];lr=cv2.resize(hr,(hr.shape[1]//4,hr.shape[0]//4),interpolation=cv2.INTER_CUBIC)
  for method,(model,window) in methods.items():
   if args.method not in (method,'both') or (name,method) in done:continue
   st=time.time();pred=predict(model,lr,64,12,window);p,s,e=metrics(hr,pred)
   row={'filename':name,'method':method,'psnr':p,'ssim':s,'edgesim':e,'seconds':time.time()-st};rows.append(row)
   with open(out,'w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(row));wr.writeheader();wr.writerows(rows)
   print(i+1,len(names),method,round(p,4),round(s,4),round(e,4),'seconds',round(row['seconds'],1),flush=True)
 print('Saved',out)
if __name__=='__main__':main()
