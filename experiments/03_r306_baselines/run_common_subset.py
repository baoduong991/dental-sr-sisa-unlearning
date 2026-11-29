"""Reproducible R3-06 subset runner. Run in environment with GPU for feasible speed.
Uses the locally supplied official ESRGAN and SwinIR sources and checkpoints.
"""
import os, sys, csv, zipfile, io, time, argparse
import numpy as np, cv2, torch, pandas as pd
from PIL import Image
from pathlib import Path
from scipy.stats import t
sys.path.insert(0,'/mnt/data/r306_src')
from run_baselines import load_models, predict, metrics
ROOT=Path('/mnt/data')
SELECTED=['1.jpg','10.jpg','100.jpg','102.jpg','103.jpg','104.jpg']
OUT=ROOT/'R3_06_Common_Subset';OUT.mkdir(exist_ok=True)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--method',choices=['ESRGAN','SwinIR','both'],default='both');ap.add_argument('--tile',type=int,default=64);ap.add_argument('--overlap',type=int,default=12);a=ap.parse_args()
 torch.set_num_threads(min(4,os.cpu_count() or 2))
 es,sw=load_models()
 if torch.cuda.is_available():
  es=es.cuda();sw=sw.cuda()
  # predict in original script uses CPU inputs, so use local GPU-aware implementation below
 print('Device:', 'cuda' if torch.cuda.is_available() else 'cpu',flush=True)
 existing=OUT/'baseline_subset_per_image.csv'
 rows=pd.read_csv(existing).to_dict('records') if existing.exists() else []
 done={(r['image'],r['method']) for r in rows}
 with zipfile.ZipFile(ROOT/'part_01.zip') as z:
  for name in SELECTED:
   hr=np.asarray(Image.open(io.BytesIO(z.read(name))).convert('L'))
   h,w=hr.shape;hr=hr[:h//4*4,:w//4*4]
   lr=cv2.resize(hr,(hr.shape[1]//4,hr.shape[0]//4),interpolation=cv2.INTER_CUBIC)
   for method,model,window in [('ESRGAN',es,1),('SwinIR',sw,8)]:
    if a.method not in ('both',method) or (name,method) in done:continue
    tic=time.time()
    if torch.cuda.is_available():
     # GPU tiled inference: no full-resolution activations
     import torch.nn.functional as F
     H,W=lr.shape;step=a.tile-2*a.overlap
     result=np.zeros((H*4,W*4),dtype=np.uint8)
     for y in range(0,H,step):
      for x in range(0,W,step):
       y0=max(0,y-a.overlap);x0=max(0,x-a.overlap)
       y1=min(H,y+step+a.overlap);x1=min(W,x+step+a.overlap)
       patch=lr[y0:y1,x0:x1];ph,pw=patch.shape
       inp=np.repeat(patch[:,:,None],3,axis=2).transpose(2,0,1).copy()
       ten=torch.from_numpy(inp).unsqueeze(0).float().cuda()/255
       ten=F.pad(ten,(0,(-pw)%window,0,(-ph)%window),mode='replicate')
       with torch.inference_mode(): pred=model(ten).clamp(0,1)[0,:,:ph*4,:pw*4]
       rgb=pred.float().cpu().numpy()
       grey=np.clip((.299*rgb[0]+.587*rgb[1]+.114*rgb[2])*255,0,255).astype(np.uint8)
       yy1=min(H,y+step);xx1=min(W,x+step)
       result[y*4:yy1*4,x*4:xx1*4]=grey[(y-y0)*4:(yy1-y0)*4,(x-x0)*4:(xx1-x0)*4]
       del ten,pred
    else: result=predict(model,lr,a.tile,a.overlap,window)
    p,s,e=metrics(hr,result)
    rows.append({'image':name,'method':method,'psnr':p,'ssim':s,'edgesim':e,'seconds':time.time()-tic})
    pd.DataFrame(rows).to_csv(existing,index=False)
    print(name,method,'PSNR',p,'SSIM',s,'EdgeSim',e,'sec',round(time.time()-tic,1),flush=True)
 prior=pd.read_csv(ROOT/'Table6_Results/table6_per_image.csv')
 prior=prior[prior.image.isin(SELECTED)]
 allrows=pd.concat([prior,pd.DataFrame(rows)],ignore_index=True)
 allrows.to_csv(OUT/'table6_common_subset_per_image.csv',index=False)
 summary=[]
 for method,g in allrows.groupby('method'):
  row={'method':method,'n_images':g.image.nunique()}
  for k in ['psnr','ssim','edgesim']:
   v=g[k].dropna().to_numpy();n=len(v)
   row[k+'_mean']=float(v.mean()) if n else float('nan')
   row[k+'_ci95_low']=float(v.mean()-t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan')
   row[k+'_ci95_high']=float(v.mean()+t.ppf(.975,n-1)*v.std(ddof=1)/np.sqrt(n)) if n>1 else float('nan')
  summary.append(row)
 pd.DataFrame(summary).to_csv(OUT/'table6_common_subset_summary.csv',index=False)
 print('Saved:',OUT,flush=True)
if __name__=='__main__':main()
