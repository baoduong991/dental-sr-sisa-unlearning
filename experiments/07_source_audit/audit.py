import argparse, json, re, hashlib, csv, itertools, statistics
from pathlib import Path
from PIL import Image, ImageOps
import numpy as np

def dhash(im):
 a=np.asarray(ImageOps.grayscale(im).resize((9,8),Image.Resampling.LANCZOS),dtype=np.int16)
 return ''.join('1' if x else '0' for x in (a[:,1:]>a[:,:-1]).ravel())
def phash(im):
 from scipy.fft import dctn
 a=np.asarray(ImageOps.grayscale(im).resize((32,32),Image.Resampling.LANCZOS),dtype=np.float64)
 d=dctn(a,norm='ortho')[:8,:8].flatten(); med=np.median(d[1:]);return ''.join('1' if v>med else '0' for v in d)
def hdist(a,b):return sum(x!=y for x,y in zip(a,b))
def run(root,out):
 root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
 records=[];metadata={};issues=[]
 for split in ['train','valid','test']:
  p=root/split/'_annotations.coco.json'; data=json.loads(p.read_text());metadata[split]=data.get('info',{})
  ann_counts={}
  for a in data['annotations']:ann_counts[a['image_id']]=ann_counts.get(a['image_id'],0)+1
  for im in data['images']:
   fn=im['file_name'];path=root/split/'imgs'/fn
   assert path.is_file(),str(path)
   m=re.fullmatch(r'(.+?)_jpg\.rf\.([a-fA-F0-9]+)\.(?:jpg|jpeg|png)',fn,re.I)
   stem=m.group(1) if m else Path(fn).stem
   with Image.open(path) as pic:
    rgb=ImageOps.exif_transpose(pic).convert('RGB')
    arr=np.asarray(rgb,dtype=np.uint8)
    records.append({'split':split,'image_id':im['id'],'filename':fn,'source_stem':stem,
     'stem_parse':'roboflow' if m else 'fallback','width':rgb.width,'height':rgb.height,
     'annotations':ann_counts.get(im['id'],0),
     'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
     'pixel_sha256':hashlib.sha256(arr.tobytes()).hexdigest(),
     'dhash':dhash(rgb),'phash':phash(rgb)})
  assert len(data['images'])==len([r for r in records if r['split']==split])
 for key in ['source_stem','sha256','pixel_sha256']:
  groups={}
  for r in records:groups.setdefault(r[key],set()).add(r['split'])
  issues.extend([{'kind':key,'key':k,'splits':sorted(v)} for k,v in groups.items() if len(v)>1])
 pairs=[]
 for a,b in itertools.combinations(records,2):
  if a['split']==b['split']:continue
  d=hdist(a['dhash'],b['dhash']);p=hdist(a['phash'],b['phash'])
  pairs.append({'split_a':a['split'],'file_a':a['filename'],'stem_a':a['source_stem'],
                'split_b':b['split'],'file_b':b['filename'],'stem_b':b['source_stem'],
                'dhash_distance':d,'phash_distance':p})
 pairs.sort(key=lambda r:(r['phash_distance'],r['dhash_distance']))
 # Conservative candidate screen, not a proof of identity.
 candidates=[r for r in pairs if r['phash_distance']<=12 or r['dhash_distance']<=10]
 def writecsv(name,items,cols):
  with (out/name).open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(items)
 writecsv('image_manifest.csv',records,list(records[0]))
 writecsv('perceptual_candidates.csv',candidates,list(pairs[0]))
 writecsv('closest_cross_split_pairs.csv',pairs[:50],list(pairs[0]))
 splitcounts={s:{'radiographs':sum(r['split']==s for r in records), 'tooth_crops':sum(r['annotations'] for r in records if r['split']==s)} for s in ['train','valid','test']}
 summary={'split_counts':splitcounts,'n_cross_split_pairs':len(pairs),
  'exact_overlap':issues,'perceptual_candidate_count':len(candidates),
  'perceptual_screen_thresholds':{'phash_distance_max':12,'dhash_distance_max':10},
  'minimum_phash_distance':min(r['phash_distance'] for r in pairs),
  'minimum_dhash_distance':min(r['dhash_distance'] for r in pairs),
  'top_closest_pairs':pairs[:10],
  'metadata':metadata,
  'conclusion':'Exact filename-stem, byte and pixel overlap absent' if not issues else 'Exact overlap detected',
  'authoritative_source_id_available':False,
  'source_radiograph_disjoint_proven':False,
  'patient_disjoint_proven':False}
 (out/'audit_summary.json').write_text(json.dumps(summary,indent=2))
 return summary
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);a=p.parse_args();print(json.dumps(run(a.root,a.out),indent=2))
