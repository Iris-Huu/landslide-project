"""Build and validate fixed-footprint degraded exploration tiles only."""
import csv,hashlib,json,time,traceback
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np,rasterio,torch
from rasterio.enums import ColorInterp
from src.data.degradation import degrade_to_gsd
from src.metrics.checkpoint_evaluation import read_tile
from src.data.e2_training_v1 import ROOT
OUT=ROOT/'data/interim/degradation/endpoints_exploration_v1';EXP=ROOT/'experiments/resolution_endpoints_exploration_v1'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def work(item):
 name,row=item;torch.set_num_threads(1)
 with rasterio.open(ROOT/row['img_path']) as ds:
  if ds.colorinterp!=(ColorInterp.red,ColorInterp.green,ColorInterp.blue):raise ValueError('RGB color interpretation mismatch '+row['filename'])
 image,label,valid=read_tile(row,ROOT,512)
 if not valid.any():raise ValueError('empty valid '+row['filename'])
 variants=[]; metas=[]
 for scale in (.5,1.,2.,4.):
  x,y,v,m=degrade_to_gsd(image,label,valid,.2,scale)
  if x.shape!=image.shape or not np.array_equal(y,label) or not np.array_equal(v,valid) or not np.isin(y,[0,1]).all():raise ValueError('label/grid mismatch')
  variants.append(x);metas.append(m)
 path=OUT/'cache'/name/row['split']/(Path(row['filename']).stem+'.npz');path.parent.mkdir(parents=True,exist_ok=True)
 if path.exists():raise FileExistsError(path)
 with path.open('xb') as f:np.savez(f,rgb=np.stack(variants),label=label,valid=valid)
 return {'source':name,'filename':row['filename'],'split':row['split'],'cache_path':str(path.relative_to(ROOT)),'sha256':sha(path),'valid_pixels':int(valid.sum()),'positive_pixels':int(((label==1)&valid).sum()),'label_values':np.unique(label).tolist(),'metas':metas}
def main():
 start=time.monotonic();audit=json.loads((OUT/'split_audit.json').read_text());cfg=EXP/'config.json'
 if sha(cfg)!=audit['config_sha256']:raise ValueError('config changed after split')
 items=[]
 for name,sp in audit['sources'].items():
  p=ROOT/sp['selected_manifest']
  if sha(p)!=sp['manifest_sha256']:raise ValueError('manifest changed')
  items.extend((name,r) for r in csv.DictReader(p.open()))
 results=[]
 with ProcessPoolExecutor(max_workers=4) as pool:
  fs=[pool.submit(work,it) for it in items]
  for fut in as_completed(fs):
   results.append(fut.result())
   if len(results)%50==0:print('PREPARED',len(results),'of',len(items),flush=True)
 results.sort(key=lambda r:(r['source'],r['split'],r['filename'])); summary={}
 for name in audit['sources']:
  summary[name]={}
  for split in ('train','val'):
   x=[r for r in results if r['source']==name and r['split']==split];valid=sum(r['valid_pixels'] for r in x);pos=sum(r['positive_pixels'] for r in x)
   if not pos or not valid or pos==valid:raise ValueError('No class support '+name+' '+split)
   summary[name][split]={'tiles':len(x),'valid_pixels':valid,'positive_pixels':pos,'positive_fraction':pos/valid,'label_values':sorted({y for r in x for y in r['label_values']})}
 report={'status':'completed','scope':'selected exploration train/val only; no main-test or GDCLD access','samples':results,'summary':summary,'config_sha256':sha(cfg),'split_audit_sha256':sha(OUT/'split_audit.json'),'elapsed_seconds':time.monotonic()-start,'field_of_view':'identical source tile 512x512 at all scales','labels_validity':'bitwise identical across 4 scales','filter_boundary':'per tile masked filtering, no cross-split pixel read; edge padding may create edge artifacts','limitations':['label-assisted offline valid masks','artificial filtering is not measured PSF','cross-dataset ground overlap not independently mapped']}
 (OUT/'cache_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');print('COMPLETED',json.dumps(summary),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:(EXP/'cache_failure.json').write_text(json.dumps({'exception':repr(e),'traceback':traceback.format_exc()},indent=2)+'\n');raise
