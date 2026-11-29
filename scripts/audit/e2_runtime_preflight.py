"""Read-only E2 candidates through actual training reader and synthetic model input."""
import csv,json,sys,gc
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import torch
from src.metrics.checkpoint_evaluation import read_tile,build_model
from src.data_audit.e2_common import sha

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--check-models',action='store_true');p.add_argument('--models-only',action='store_true');p.add_argument('--manifest',type=Path,default=ROOT/'data/interim/splits/e2_equal234_candidates_v1/all_candidates.csv');p.add_argument('--candidate-summary',type=Path);a=p.parse_args();a.output_dir.mkdir(parents=True,exist_ok=False)
 manifest=a.manifest.resolve()
 summary_path=a.candidate_summary or manifest.parent/'summary.json'
 plan=json.loads(summary_path.read_text())
 if sha(manifest)!=plan['output_sha256'][manifest.name]:raise ValueError('Candidate manifest differs from recorded hash')
 with manifest.open(newline='') as f:rows=list(csv.DictReader(f))
 expected={u:{} for u in 'ABCD'}
 for q in plan['source_quotas']:expected[q['unit']][q['source']]=q['quota']
 if len(set(plan['counts'].values()))!=1 or set(plan['counts'])!=set('ABCD'):raise ValueError('Equal four-unit plan required')
 n=plan['counts']['A']
 if len(rows)!=4*n or len({(r['source'],r['filename']) for r in rows})!=4*n:raise ValueError('Unexpected count/duplicates')
 for unit,q in expected.items():
  if Counter(r['source'] for r in rows if r['unit']==unit)!=Counter(q):raise ValueError('quota mismatch')
 records=[]
 for r in ([] if a.models_only else rows):
  rec={k:r[k] for k in ('unit','source','filename')};rec.update(status='ok',error='')
  try:
   if r['approved_for_training']!='False':raise ValueError('Candidate state changed')
   for kind in ('img','mask'):
    path=ROOT/r[kind+'_path']
    if path.name!=r['filename'] or path.parent.name!=kind or path.parent.parent.name!=r['source']:raise ValueError('Pair/source path mismatch')
   image,label,valid=read_tile(r,ROOT,512);x=torch.from_numpy(image.copy()).unsqueeze(0).float()/255
   if x.shape!=(1,3,512,512) or not bool(torch.isfinite(x).all()) or x.min()<0 or x.max()>1:raise ValueError('Invalid normalized model input')
   if not valid.any() or ((label==1)&~valid).any():raise ValueError('NoData positive preservation failed')
   rec.update(valid_pixels=int(valid.sum()),positive_pixels=int(label.sum()),input_min=float(x.min()),input_max=float(x.max()))
  except Exception as e:rec.update(status='error',error=f'{type(e).__name__}: {e}')
  records.append(rec)
  if len(records)%n==0:print('checked',len(records),flush=True)
 with (a.output_dir/'candidates.csv').open('x',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['unit','source','filename','status','error','valid_pixels','positive_pixels','input_min','input_max']);w.writeheader();w.writerows(records)
 models=[]
 if a.check_models:
  checks=json.loads((ROOT/'weights/dinov3/checksums.json').read_text())
  specs=[('deeplab',{'architecture':'deeplabv3plus','encoder':'resnet50'}),('segformer',{'architecture':'segformer','encoder':'mit_b2'})]
  for v in ['lvd1689m','sat493m']:
   folder='dinov3-vitl16-pretrain-'+v
   specs.append(('dinov3_'+v,{'architecture':'dinov3_linear','snapshot':str(ROOT/'weights/dinov3'/folder),'snapshot_sha256':{n:checks[folder+'/'+n]['sha256'] for n in ['model.safetensors','config.json','preprocessor_config.json']}}))
  for name,spec in specs:
   rec={'model':name,'spec':spec}
   try:
    model=build_model(spec,ROOT).eval();device='cuda:0' if torch.cuda.is_available() else 'cpu';model.to(device)
    with torch.inference_mode():z=model(torch.zeros((1,3,512,512),device=device))
    if z.shape!=(1,1,512,512) or not bool(torch.isfinite(z).all()):raise ValueError('Model contract failed')
    rec.update(status='ok',device=device,output_shape=list(z.shape));del model,z;gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()
   except Exception as e:rec.update(status='error',error=f'{type(e).__name__}: {e}')
   models.append(rec);print(name,rec['status'],flush=True)
 result={'candidate_count':0 if a.models_only else len(rows),'models_only':a.models_only,'candidate_errors':sum(r['status']!='ok' for r in records),'quota_counts':expected,'models':models,'candidate_summary_sha256':sha(summary_path),'manifest_sha256':sha(manifest),'per_candidate_sha256':sha(a.output_dir/'candidates.csv'),'source_sha256':sha(Path(__file__)),'scope':f'Training candidates only; no test files or optimizer updates; N={n} remains unapproved.'}
 (a.output_dir/'run.json').write_text(json.dumps(result,indent=2)+'\n')
 if result['candidate_errors'] or any(m['status']!='ok' for m in models):raise SystemExit('Preflight errors')
if __name__=='__main__':main()
