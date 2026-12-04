"""Build deterministic original-space development manifests before inspecting labels."""
import csv,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'data/interim/degradation/endpoints_exploration_v1';CONFIG=ROOT/'experiments/resolution_endpoints_exploration_v1/config.json'
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def main():
 c=json.loads(CONFIG.read_text()); report={'config_sha256':sha(CONFIG),'sources':{},'scope':'metadata only; no raster pixels/labels opened','cross_component':'excluded, relative coordinate systems not comparable'}
 for name,spec in c['sources'].items():
  grid=ROOT/spec['grid'];mem=ROOT/spec['members'];rows=[r for r in csv.DictReader(grid.open()) if int(r['component'])==spec['component']];cut=spec['cut_row']*256
  train=sorted([r for r in rows if int(r['grid_row'])*256+512<=cut-256],key=lambda x:x['filename']);val=sorted([r for r in rows if int(r['grid_row'])*256>=cut+256 and [int(r['grid_row'])%2,int(r['grid_col'])%2]==spec['val_grid_parity']],key=lambda x:x['filename'])
  if len(train)<237 or len(val)<71:raise ValueError('Insufficient candidates '+name)
  rng=np.random.default_rng(17);tr=sorted([train[i] for i in rng.choice(len(train),237,replace=False)],key=lambda x:x['filename']);ev=sorted([val[i] for i in rng.choice(len(val),71,replace=False)],key=lambda x:x['filename'])
  def rect(r):return int(r['grid_row'])*256,int(r['grid_col'])*256
  margin=min(rect(b)[0]-(rect(a)[0]+512) for a in tr for b in ev)
  if margin<512:raise ValueError('Spatial margin failed')
  for i,a in enumerate(ev):
   ar,ac=rect(a)
   for b in ev[i+1:]:
    br,bc=rect(b)
    if max(ar,br)<min(ar+512,br+512) and max(ac,bc)<min(ac+512,bc+512):raise ValueError('Validation coverage overlaps')
  entries={r['path']:r['sha256'] for r in csv.DictReader(mem.open())};out=[]
  for split,collection in [('train',tr),('val',ev)]:
   for r in collection:
    image=f"data/raw/CAS/{name}/img/{r['filename']}";mask=f"data/raw/CAS/{name}/mask/{r['filename']}"
    if image not in entries or mask not in entries:raise ValueError('missing archive members')
    out.append({'split':split,'filename':r['filename'],'component':r['component'],'grid_row':r['grid_row'],'grid_col':r['grid_col'],'img_path':image,'img_sha256':entries[image],'mask_path':mask,'mask_sha256':entries[mask]})
  path=OUT/(name+'.csv')
  if path.exists():raise FileExistsError(path)
  with path.open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
  report['sources'][name]={'grid_sha256':sha(grid),'members_sha256':sha(mem),'selected_manifest':str(path.relative_to(ROOT)),'manifest_sha256':sha(path),'train':len(tr),'val':len(ev),'eligible_before_sampling_train':len(train),'eligible_nonoverlapping_val':len(val),'minimum_train_val_row_gap_original_pixels':margin,'validation_overlapping_pairs':0,'other_components_excluded':True}
 (OUT/'split_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n');print(json.dumps(report,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
