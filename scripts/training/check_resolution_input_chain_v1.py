"""Fixed small-sample comparison of resolution inputs; no test or E4."""
import csv,hashlib,json,time
from pathlib import Path
import numpy as np,torch,rasterio
from rasterio.enums import ColorInterp
from src.data.e2_training_v1 import ROOT
from src.data.degradation import degrade_to_gsd
from src.data.preprocessing import preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
from src.models.deeplabv3plus import build_deeplabv3plus
from scripts.training.run_resolution_endpoints_exploration_v1 import CacheDataset
from scripts.training.run_resolution_paired_development_v1 import OriginalValidation

OUT=ROOT/'experiments/resolution_original_reference_v1'
CFG=ROOT/'configs/protocols/current/resolution_original_reference_v1.json'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def stats(a,mask):
 a=np.asarray(a);v=a[:,mask];return {'dtype':str(a.dtype),'shape':list(a.shape),'range_all':[float(a.min()),float(a.max())],'channel_mean_valid':v.mean(axis=1).tolist(),'channel_std_valid':v.std(axis=1).tolist(),'channel_min_valid':v.min(axis=1).tolist(),'channel_max_valid':v.max(axis=1).tolist()}
def main():
 start=time.monotonic();c=json.loads(CFG.read_text());old=ROOT/'experiments/resolution_endpoints_exploration_v1';data=ROOT/'data/interim/degradation/endpoints_exploration_v1';audit=json.loads((data/'cache_audit.json').read_text());split=json.loads((data/'split_audit.json').read_text());pre=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing'];summary=json.loads((old/'summary.json').read_text())
 if sha(data/'cache_audit.json')!=c['cache_audit_sha256'] or sha(data/'split_audit.json')!=c['split_audit_sha256'] or sha(old/'config.json')!=c['old_config_sha256']:raise ValueError('input audit or config mismatch')
 torch.set_num_threads(2);records=[]
 for name in c['sources']:
  entries=list(csv.DictReader((data/(name+'.csv')).open()));model,_=build_deeplabv3plus('resnet50',ROOT/c['weights']);ck=old/name/'train_0.5m'/'last.pt';ref=summary['results'][name+'/0.5'];assert sha(ck)==ref['checkpoint_sha256'];state=torch.load(ck,map_location='cpu',weights_only=False);model.load_state_dict(state['model'],strict=True);model.cuda().eval()
  for item in c['diagnostic_samples'][name]:
   row=next(r for r in entries if r['filename']==item['filename'] and r['split']==item['split']);ar=next(r for r in audit['samples'] if r['source']==name and r['filename']==row['filename'] and r['split']==row['split']);assert sha(ROOT/ar['cache_path'])==ar['sha256'];
   assert row['img_path']==f"data/raw/CAS/{name}/img/{row['filename']}" and row['mask_path']==f"data/raw/CAS/{name}/mask/{row['filename']}"
   with rasterio.open(ROOT/row['img_path']) as ds: color=[str(x) for x in ds.colorinterp];assert ds.colorinterp==(ColorInterp.red,ColorInterp.green,ColorInterp.blue)
   x,y,v=read_tile(row,ROOT,512);x=x.copy();x[:,~v]=0
   with np.load(ROOT/ar['cache_path'],allow_pickle=False) as z: variants=z['rgb'].copy();cy=z['label'].copy();cv=z['valid'].copy()
   assert np.array_equal(y,cy) and np.array_equal(v,cv)
   identity,iy,iv,_=degrade_to_gsd(x,y,v,.2,.2);assert np.array_equal(identity,x) and np.array_equal(iy,y) and np.array_equal(iv,v)
   for idx,scale in [(None,0.2),(0,0.5),(1,1.0),(2,2.0),(3,4.0)]:
    rgb=x if idx is None else variants[idx];tensor=preprocess_rgb_uint8(rgb,pre);expected=(rgb.astype(np.float32)/np.float32(255)-np.asarray(pre['mean'],dtype=np.float32)[:,None,None])/np.asarray(pre['std'],dtype=np.float32)[:,None,None]
    assert np.array_equal(tensor,expected)
    if idx is not None:
     xx,yy,vv=CacheDataset([ar],idx,False,pre)[0];assert np.array_equal(xx.numpy(),tensor) and np.array_equal(yy.numpy()[0],y) and np.array_equal(vv.numpy()[0],v)
    elif row['split']=='val':
     xx,yy,vv=OriginalValidation([row],[ar],pre,name)[0];assert np.array_equal(xx.numpy(),tensor) and np.array_equal(yy.numpy()[0],y) and np.array_equal(vv.numpy()[0],v)
    rec={'source':name,'filename':row['filename'],'split':row['split'],'input_m':scale,'color_interpretation':color,'rgb':stats(rgb,v),'tensor':stats(tensor,v),'valid_pixels':int(v.sum()),'positive_label_pixels':int(((y==1)&v).sum()),'label_values':np.unique(y).tolist(),'common_normalization_exact':True,'same_label_valid':True,'eval':None}
    if scale in (0.2,0.5):
     assert model.training is False
     with torch.no_grad():logits=model(torch.from_numpy(tensor.copy()).unsqueeze(0).cuda())[0,0].cpu().numpy()
     lv=logits[v];pred=lv>=0;truth=y[v].astype(bool);rec['eval']={'model_training':bool(model.training),'logit_quantiles':dict(zip(['min','p01','p50','p99','max'],np.quantile(lv,[0,.01,.5,.99,1]).tolist())),'positive_prediction_fraction':float(pred.mean()),'confusion':{'tp':int((pred&truth).sum()),'fp':int((pred&~truth).sum()),'fn':int((~pred&truth).sum()),'tn':int((~pred&~truth).sum())}}
    records.append(rec)
  del model;torch.cuda.empty_cache()
 OUT.mkdir(parents=True,exist_ok=True);p=OUT/'input_chain_diagnostic.json'
 if p.exists():raise FileExistsError(p)
 result={'status':'completed','scope':'two fixed train and two fixed val tiles per source, original and four cached variants; .5 model inference on original and .5 only','config_sha256':sha(CFG),'runner_sha256':sha(Path(__file__)),'normalization':pre,'source_image_dtype':'uint8 RGB CHW','original_invalid_pixels':'zeroed identically to degraded cache','model_mode':'eval, no_grad, logits threshold 0 (probability 0.5)','samples':records,'clear_implementation_error_found':False,'limitations':['8 sampled tiles and two models do not prove all inputs or components correct','cross-dataset ground overlap not independently mapped','logit diagnostics are not formal evaluation'],'elapsed_seconds':time.monotonic()-start}
 with p.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
 print('DIAGNOSTIC_COMPLETED',len(records),'variant entries, seconds',round(result['elapsed_seconds'],2),flush=True)
if __name__=='__main__':main()
