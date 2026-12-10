"""Pre-register and stream 24 hash-pinned DINO heads under original mosaic protocol."""
import argparse,csv,datetime,hashlib,importlib.util,json,os,sys,time,traceback
from collections import defaultdict
from pathlib import Path
import numpy as np,torch
from src.data_audit.e2_common import sha
from src.metrics.mosaic_v1 import ProbabilityMosaic
from src.metrics.boundary_v1 import boundary_counts,boundary_metrics
from src.metrics.spatial_bootstrap_v1 import METRICS,block_counts,bootstrap,metrics
from src.models.dinov3_segmentation import build_local_dinov3

ROOT=Path(__file__).resolve().parents[2]
DINO=ROOT/'configs/protocols/current/dinov3_n237_controlled_800_v1.json'
ORIG=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'
INV=ROOT/'experiments/dinov3_n237_controlled_800_v1/matrix_inventory.json'
OLD_SOURCE=ROOT/'reproducibility/sources/e964b5d1eaded4aed7b180d7344d78350d4bf66471ca4cc40d9358beb7febc91/checkpoint_evaluation.py'
OLD_BLOCKS=ROOT/'experiments/deeplab_n237_target_test_xYpsv4Wh/all_spatial_block_counts.npz'
PROTO=ROOT/'configs/protocols/current/dinov3_n237_target_test_frozen_v1.json'
OUT=ROOT/'experiments/dinov3_n237_target_test_final_v1'
CHECK=ROOT/'experiments/dinov3_n237_target_test_preflight_v1'
RAW=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
FILES=['src/metrics/mosaic_v1.py','src/metrics/boundary_v1.py','src/metrics/spatial_bootstrap_v1.py','src/data/nodata_v1.py','src/data/preprocessing.py','src/models/dinov3_segmentation.py','scripts/training/evaluate_dinov3_n237_final_v1.py']

def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def atomic(path,obj):
 p=Path(path);t=p.with_name(p.name+'.tmp')
 with t.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(t,p)
def testrows():
 c=json.loads(ORIG.read_text());p=(ORIG.parent/c['manifest']).resolve()
 if sha(p)!=c['manifest_sha256']:raise ValueError('test split hash mismatch')
 with p.open(newline='',encoding='utf-8-sig') as f:rows=[r for r in csv.DictReader(f) if r['split_v1']=='test']
 if len(rows)!=149 or len({r['filename'] for r in rows})!=149 or any(Path(r['filename']).name!=r['filename'] or r['component']!='2' or r['platform']!='UAV' for r in rows):raise ValueError('test manifest mismatch')
 return p,rows

def load_snapshot():
 if sha(OLD_SOURCE)!='e964b5d1eaded4aed7b180d7344d78350d4bf66471ca4cc40d9358beb7febc91':raise ValueError('original snapshot mismatch')
 spec=importlib.util.spec_from_file_location('formal_evaluation_snapshot',OLD_SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def selfcheck():
 CHECK.mkdir(exist_ok=False)
 import unittest
 loader=unittest.TestLoader();suite=unittest.TestSuite()
 for pattern in ['test_mosaic_v1.py','test_boundary_v1.py','test_spatial_bootstrap_v1.py']:
  suite.addTests(loader.discover(str(ROOT/'tests'),pattern=pattern))
 result=unittest.TextTestRunner(verbosity=1).run(suite)
 if not result.wasSuccessful():raise RuntimeError('synthetic metric tests failed')
 snap=load_snapshot();current=__import__('src.metrics.checkpoint_evaluation',fromlist=['read_tile'])
 import inspect
 for name in ['read_tile','prepare_tile_input']:
  if inspect.getsource(getattr(snap,name))!=inspect.getsource(getattr(current,name)):raise ValueError('original function diverged '+name)
 d={'status':'passed','tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'original_and_current_read_tile_and_input_identical':True,'test_rasters_opened':False,'created_utc':now()}
 atomic(CHECK/'synthetic_checks.json',d);print('SELF_CHECK_PASSED',json.dumps(d),flush=True)

def freeze():
 if PROTO.exists() or OUT.exists():raise FileExistsError('Refuse to replace protocol or result')
 checks=json.loads((CHECK/'synthetic_checks.json').read_text())
 if checks['status']!='passed':raise ValueError('checks failed')
 orig=json.loads(ORIG.read_text());cfg=json.loads(DINO.read_text());inv=json.loads(INV.read_text())
 if inv['status']!='completed' or inv['config_sha256']!=sha(DINO):raise ValueError('matrix inventory/config mismatch')
 split,rows=testrows();want={(v,u,s) for v in cfg['variants'] for u in 'ABCD' for s in [17,42,123]}
 entries=inv['entries'];present={(e['variant'],e['unit'],e['seed']) for e in entries}
 if len(entries)!=24 or present!=want:raise ValueError('matrix incomplete or duplicate')
 if sha(OLD_BLOCKS)!=json.loads((OLD_BLOCKS.parent/'summary.json').read_text())['all_spatial_block_counts_sha256']:raise ValueError('original blocks hash mismatch')
 for name,expected in orig['source_sha256'].items():
  p=(ORIG.parent/name).resolve()
  if p==ROOT/'src/metrics/checkpoint_evaluation.py':p=OLD_SOURCE
  if sha(p)!=expected:raise ValueError('original protocol source hash mismatch '+str(p))
 variants={}
 for v,info in cfg['variants'].items():
  snapshot=ROOT/info['snapshot'];f={'model.safetensors':info['weights_sha256'],'config.json':info['config_sha256'],'preprocessor_config.json':info['preprocessor_sha256']}
  for n,h in f.items():
   if sha(snapshot/n)!=h:raise ValueError('snapshot hash mismatch '+v+'/'+n)
  pre=json.loads((snapshot/'preprocessor_config.json').read_text());modelcfg=json.loads((snapshot/'config.json').read_text())
  if pre['image_mean']!=info['mean'] or pre['image_std']!=info['std'] or modelcfg['hidden_size']!=1024 or modelcfg['patch_size']!=16 or modelcfg['num_register_tokens']!=4:raise ValueError('snapshot geometry/preprocessing mismatch')
  variants[v]={'snapshot':info['snapshot'],'sha256':f,'mean':info['mean'],'std':info['std'],'input':'RGB uint8 /255, no resize; encoder applies mean/std once'}
 runs=[]
 for e in entries:
  v,u,seed=e['variant'],e['unit'],e['seed'];cp=ROOT/e['checkpoint']
  if e['status'] not in ('completed','reused_development') or sha(cp)!=e['checkpoint_sha256']:raise ValueError('head checkpoint mismatch')
  s=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
  if s['successful_updates']!=800 or set(s['head'])!={'weight','bias'} or tuple(s['head']['weight'].shape)!=(1,1024,1,1) or tuple(s['head']['bias'].shape)!=(1,) or any(not torch.isfinite(t).all() for t in s['head'].values()):raise ValueError('head format or endpoint mismatch')
  if e['status']=='completed':
   identity=ROOT/'experiments/dinov3_n237_controlled_800_v1'/v/u/f'seed{seed}'/'identity.json'
   if sha(identity)!=s['identity_sha256']:raise ValueError('identity hash mismatch')
   x=json.loads(identity.read_text())
   if (x['variant'],x['unit'],x['seed'])!=(v,u,seed) or x['config_sha256']!=sha(DINO) or x['manifest_sha256']!=cfg['unit_manifests'][u]['sha256'] or x['encoder_weights_sha256']!=cfg['variants'][v]['weights_sha256'] or x['encoder_state_sha256_before']!=s['encoder_state_sha256']:raise ValueError('head/encoder identity mismatch')
   proof={'identity':str(identity.relative_to(ROOT)),'sha256':sha(identity)}
  else:
   proofp=ROOT/e['summary'];proof=json.loads(proofp.read_text())
   if (v,u,seed)!=('lvd1689m','A',17) or s['encoder_weights_sha256']!=cfg['variants'][v]['weights_sha256'] or proof['checkpoint_sha256']!=e['checkpoint_sha256'] or proof['encoder_state_sha256_before']!=s['encoder_state_sha256']:raise ValueError('reused head evidence mismatch')
   proof={'reuse_audit':str(proofp.relative_to(ROOT)),'sha256':sha(proofp)}
  runs.append({'id':f'{v}_{u}_{seed}','variant':v,'unit':u,'seed':seed,'checkpoint':e['checkpoint'],'checkpoint_sha256':e['checkpoint_sha256'],'updates':800,'proof':proof,'encoder_state_sha256':s['encoder_state_sha256']});del s
 top=min(int(r['grid_row']) for r in rows)*256;left=min(int(r['grid_col']) for r in rows)*256
 h=max(int(r['grid_row']) for r in rows)*256+512-top;w=max(int(r['grid_col']) for r in rows)*256+512-left
 stat=os.statvfs(ROOT);disk=stat.f_bavail*stat.f_frsize;memmax=Path('/sys/fs/cgroup/memory.max').read_text().strip();memcur=int(Path('/sys/fs/cgroup/memory.current').read_text());memavail=(int(memmax)-memcur) if memmax!='max' else None
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 free_gpu,total_gpu=torch.cuda.mem_get_info();disk_need=2*1024**3+128*1024**2;ram_need=10*1024**3;gpu_need=8*1024**3
 if disk<disk_need or (memavail is not None and memavail<ram_need) or free_gpu<gpu_need:raise RuntimeError('Insufficient disk/RAM/GPU safety reserve')
 protocol={'schema_version':1,'status':'frozen_before_test_access','created_utc':now(),'project_timezone':'Asia/Shanghai UTC+08:00','scope':'DINO LVD and SAT, A/B/C/D x 17/42/123, 24 fixed heads, once',
 'history':'Main 149 test already accessed for earlier models and other experiments; not blind. LVD A seed17 participated in budget development; 800 selected after development.',
 'dino_training_config':str(DINO.relative_to(ROOT)),'dino_training_config_sha256':sha(DINO),'matrix_inventory':str(INV.relative_to(ROOT)),'matrix_inventory_sha256':sha(INV),'original_protocol':str(ORIG.relative_to(ROOT)),'original_protocol_sha256':sha(ORIG),
 'original_evaluator_snapshot':str(OLD_SOURCE.relative_to(ROOT)),'original_evaluator_sha256':sha(OLD_SOURCE),'current_evaluator_difference':'sole line extends explicit preprocessing validation to segformer; old snapshot read_tile and prepare_tile_input identical. DINO head uses checkpoint head field rather than generic config/model fields; adapter loads strictly.',
 'manifest':str(split.relative_to(ROOT)),'manifest_sha256':sha(split),'test_rows':149,'test_names_sha256':hashlib.sha256('\n'.join(r['filename'] for r in rows).encode()).hexdigest(),'target_data_dir':str(RAW.relative_to(ROOT)),
 'variants':variants,'runs':runs,'inference':{'threshold':0.5,'tile_size':512,'grid_step':256,'mode':'eval/no_grad','preprocess':'uint8 RGB /255; per-snapshot normalization inside model; no resize','head':'Conv2d 1024->1, upsample bilinear align_corners=False'},
 'mosaic':orig['mosaic'],'valid_policy':orig['valid_policy'],'boundary_tolerance_pixels':orig['boundary_tolerance_pixels'],'boundary':orig['boundary'],'block_side_pixels':orig['block_side_pixels'],
 'bootstrap_replicates':orig['bootstrap_replicates'],'bootstrap_seed':orig['bootstrap_seed'],'bootstrap':orig['bootstrap'],'effect_contrasts':{**orig['effect_contrasts'],'same_site_A_minus_B':{'A':1.0,'B':-1.0,'C':0.0,'D':0.0}},'effect_definition':orig['effect_definition'],
 'original_blocks':str(OLD_BLOCKS.relative_to(ROOT)),'original_blocks_sha256':sha(OLD_BLOCKS),'source_sha256':{p:sha(ROOT/p) for p in FILES},'selfcheck_sha256':sha(CHECK/'synthetic_checks.json'),
 'resource_preflight':{'mosaic_dimensions':[h,w],'mosaic_pixels':h*w,'mosaic_core_arrays_bytes':h*w*(8+4+1),'additional_probability_float64_bytes':h*w*8,'ram_budget_with_model_and_boundary_bytes':ram_need,'cgroup_memory_available_bytes':memavail,'gpu_free_bytes':free_gpu,'gpu_total_bytes':total_gpu,'gpu_budget_bytes':gpu_need,'disk_available_bytes':disk,'disk_required_with_reserve_bytes':disk_need,'disk_plan':'one in-memory mosaic, per-model compressed block counts and JSON; no full probability cache; 2 GiB free reserve plus 128 MiB output allowance'},
 'failure_policy':'per-model atomic access marker, attempt records, completed checkpoints never repeated; interrupted/failed model may resume as a documented new attempt; no tuning or changes based on scores'}
 with PROTO.open('x') as f:json.dump(protocol,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
 digest=sha(PROTO)
 with PROTO.with_suffix('.sha256').open('x') as f:f.write(digest+'  '+PROTO.name+'\n')
 print('FROZEN_BEFORE_TEST',digest,'created_utc',protocol['created_utc'],'resource',json.dumps(protocol['resource_preflight']),flush=True)

def load_protocol():
 expected=PROTO.with_suffix('.sha256').read_text().split()[0]
 if sha(PROTO)!=expected:raise ValueError('protocol hash mismatch')
 p=json.loads(PROTO.read_text())
 if p['status']!='frozen_before_test_access' or p['source_sha256']!={n:sha(ROOT/n) for n in FILES} or sha(OLD_SOURCE)!=p['original_evaluator_sha256'] or sha(OLD_BLOCKS)!=p['original_blocks_sha256'] or sha(DINO)!=p['dino_training_config_sha256']:raise ValueError('frozen implementation or input changed')
 return p,expected

def raw_guard(allow):
 import rasterio
 old=rasterio.open
 def guarded(path,*args,**kwargs):
  x=str(Path(path).resolve())
  if x not in allow:raise PermissionError('Blocked raster '+x)
  return old(path,*args,**kwargs)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  path=Path(args[0]).resolve()
  if (ROOT/'data/raw').resolve() in path.parents and str(path) not in allow:raise PermissionError('Blocked raw '+str(path))
 sys.addaudithook(audit)

def run():
 p,phash=load_protocol();torch.set_num_threads(2);torch.set_num_interop_threads(1)
 if not torch.cuda.is_available():raise RuntimeError('CUDA required')
 v=os.statvfs(ROOT);free=v.f_frsize*v.f_bavail
 if free<2*1024**3+128*1024**2:raise RuntimeError('Disk safety reserve not available')
 OUT.mkdir(exist_ok=True);manifest,rows=testrows()
 if sha(manifest)!=p['manifest_sha256'] or hashlib.sha256('\n'.join(r['filename'] for r in rows).encode()).hexdigest()!=p['test_names_sha256']:raise ValueError('manifest changed')
 allowed={str((RAW/k/r['filename']).resolve()) for r in rows for k in ('img','mask')};raw_guard(allowed)
 inputs=OUT/'target_tile_hashes.json'
 if inputs.exists():
  data=json.loads(inputs.read_text());hashes=data['tiles']
  if data['protocol_sha256']!=phash or set(hashes)!={r['filename'] for r in rows}:raise ValueError('target hash inventory mismatch')
 else:
  # This is the first test-data read, after the protocol is frozen and hash verified.
  start=OUT/'target_hash_access_started.json'
  if not start.exists():
   with start.open('x') as f:json.dump({'started_utc':now(),'protocol_sha256':phash},f)
  hashes={}
  for r in rows:
   name=r['filename'];hashes[name]={'img_sha256':sha(RAW/'img'/name),'mask_sha256':sha(RAW/'mask'/name)}
  atomic(inputs,{'protocol_sha256':phash,'started_record':str(start.relative_to(ROOT)),'completed_utc':now(),'tiles':hashes})
 for r in rows:
  name=r['filename'];r.update(source='Moxitaidi_UAV_0.6m',img_path=str(RAW/'img'/name),mask_path=str(RAW/'mask'/name),**hashes[name])
 # Reuse the frozen encoder only within each variant; checkpoints are loaded individually.
 snapshot=load_snapshot();old=np.load(OLD_BLOCKS,allow_pickle=False);oldids=old['block_ids'];oldcounts=old['counts'][0];old.close()
 top=min(int(r['grid_row']) for r in rows)*256;left=min(int(r['grid_col']) for r in rows)*256;h,w=p['resource_preflight']['mosaic_dimensions']
 for variant in p['variants']:
  todo=[]
  for r in [x for x in p['runs'] if x['variant']==variant]:
   dest=OUT/r['id'];result=dest/'result.json'
   if result.exists():
    z=json.loads(result.read_text())
    if z['status']!='completed' or z['protocol_sha256']!=phash or z['checkpoint_sha256']!=r['checkpoint_sha256'] or sha(dest/z['counts_file'])!=z['counts_sha256']:raise ValueError('completed model evidence mismatch '+r['id'])
    print('SKIP_VERIFIED',r['id'],flush=True)
   else:todo.append(r)
  if not todo:continue
  q=p['variants'][variant];snap=ROOT/q['snapshot']
  for n,digest in q['sha256'].items():
   if sha(snap/n)!=digest:raise ValueError('encoder snapshot changed')
  model=build_local_dinov3(snap).cuda().eval()
  if model.mean.flatten().tolist()!=torch.tensor(q['mean']).tolist() or model.std.flatten().tolist()!=torch.tensor(q['std']).tolist():raise ValueError('encoder normalization mismatch')
  if model.encoder.training or any(x.requires_grad for x in model.encoder.parameters()):raise RuntimeError('encoder not frozen eval')
  for run in todo:
   dest=OUT/run['id'];dest.mkdir(exist_ok=True)
   attempts=sorted(dest.glob('attempt_*.json'));number=len(attempts)+1;attempt=dest/f'attempt_{number:02d}.json'
   with attempt.open('x') as f:json.dump({'status':'started','started_utc':now(),'protocol_sha256':phash,'checkpoint_sha256':run['checkpoint_sha256'],'resume_note':'new attempt only when completed result absent','target_inventory_sha256':sha(inputs)},f,indent=2)
   start=time.monotonic()
   try:
    cp=ROOT/run['checkpoint']
    if sha(cp)!=run['checkpoint_sha256']:raise ValueError('head changed')
    state=torch.load(cp,map_location='cpu',weights_only=False,mmap=True)
    if state['successful_updates']!=800 or state['encoder_state_sha256']!=run['encoder_state_sha256']:raise ValueError('head metadata mismatch')
    model.head.load_state_dict(state['head'],strict=True);del state
    mosaic=ProbabilityMosaic(h,w)
    with torch.inference_mode():
     for row in rows:
      image,label,valid=snapshot.read_tile(row,ROOT,512)
      inp=snapshot.prepare_tile_input(image,'RGB uint8 / 255','cuda:0');logits=model(inp)
      if logits.shape!=(1,1,512,512) or not bool(torch.isfinite(logits).all()):raise ValueError('invalid logits')
      mosaic.add(torch.sigmoid(logits)[0,0].cpu().numpy(),label,valid,int(row['grid_row'])*256-top,int(row['grid_col'])*256-left)
    prob,truth,valid=mosaic.result();pred=prob>=p['inference']['threshold']
    ids,counts=block_counts(pred,truth,valid,top,left,side=p['block_side_pixels']);ids=np.concatenate([np.zeros((len(ids),1),dtype=np.int64),ids],axis=1)
    if not np.array_equal(ids,oldids) or not np.array_equal(counts[:,0]+counts[:,2],oldcounts[:,0]+oldcounts[:,2]) or not np.array_equal(counts[:,1]+counts[:,3],oldcounts[:,1]+oldcounts[:,3]):raise ValueError('original block identity, truth or valid support mismatch')
    boundary=boundary_counts(pred,truth,valid,tolerance=p['boundary_tolerance_pixels']);total=counts.sum(axis=0)
    outfile=f'blocks_attempt_{number:02d}.npz';tmp=dest/(outfile+'.tmp')
    with tmp.open('xb') as f:np.savez_compressed(f,block_ids=ids,counts=counts);f.flush();os.fsync(f.fileno())
    os.replace(tmp,dest/outfile)
    row={'status':'completed','id':run['id'],'variant':variant,'unit':run['unit'],'seed':run['seed'],'checkpoint':run['checkpoint'],'checkpoint_sha256':run['checkpoint_sha256'],'protocol_sha256':phash,'attempt':number,
         'confusion':dict(zip(['tp','fp','fn','tn'],map(int,total))),'metrics':snapshot.clean(metrics(total)),'boundary_counts':boundary,'boundary_metrics':boundary_metrics(boundary),
         'unique_valid_pixels':int(valid.sum()),'valid_tile_contributions':int(mosaic.count.sum(dtype=np.uint64)),'counts_file':outfile,'counts_sha256':sha(dest/outfile),'started_attempt':str(attempt.relative_to(ROOT)),
         'target_inventory_sha256':sha(inputs),'started_recorded':True,'completed_utc':now(),'elapsed_seconds':time.monotonic()-start}
    atomic(dest/'result.json',row);atomic(dest/f'attempt_{number:02d}_completed.json',{'status':'completed','result_sha256':sha(dest/'result.json'),'completed_utc':now()})
    print('COMPLETED',run['id'],'IoU',row['metrics']['iou'],'seconds',round(row['elapsed_seconds'],1),flush=True)
    del mosaic,prob,truth,valid,pred,counts
   except BaseException as e:
    atomic(dest/f'attempt_{number:02d}_failure.json',{'status':'failed','failed_utc':now(),'error':repr(e),'traceback':traceback.format_exc(),'completed_result_exists':(dest/'result.json').exists()})
    raise
  del model;torch.cuda.empty_cache()
 print('INFERENCE_COMPLETE',flush=True)

def summarize():
 p,phash=load_protocol();result_path=OUT/'summary.json'
 if result_path.exists():raise FileExistsError('Do not overwrite summary')
 results=[];arrays=[];ids0=None
 for run in p['runs']:
  path=OUT/run['id'];x=json.loads((path/'result.json').read_text())
  if x['status']!='completed' or x['protocol_sha256']!=phash or x['checkpoint_sha256']!=run['checkpoint_sha256'] or sha(path/x['counts_file'])!=x['counts_sha256']:raise ValueError('invalid completed run')
  with np.load(path/x['counts_file'],allow_pickle=False) as z:ids=z['block_ids'].copy();counts=z['counts'].copy()
  if ids0 is None:ids0=ids
  if not np.array_equal(ids,ids0):raise ValueError('blocks differ')
  results.append(x);arrays.append(counts)
 stacked=np.stack(arrays);summaries={};contrasts={}
 for variant in p['variants']:
  ix=[i for i,r in enumerate(p['runs']) if r['variant']==variant];c=stacked[ix];rr=[results[i] for i in ix]
  configs={}
  for unit in 'ABCD':
   j=[i for i,r in enumerate(rr) if r['unit']==unit]
   ss={}
   for metric in (*METRICS,'boundary_f1'):
    a=[rr[i]['boundary_metrics' if metric=='boundary_f1' else 'metrics'][metric] for i in j]
    ss[metric]={'mean':float(np.mean(a)) if all(x is not None for x in a) else None,'sample_sd':float(np.std(a,ddof=1)) if all(x is not None for x in a) else None}
   configs[unit]={'seed_summary':ss,'spatial_bootstrap':bootstrap(c[j],replicates=p['bootstrap_replicates'],seed=p['bootstrap_seed'])}
  weights={k:[coef[r['unit']]/3 for r in rr] for k,coef in p['effect_contrasts'].items()}
  effects=bootstrap(c,replicates=p['bootstrap_replicates'],seed=p['bootstrap_seed'],contrasts=weights)['paired_iou_contrasts']
  summaries[variant]={'units':configs,'paired_effects':effects}
 outfile=OUT/'all_spatial_block_counts.npz'
 with outfile.open('xb') as f:np.savez_compressed(f,block_ids=ids0,counts=stacked,run_ids=np.asarray([r['id'] for r in p['runs']]));f.flush();os.fsync(f.fileno())
 result={'status':'completed','protocol':str(PROTO.relative_to(ROOT)),'protocol_sha256':phash,'runs':results,'variants':summaries,'spatial_block_count':len(ids0),'all_spatial_block_counts_sha256':sha(outfile),
         'bootstrap':{'replicates':p['bootstrap_replicates'],'seed':p['bootstrap_seed'],'scope':'conditional on fixed models and this target region, not across-event uncertainty'},'prior_access':p['history']}
 atomic(result_path,result);print('SUMMARY_COMPLETE',len(results),'models',flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['selfcheck','freeze','run','summarize']);a=parser.parse_args()
 try:{'selfcheck':selfcheck,'freeze':freeze,'run':run,'summarize':summarize}[a.action]()
 except Exception:traceback.print_exc();raise
