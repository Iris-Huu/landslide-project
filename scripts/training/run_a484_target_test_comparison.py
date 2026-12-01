"""Evaluate A484 checkpoints under the bound protocol; pair with saved A_N counts."""
import fcntl,json,os,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import scripts.training.run_deeplab_n237_target_test as common
from src.data_audit.e2_common import sha
from src.metrics.spatial_bootstrap_v1 import METRICS,bootstrap
PARENT=ROOT/'experiments/uav_A484_formal_fixed400_kY6hnfcR'
BOUND=PARENT/'target_test_protocol_bound.json'
PRE=PARENT/'target_test_preregistered.json'
EXPECTED='d6fc77943cbe1e35e128da34ddccaee32669cd6b7aa9bb8002d9e668b1a63ff1'
OLD_PROTOCOL=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'
PRIOR=ROOT/'experiments/deeplab_n237_target_test_xYpsv4Wh'
PYTHON=ROOT/'.venv/torch-gpu/bin/python'
common.PROTOCOL=BOUND;common.EXPECTED_PROTOCOL=EXPECTED

def verify():
 if sha(BOUND)!=EXPECTED:raise ValueError('Bound protocol SHA mismatch')
 p=json.loads(BOUND.read_text());a=json.loads(PRE.read_text());old=json.loads(OLD_PROTOCOL.read_text())
 if sha(PRE)!=p['preregistration_sha256'] or sha(OLD_PROTOCOL)!=p['base_frozen_protocol_sha256']:raise ValueError('Preregistration or baseline protocol mismatch')
 for key in a:
  if key not in ('status','approved_for_evaluation','runs') and a[key]!=p[key]:raise ValueError('Bound rule differs from preregistration: '+key)
 if len(a['runs'])!=3 or len(p['runs'])!=3:raise ValueError('Expected three runs')
 for x,y in zip(a['runs'],p['runs']):
  if x['checkpoint_sha256'] is not None or {k:v for k,v in x.items() if k!='checkpoint_sha256'}!={k:v for k,v in y.items() if k!='checkpoint_sha256'}:raise ValueError('Changed preregistered checkpoint path/seed')
 for k in ('tile_size','grid_step','valid_policy','threshold','max_mosaic_pixels','boundary_tolerance_pixels','boundary','block_side_pixels','bootstrap_replicates','bootstrap_seed','inference','mosaic'):
  if p[k]!=old[k]:raise ValueError('A_N and A484 metric rules differ: '+k)
 if Path(p['manifest']).resolve()!=(OLD_PROTOCOL.parent/old['manifest']).resolve() or p['manifest_sha256']!=old['manifest_sha256'] or Path(p['target_data_dir']).resolve()!=(OLD_PROTOCOL.parent/old['target_data_dir']).resolve():raise ValueError('Test manifest or target imagery differ')
 oldsrc={str((OLD_PROTOCOL.parent/k).resolve()):v for k,v in old['source_sha256'].items()}
 if p['source_sha256']!=oldsrc:raise ValueError('Evaluation implementation differs')
 common.source_check(p)
 prior=json.loads((PRIOR/'summary.json').read_text())
 if prior['status']!='completed' or prior['protocol_sha256']!=sha(OLD_PROTOCOL) or prior['spatial_block_count']!=28 or prior['bootstrap']['replicates']!=10000 or prior['bootstrap']['seed']!=p['bootstrap_seed']:raise ValueError('Prior A_N result mismatch')
 if sha(PRIOR/'all_spatial_block_counts.npz')!=prior['all_spatial_block_counts_sha256']:raise ValueError('Prior block count hash mismatch')
 with np.load(PRIOR/'all_spatial_block_counts.npz',allow_pickle=False) as f:
  runids=list(f['run_ids']);indexes=[runids.index('A_'+str(s)) for s in (17,42,123)];counts=f['counts'][indexes].copy();ids=f['block_ids'].copy()
 return p,prior,counts,ids

def main(output):
 output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
 lock=(output/'queue.lock').open('a')
 try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 except BlockingIOError:raise RuntimeError('Another queue holds the output lock')
 state_file=output/'status.json';state=json.loads(state_file.read_text()) if state_file.exists() else {'status':'preflight','runs':{},'created_utc':datetime.now(timezone.utc).isoformat()}
 if state.get('status')=='completed':raise ValueError('Already complete; do not rerun')
 state.update(status='preflight',error=None);common.write(state_file,state)
 try:
  p,prior,oldcounts,blockids=verify()
  if shutil.disk_usage(output).free<1000000000:raise RuntimeError('Insufficient disk')
  manifest,preflight=common.prepare_manifest(p,output)
  if sha(manifest)!=prior['target_manifest_sha256'] or sha(PRIOR/'target_manifest_verified.csv')!=prior['target_manifest_sha256']:raise ValueError('A_N and A484 target image, mask or coordinate inputs differ')
  state.update(status='running',preflight=preflight,protocol_sha256=EXPECTED,prior_summary_sha256=sha(PRIOR/'summary.json'),prior_block_sha256=prior['all_spatial_block_counts_sha256']);common.write(state_file,state)
  records=[];newcounts=[]
  for run in p['runs']:
   folder=output/'models'/run['id'];folder.mkdir(parents=True,exist_ok=True);derived=common.derive(p,run,manifest);param=folder/'protocol.json'
   if param.exists():
    if json.loads(param.read_text())!=derived:raise ValueError('Derived protocol mismatch')
   else:common.write(param,derived)
   completed=common.complete_attempt(folder,run,manifest)
   if completed is None:
    common.source_check(p);gpu=common.wait_gpu(state,state_file)
    n=1+max([int(z.name.split('_')[-1]) for z in folder.glob('attempt_*') if z.name.split('_')[-1].isdigit()] or [0]);attempt=folder/f'attempt_{n}'
    state['status']='running';state['runs'][run['id']]={'status':'running','attempt':str(attempt),'gpu_before':gpu};common.write(state_file,state);print('START',run['id'],flush=True)
    with (folder/(attempt.name+'.log')).open('x') as stream:
     cmd=[str(PYTHON),'-B',str(ROOT/'scripts/training/evaluate_checkpoints.py'),'--protocol',str(param),'--protocol-sha256',sha(param),'--checkpoint',run['id']+'='+str(run['checkpoint']),'--output-dir',str(attempt),'--device','cuda:0']
     print('command:',json.dumps(cmd),file=stream,flush=True)
     subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})
    completed=common.complete_attempt(folder,run,manifest)
    if completed is None:raise ValueError('Incomplete evaluation: '+run['id'])
   result,blocks,attempt=completed
   with np.load(blocks,allow_pickle=False) as f:
    if list(f['run_ids'])!=[run['id']] or not np.array_equal(f['block_ids'],blockids):raise ValueError('Spatial block IDs mismatch')
    counts=f['counts'][0].copy()
   # Identical hashed source tiles, exact evaluator, identical block IDs and truth/valid counts.
   if not np.array_equal(counts[:,0]+counts[:,2],oldcounts[0,:,0]+oldcounts[0,:,2]) or not np.array_equal(counts[:,1]+counts[:,3],oldcounts[0,:,1]+oldcounts[0,:,3]):raise ValueError('Block truth/valid counts mismatch')
   records.append(result['runs'][0]);newcounts.append(counts);state['runs'][run['id']]={'status':'completed','attempt':str(attempt),'blocks_sha256':sha(blocks)};common.write(state_file,state);print('COMPLETED',run['id'],flush=True)
  new=np.stack(newcounts);combined=np.concatenate((new,oldcounts),axis=0);contrast={'A484_minus_AN237':[1/3]*3+[-1/3]*3}
  paired=bootstrap(combined,replicates=p['bootstrap_replicates'],seed=p['bootstrap_seed'],contrasts=contrast)
  spatial=bootstrap(new,replicates=p['bootstrap_replicates'],seed=p['bootstrap_seed'])
  stats={}
  for m in (*METRICS,'boundary_f1'):
   vals=[r['boundary_metrics' if m=='boundary_f1' else 'metrics'][m] for r in records]
   stats[m]={'seed_mean':float(np.mean(vals)) if all(x is not None for x in vals) else None,'seed_sample_sd':float(np.std(vals,ddof=1)) if all(x is not None for x in vals) else None}
  npz=output/'a484_and_an237_spatial_counts.npz';tmp=output/'a484_and_an237_spatial_counts.tmp.npz';np.savez_compressed(tmp,block_ids=blockids,counts=combined,run_ids=np.asarray([r['id'] for r in p['runs']]+['A_17','A_42','A_123']));tmp.replace(npz)
  summary={'status':'completed','protocol':str(BOUND),'protocol_sha256':EXPECTED,'preregistration_sha256':sha(PRE),'target_manifest_sha256':sha(manifest),
      'historical_hash_comparison':preflight,'prior_AN237_summary':str(PRIOR/'summary.json'),'prior_AN237_summary_sha256':sha(PRIOR/'summary.json'),
      'comparison_identity_checks':'Same frozen manifest, image/mask hashes, evaluator code, metric rules, block IDs, per-block truth and valid counts.',
      'a484_runs':records,'a484_seed_summary':stats,'a484_spatial_bootstrap':spatial,
      'an237_runs':[r for r in prior['runs'] if r['configuration']=='A'],'an237_configuration':prior['configurations']['A'],
      'paired_iou_difference_percentage_points':paired['paired_iou_contrasts']['A484_minus_AN237'],
      'block_count':len(blockids),'combined_counts_sha256':sha(npz),
      'limitations':['Fixed 400 updates result in different example exposure counts across sample sizes.','Spatial intervals are conditional on this region and fixed models, not cross-region generalization.','A_N seed42 participated in A-domain development.']}
  common.write(output/'summary.json',summary);state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());common.write(state_file,state);print('ALL_COMPLETED',flush=True)
 except BaseException as e:
  state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());common.write(state_file,state);print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
 if len(sys.argv)!=2:raise SystemExit('Specify output directory')
 main(sys.argv[1])
