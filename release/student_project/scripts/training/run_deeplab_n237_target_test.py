"""Run the frozen DeepLab target protocol with independently resumable model outputs."""
import csv, fcntl, json, os, shutil, subprocess, sys, time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
from src.metrics.spatial_bootstrap_v1 import METRICS, bootstrap

PROTOCOL=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'
EXPECTED_PROTOCOL='61da248793e01ba8eab55a34198824bc5a627a80ee98950572b5e8b5e16f8a85'
HISTORICAL=ROOT/'experiments/results/dinov3_linear_A_v1_test_summary.json'
PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def write(path,value):
    tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def source_check(protocol):
    if sha(PROTOCOL)!=EXPECTED_PROTOCOL:raise ValueError('Frozen protocol hash changed')
    for name,digest in protocol['source_sha256'].items():
        path=(PROTOCOL.parent/name).resolve()
        if not path.is_file() or sha(path)!=digest:raise ValueError('Frozen evaluation code hash mismatch: '+str(path))
    for run in protocol['runs']:
        path=ROOT/run['checkpoint']
        if not path.is_file() or sha(path)!=run['checkpoint_sha256']:raise ValueError('Checkpoint mismatch: '+run['id'])

def check_gpu():
    value=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(value)!=1:raise RuntimeError('Expected one GPU')
    memory,util=map(int,value[0].split(','))
    procs=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
    return {'memory_mib':memory,'utilization_percent':util,'compute_processes':procs}

def wait_gpu(state,state_file):
    consecutive=0;last=0
    while consecutive<3:
        gpu=check_gpu()
        if gpu['memory_mib']<512 and gpu['utilization_percent']<10 and not gpu['compute_processes']:consecutive+=1
        else:consecutive=0
        state['status']='waiting_for_gpu';state['gpu_observation']=gpu;write(state_file,state)
        if time.monotonic()-last>=60:
            print('WAITING_FOR_GPU',json.dumps(gpu),flush=True);last=time.monotonic()
        if consecutive<3:time.sleep(5)
    return gpu

def prepare_manifest(protocol, output):
    split=(PROTOCOL.parent/protocol['manifest']).resolve()
    if sha(split)!=protocol['manifest_sha256']:raise ValueError('Frozen target split/grid hash mismatch')
    with split.open(newline='',encoding='utf-8-sig') as f:rows=[r for r in csv.DictReader(f) if r['split_v1']==protocol['test_split']]
    if len(rows)!=protocol['test_count'] or len({(r['component'],r['grid_row'],r['grid_col']) for r in rows})!=len(rows):raise ValueError('Target count or grid duplicate')
    historical=json.loads(HISTORICAL.read_text())['input_files']
    prior={r['filename']:r['sha256'] for r in historical}
    if len(prior)!=len(historical):raise ValueError('Duplicate historical content hashes')
    target=(PROTOCOL.parent/protocol['target_data_dir']).resolve();data=[]
    for row in rows:
        name=row['filename']
        if Path(name).name!=name or row['platform']!='UAV':raise ValueError('Invalid target path')
        image=target/'img'/name;mask=target/'mask'/name
        if not image.is_file() or not mask.is_file():raise FileNotFoundError(name)
        actual={'img':sha(image),'mask':sha(mask)}
        if name in prior and prior[name]!=actual:raise ValueError('Historical target image/mask hash mismatch: '+name)
        data.append({'source':'Moxitaidi_UAV_0.6m','component':row['component'],'grid_row':row['grid_row'],
                     'grid_col':row['grid_col'],'img_path':str(image),'mask_path':str(mask),
                     'img_sha256':actual['img'],'mask_sha256':actual['mask'],'filename':name})
    manifest=output/'target_manifest_verified.csv'
    if manifest.exists():
        with manifest.open(newline='',encoding='utf-8') as f:old=list(csv.DictReader(f))
        if old!=data:raise ValueError('Current target content or manifest changed on resume')
    else:
        temp=manifest.with_suffix('.csv.tmp')
        with temp.open('x',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
        temp.replace(manifest)
    return manifest,{'target_count':len(data),'grid_manifest_sha256':sha(split),'target_manifest_sha256':sha(manifest),
        'historical_hash_source':str(HISTORICAL),'historical_hash_source_sha256':sha(HISTORICAL),
        'historical_hashes_compared':sum(r['filename'] in prior for r in rows),'historical_hashes_absent':sum(r['filename'] not in prior for r in rows),
        'target_hash_policy':'historical SHA256 compared when present; current hash is baseline where absent'}

def derive(protocol,run,manifest):
    d=dict(protocol);d.pop('manifest_format',None);d.pop('effect_contrasts',None)
    d['scope']=protocol['scope']+'; one run as part of resumable execution'
    d['manifest']=str(manifest);d['manifest_sha256']=sha(manifest)
    d['source_sha256']={str((PROTOCOL.parent/k).resolve()):v for k,v in protocol['source_sha256'].items()}
    d['runs']=[run];d['parent_frozen_protocol']=str(PROTOCOL);d['parent_frozen_protocol_sha256']=EXPECTED_PROTOCOL
    return d

def complete_attempt(folder,run,manifest):
    if not folder.exists():return None
    for attempt in sorted(folder.glob('attempt_*')):
        result=attempt/'run.json'
        if not result.exists():continue
        record=json.loads(result.read_text())
        if record.get('status')=='failed':raise RuntimeError('Previous evaluation failed; inspect before resume: '+str(result))
        if record.get('status')!='completed':continue
        blocks=attempt/'spatial_block_counts.npz';params=folder/'protocol.json'
        if (record.get('protocol_sha256')!=sha(params) or record.get('manifest_sha256')!=sha(manifest) or
            len(record['runs'])!=1 or record['runs'][0]['checkpoint_sha256']!=run['checkpoint_sha256'] or
            not blocks.is_file() or record['spatial_block_counts_sha256']!=sha(blocks)):
            raise ValueError('Completed attempt integrity mismatch: '+str(result))
        return record,blocks,attempt
    return None

def calculate(protocol, output, records, arrays):
    ids=arrays[0]['ids']
    if any(not np.array_equal(a['ids'],ids) for a in arrays):raise ValueError('Spatial block identities differ between models')
    stacked=np.stack([a['counts'] for a in arrays]);runs=protocol['runs'];seedsets={u:{r['seed'] for r in runs if r['configuration']==u} for u in ('A','B','C','D')}
    if any(v!={17,42,123} for v in seedsets.values()):raise ValueError('Unexpected seed sets')
    all_contrasts={k:[coeff[r['configuration']]/3 for r in runs] for k,coeff in protocol['effect_contrasts'].items()}
    all_contrasts['same_site_A_minus_B']=[({'A':1.,'B':-1.,'C':0.,'D':0.}[r['configuration']])/3 for r in runs]
    shared=bootstrap(stacked,replicates=protocol['bootstrap_replicates'],seed=protocol['bootstrap_seed'],contrasts=all_contrasts)
    configurations={}
    for unit in ('A','B','C','D'):
        indices=[i for i,r in enumerate(runs) if r['configuration']==unit]
        summary={}
        for metric in (*METRICS,'boundary_f1'):
            values=[records[i]['boundary_metrics' if metric=='boundary_f1' else 'metrics'][metric] for i in indices]
            summary[metric]={'seed_mean':float(np.mean(values)) if all(x is not None for x in values) else None,
                'seed_sample_sd':float(np.std(values,ddof=1)) if all(x is not None for x in values) else None}
        configurations[unit]={'run_ids':[runs[i]['id'] for i in indices],'seed_summary':summary,
            'spatial_bootstrap':bootstrap(stacked[indices],replicates=protocol['bootstrap_replicates'],seed=protocol['bootstrap_seed'])}
    npz=output/'all_spatial_block_counts.npz';temp=output/'all_spatial_block_counts.tmp.npz'
    np.savez_compressed(temp,block_ids=ids,counts=stacked,run_ids=np.asarray([r['id'] for r in runs]));temp.replace(npz)
    return {'status':'completed','protocol':str(PROTOCOL),'protocol_sha256':EXPECTED_PROTOCOL,'target_manifest_sha256':sha(output/'target_manifest_verified.csv'),
       'runs':records,'configurations':configurations,'paired_iou_effects_percentage_points':shared['paired_iou_contrasts'],
       'spatial_block_count':len(ids),'all_spatial_block_counts_sha256':sha(npz),
       'bootstrap':{'replicates':protocol['bootstrap_replicates'],'seed':protocol['bootstrap_seed'],'draws':'same component grid blocks and draws for all models',
                    'interval':'95% percentile; conditional on fixed models and this target test region'},
       'limitations':['Spatial intervals do not guarantee generalization to other regions.','Seed variation is separate from spatial uncertainty.','A_N seed 42 participated in A-domain development.']}

def main(output):
    output=Path(output).resolve();output.mkdir(parents=True,exist_ok=True)
    lock=(output/'queue.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another evaluation queue already holds the output lock')
    state_file=output/'status.json';state=json.loads(state_file.read_text()) if state_file.exists() else {'status':'preflight','runs':{},'created_utc':datetime.now(timezone.utc).isoformat()}
    if state.get('status')=='completed':raise ValueError('Already complete; do not rerun')
    state.update(status='preflight',error=None);write(state_file,state)
    try:
        if not PROTOCOL.is_file() or sha(PROTOCOL)!=EXPECTED_PROTOCOL:raise ValueError('Frozen protocol hash mismatch')
        protocol=json.loads(PROTOCOL.read_text());source_check(protocol)
        if len(protocol['runs'])!=12 or len({r['id'] for r in protocol['runs']})!=12:raise ValueError('Unexpected number of runs')
        if shutil.disk_usage(output).free<1_000_000_000:raise RuntimeError('Insufficient disk space')
        manifest,preflight=prepare_manifest(protocol,output)
        state.update(status='running',preflight=preflight,protocol_sha256=EXPECTED_PROTOCOL,started_utc=datetime.now(timezone.utc).isoformat());write(state_file,state)
        records=[];arrays=[]
        for run in protocol['runs']:
            folder=output/'models'/run['id'];folder.mkdir(parents=True,exist_ok=True)
            derived=derive(protocol,run,manifest);param=folder/'protocol.json'
            if param.exists():
                if json.loads(param.read_text())!=derived:raise ValueError('Derived protocol mismatch: '+run['id'])
            else:write(param,derived)
            completed=complete_attempt(folder,run,manifest)
            if completed is None:
                source_check(protocol);gpu=wait_gpu(state,state_file)
                attempt=folder/f"attempt_{1+max([int(p.name.split('_')[-1]) for p in folder.glob('attempt_*') if p.name.split('_')[-1].isdigit()] or [0])}"
                state['status']='running';state['runs'][run['id']]={'status':'running','attempt':str(attempt),'gpu_before':gpu};write(state_file,state)
                log=folder/(attempt.name+'.log');print('START',run['id'],flush=True)
                with log.open('x') as stream:
                    cmd=[str(PYTHON),'-B',str(ROOT/'scripts/training/evaluate_checkpoints.py'),'--protocol',str(param),'--protocol-sha256',sha(param),
                         '--checkpoint',run['id']+'='+str(ROOT/run['checkpoint']),'--output-dir',str(attempt),'--device','cuda:0']
                    print('command:',json.dumps(cmd),file=stream,flush=True)
                    subprocess.run(cmd,cwd=ROOT,stdout=stream,stderr=subprocess.STDOUT,check=True,
                        env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})
                completed=complete_attempt(folder,run,manifest)
                if completed is None:raise ValueError('Evaluation subprocess did not complete: '+run['id'])
            record,blocks,attempt=completed
            with np.load(blocks,allow_pickle=False) as data:
                if list(data['run_ids'])!=[run['id']]:raise ValueError('Block count run ID mismatch')
                arrays.append({'ids':data['block_ids'].copy(),'counts':data['counts'][0].copy()})
            records.append(record['runs'][0]);state['runs'][run['id']]={'status':'completed','attempt':str(attempt),'blocks_sha256':sha(blocks)}
            write(state_file,state);print('COMPLETED',run['id'],flush=True)
        summary=calculate(protocol,output,records,arrays);write(output/'summary.json',summary)
        state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(state_file,state);print('ALL_COMPLETED',flush=True)
    except BaseException as e:
        state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(state_file,state)
        print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('Specify output directory')
    main(sys.argv[1])
