"""Run a frozen E2 unit's seeds sequentially, after the GPU is idle."""
import csv, json, os, shutil, statistics, subprocess, sys, time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from src.data_audit.e2_common import sha
CONFIG=ROOT/'configs/protocols/current/e2_n237_deeplab_formal_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
WEIGHT=ROOT/'weights/resnet50/resnet50-0676ba61.pth'
EXPECTED_WEIGHT='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a'
EXPECTED_MANIFESTS={'B':'3dc08579b0fca2a28a8046978d46fdf7b38a4b664f315f2cbd4e5c2d3450c93b',
                    'C':'15c81c29843fc764e92d917860d4b5f3cb94bfe17354f6e897921b909bb87dc1',
                    'D':'2bc7a2f866a8b7239bfc2f2710f11fa39a4c99c1035009ad9a98f432d01eedf7'}
PYTHON=ROOT/'.venv/torch-gpu/bin/python'

def write(path, obj):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
    tmp.replace(path)

def gpu():
    s=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
    if len(s)!=1:raise RuntimeError('Expected exactly one GPU')
    mem,util=map(int,s[0].split(','))
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
    return {'memory_mib':mem,'gpu_utilization_percent':util,'compute_processes':processes}

def wait_idle(status, output):
    good=0; last_log=0
    while good<3:
        state=gpu();status['gpu_observation']=state
        if state['memory_mib']<512 and state['gpu_utilization_percent']<10 and not state['compute_processes']:good+=1
        else:good=0
        status['status']='waiting_for_idle_gpu';write(output/'status.json',status)
        if time.monotonic()-last_log>=60:
            print('WAITING_FOR_IDLE_GPU',json.dumps(state),flush=True);last_log=time.monotonic()
        if good<3:time.sleep(5)

def run(cmd, log):
    with log.open('x') as f:
        print('command:',json.dumps([str(x) for x in cmd]),file=f,flush=True)
        subprocess.run([str(x) for x in cmd],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True,
                       env={**os.environ,'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2','PYTHONUNBUFFERED':'1'})

def main(output, unit):
    expected_manifest=EXPECTED_MANIFESTS[unit]
    output=Path(output).resolve()
    if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
    status={'status':'preflight','scope':f'{unit}237 training only; no target validation or test access',
            'created_utc':datetime.now(timezone.utc).isoformat(),'runs':{}}
    write(output/'status.json',status)
    try:
        cfg=json.loads(CONFIG.read_text());registry=json.loads(REGISTRY.read_text())
        if sha(CONFIG)!='0655369039533cdc14da04b2ce1cd51fcb32c9dfb31d835d8f582dfe44b47fb4':raise ValueError('Formal config changed')
        if sha(REGISTRY)!=cfg['data_registry_sha256'] or registry['status']!='adopted_data_manifests':raise ValueError('Registry mismatch')
        manifest=ROOT/registry['units'][unit]['path']
        if sha(manifest)!=expected_manifest or registry['units'][unit]['sha256']!=expected_manifest:raise ValueError('Manifest mismatch')
        with manifest.open(newline='',encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
        counts=Counter(r['component'] for r in rows) if unit=='B' else Counter(r['source'] for r in rows)
        if len(rows)!=237 or any(r['unit']!=unit for r in rows):raise ValueError('Unit membership mismatch')
        if unit=='B' and (counts!=Counter({'154':234,'156':3}) or any(r['filename']=='Moxitaidi_Satellite100.tif' for r in rows)):raise ValueError('B component quota mismatch')
        if unit=='C' and counts!=Counter({'Jiuzhai_UAV_0.5m':119,'Longxi_UAV':118}):raise ValueError('C source quota mismatch')
        if unit=='D' and counts!=Counter({'Mengdong':48,'Hokkaido':48,'Palu':47,'Lombok':47,'Longxi_SAT':47}):raise ValueError('D source quota mismatch')
        if len({(r['source'],r['filename']) for r in rows})!=237:raise ValueError('Duplicate unit samples')
        if sha(WEIGHT)!=EXPECTED_WEIGHT:raise ValueError('Pretrained weight mismatch')
        if (cfg['training_seeds'],cfg['sampling_seed'],cfg['max_updates'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'],cfg['learning_rate'],cfg['early_stopping'],cfg['checkpoint_selection'])!=([17,42,123],17,400,8,1,False,0.0001,False,'last'):raise ValueError('Formal settings mismatch')
        prior=json.loads((ROOT/'experiments/uav_AN237_deeplab_fixed400_a0dildy8/status.json').read_text())
        if prior['status']!='completed' or not prior['preflight']['shared_settings_match'] or any(prior['runs'][str(s)]['status'] not in ('completed','reused') for s in (17,42,123)):raise ValueError('A_N formal records incomplete')
        if prior['preflight']['weights_sha256']!=EXPECTED_WEIGHT:raise ValueError('A_N used different pretrained weights')
        bstatus=json.loads((ROOT/'experiments/uav_B237_deeplab_fixed400_uRdxKNwz/status.json').read_text())
        if bstatus['status']!='completed' or any(bstatus['runs'][str(s)]['status']!='completed' for s in (17,42,123)):raise ValueError('B formal runs incomplete')
        for seed in (17,42,123):
            br=json.loads((ROOT/f'experiments/uav_B237_deeplab_fixed400_uRdxKNwz/seed{seed}/training/run.json').read_text())
            if (br['status'],br['successful_updates'],br['training_seed'],br['resume'])!=('completed',400,seed,None) or br['identity']['config_sha256']!=sha(CONFIG) or br['identity']['weights_sha256']!=EXPECTED_WEIGHT:raise ValueError('B formal settings mismatch')
            for name,digest in br['identity']['source_sha256'].items():
                if sha(ROOT/name)!=digest:raise ValueError('B training source differs: '+name)
        if unit=='D':
            cs=json.loads((ROOT/'experiments/uav_C237_deeplab_fixed400_KWGLx12u/status.json').read_text())
            if cs['status']!='completed' or any(cs['runs'][str(s)]['status']!='completed' for s in (17,42,123)):raise ValueError('C formal runs incomplete')
            for seed in (17,42,123):
                cr=json.loads((ROOT/f'experiments/uav_C237_deeplab_fixed400_KWGLx12u/seed{seed}/training/run.json').read_text())
                if (cr['status'],cr['successful_updates'],cr['training_seed'],cr['resume'])!=('completed',400,seed,None) or cr['identity']['config_sha256']!=sha(CONFIG) or cr['identity']['weights_sha256']!=EXPECTED_WEIGHT:raise ValueError('C formal settings mismatch')
                for name,digest in cr['identity']['source_sha256'].items():
                    if sha(ROOT/name)!=digest:raise ValueError('C training source differs: '+name)
        for seed in (17,123):
            previous=json.loads((ROOT/f'experiments/uav_AN237_deeplab_fixed400_a0dildy8/seed{seed}/training/run.json').read_text())
            if (previous['successful_updates'],previous['training_seed'],previous['resume'])!=(400,seed,None) or previous['identity']['config_sha256']!=sha(CONFIG):raise ValueError('A_N run mismatch')
        for name,digest in prior['preflight']['source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('A_N source differs: '+name)
        free=shutil.disk_usage(output).free
        if free<2_000_000_000:raise RuntimeError('Insufficient disk space')
        files=list(prior['preflight']['source_sha256'])+['scripts/training/evaluate_bn237_training.py','scripts/training/run_bn237_formal_three_seed.py']
        hashes={}
        for name in files:
            path=ROOT/name;dest=output/'source_snapshot'/name;dest.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(path,dest);hashes[name]=sha(path)
        status['preflight']={'free_bytes':free,'unit':unit,'manifest':str(manifest),'manifest_sha256':expected_manifest,'source_or_component_counts':dict(counts),
              'weights_sha256':EXPECTED_WEIGHT,'config_sha256':sha(CONFIG),
              'sampling_seed':17,'training_seeds':[17,42,123], 'a_n_runs_verified':True,'source_sha256':hashes,
              'git_head':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()}
        write(output/'status.json',status)
        results={}
        for seed in (17,42,123):
            wait_idle(status,output)
            for name,digest in hashes.items():
                if sha(ROOT/name)!=digest:raise ValueError('Source/config changed: '+name)
            if sha(manifest)!=expected_manifest or sha(WEIGHT)!=EXPECTED_WEIGHT:raise ValueError('Manifest or weights changed')
            if shutil.disk_usage(output).free<1_000_000_000:raise RuntimeError('Insufficient disk for checkpoint')
            folder=output/f'seed{seed}';folder.mkdir()
            status['status']='running';status['runs'][str(seed)]={'status':'training'};write(output/'status.json',status)
            print('START seed',seed,flush=True)
            run([PYTHON,'-B',ROOT/'scripts/training/uav_fixed_updates.py','--config',CONFIG,'--unit',unit,'--seed',str(seed),
                 '--output-dir',folder/'training','--stop-after-updates','400','--checkpoint-every','100'],folder/'training.log')
            record=json.loads((folder/'training/run.json').read_text());checkpoint=folder/'training/last.pt'
            if (record['status'],record['successful_updates'],record['skipped_updates'],record['training_seed'],record['sampling_seed'],record['resume'])!=('completed',400,0,seed,17,None):raise ValueError('Unexpected training state')
            if record['identity']['manifest_sha256']!=expected_manifest or record['identity']['validation_manifest_sha256'] is not None:raise ValueError('Unexpected manifest or validation')
            if sha(checkpoint)!=record['checkpoint_sha256'] or record['weight_provenance']['sha256']!=EXPECTED_WEIGHT or not record['weight_provenance']['all_encoder_values_match']:raise ValueError('Weight/checkpoint verification failed')
            if list((folder/'training').glob('*.pt'))!=[checkpoint] or any('A_development_validation' in h for h in record['history']):raise ValueError('Unexpected checkpoint or validation')
            status['runs'][str(seed)].update(status='evaluating',successful_updates=400,checkpoint=str(checkpoint));write(output/'status.json',status)
            run([PYTHON,'-B',ROOT/'scripts/training/evaluate_bn237_training.py','--unit',unit,'--checkpoint',checkpoint,'--checkpoint-sha256',sha(checkpoint),
                 '--expected-updates','400','--output',folder/'train.json'],folder/'train.log')
            evaluation=json.loads((folder/'train.json').read_text())
            if evaluation['samples']!=237 or evaluation['augmentation']!='none':raise ValueError('Unexpected evaluation')
            results[str(seed)]={'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint),
                'train':{'loss':evaluation['evaluation']['loss'],**evaluation['evaluation']['confusion']['metrics']}}
            if unit=='D':
                if {k:v['samples'] for k,v in evaluation['by_source'].items()}!=dict(counts):raise ValueError('Source evaluation count mismatch')
                results[str(seed)]['by_source']={k:{'samples':v['samples'],'loss':v['evaluation']['loss'],**v['evaluation']['confusion']['metrics']} for k,v in evaluation['by_source'].items()}
            status['runs'][str(seed)].update(status='completed');write(output/'status.json',status)
            print('COMPLETED seed',seed,flush=True)
        aggregate={}
        for metric in ('loss','iou','f1','precision','recall'):
            vals=[results[str(s)]['train'][metric] for s in (17,42,123)]
            aggregate[metric]={'mean':statistics.mean(vals),'seed_sample_sd':statistics.stdev(vals),'values':vals}
        summary={'status':'completed','scope':status['scope'],'results':results,'train_seed_summary':aggregate,
             'limitation':f'{unit} training metrics measure fitting only; do not infer platform or regional gap.'}
        if unit=='D':
            summary['source_seed_summary']={}
            for source in sorted(counts):
                summary['source_seed_summary'][source]={'samples':counts[source]}
                for metric in ('loss','iou','f1','precision','recall'):
                    vals=[results[str(s)]['by_source'][source][metric] for s in (17,42,123)]
                    summary['source_seed_summary'][source][metric]={'mean':statistics.mean(vals),'seed_sample_sd':statistics.stdev(vals),'values':vals}
        write(output/'summary.json',summary)
        status.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',status)
        print('COMPLETED',flush=True)
    except BaseException as e:
        status.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat())
        write(output/'status.json',status);print('FAILED',status['error'],flush=True);raise

if __name__=='__main__':
    if len(sys.argv) not in (2,3) or (len(sys.argv)==3 and sys.argv[2] not in EXPECTED_MANIFESTS):raise SystemExit('Specify an empty output directory and optional unit B, C or D')
    main(sys.argv[1],sys.argv[2] if len(sys.argv)==3 else 'B')
