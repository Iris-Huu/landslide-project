"""DACS-matched source-only and basic-EMA controls; guarded and resumable."""
import argparse, csv, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader
from src.data.e3_training_v1 import ROOT
from src.data.geometric_augmentation import BASIC_GEOMETRY, sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import SelfTrainingEngine, initialize_student_from_d
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE, SPLIT, SPLIT_SHA, bn_snapshot, bn_ok
from scripts.training.run_e3_dacs_development_v1 import setup, install_guard, datasets, new_cursor, next_batch, gpu, write, RAW
from src.data_audit.e2_common import sha

DACS=ROOT/'experiments/e3_dacs_mechanism_development_v1'
OLD=ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json'
OUT=ROOT/'experiments/e3_dacs_matched_controls_v1'
CHECK=ROOT/'experiments/e3_dacs_matched_controls_checks_v1'
CONFIG_DIR=ROOT/'configs/protocols/current'
CODE=['scripts/training/run_e3_matched_controls_v1.py','scripts/training/run_e3_dacs_development_v1.py','src/training/e3_ema_self_training.py','src/training/segmentation_steps.py','src/data/e3_training_v1.py','src/data/e3_m2_histogram.py','src/data/geometric_augmentation.py']

def conf(method):
    frozen=json.loads((DACS/'frozen_config.json').read_text()); engine=dict(frozen['engine'])
    engine['mode']='source_only' if method=='source' else 'self_training'
    return {'method':method,'engine':engine,'dacs_frozen_sha256':sha(DACS/'frozen_config.json'),
      'initial_models':json.loads(OLD.read_text())['initial_D'],'seeds':[17,42,123], 'updates':400,
      'common':{'batch_source':8,'batch_target':8 if method=='ema' else 0,'optimizer':'Adam','lr':0.0001,'precision':'FP32','source_loss':'masked BCE + batch pooled Dice','bn':'student BN frozen, affine trainable','source_sampling_seed':'seed','source_geometry_seed':'seed','target_sampling_seed':'100*seed+1','target_geometry_seed':'100*seed+2','determinism':frozen['runtime'],'validation':'71 frozen validation tiles, once after 400 successful updates, final student, threshold 0.5'},
      'method_difference':('No target imagery or target loss; teacher maintained but not used for source-only predictions.' if method=='source' else 'Basic EMA: teacher decay fixed 0.99 from first successful step; target confidence >=0.95 mask, BCE+Dice on retained target pixels, target weight 1; no DACS class mixing, strong color/blur, uniform confidence weighting or adaptive EMA decay.'),
      'save_policy':'complete state at 200 and 400; same last.pt atomically replaced, plus one temporary file during replacement',
      'source_code_hashes':{p:sha(ROOT/p) for p in CODE}}

def path_for(method):return CONFIG_DIR/f'e3_dacs_matched_{method}_v1.json'

def create_configs():
    for m in ['source','ema']:
        p=path_for(m)
        with p.open('x') as f:json.dump(conf(m),f,indent=2,ensure_ascii=False);f.write('\n')
    print('CONFIGS_CREATED',flush=True)

def validate():
    frozen=json.loads((DACS/'frozen_config.json').read_text()); assert frozen['updates']==400 and frozen['batch']==8 and frozen['lr']==1e-4
    for p,h in frozen['code_hashes'].items():
        if sha(ROOT/p)!=h:raise ValueError('DACS source changed '+p)
    for m in ['source','ema']:
        c=json.loads(path_for(m).read_text())
        if c!=conf(m):raise ValueError('control config mismatch '+m)
        assert c['common']['determinism']==frozen['runtime']
        assert c['engine']['freeze_student_batchnorm'] and c['engine']['ema_decay']==.99
    CHECK.mkdir(exist_ok=False)
    setup(); phase,counts,_,target,_,_=install_guard()
    for path in [RAW/'mask'/target.rows[0]['filename'], RAW/'img'/next(r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'),ROOT/'data/raw/GDCLD/no_access_probe.tif']:
        try:rasterio.open(path)
        except PermissionError:pass
        else:raise RuntimeError('access guard failed')
    # Reconstruct the expected source permutations/geometry without reading image data.
    traces={}
    for seed in [17,42,123]:
        rng=np.random.default_rng(seed);order=rng.permutation(237).tolist();pos=0;epoch=1;trace=[]
        for _ in range(3200):
            if pos==237:epoch+=1;pos=0;order=rng.permutation(237).tolist()
            i=order[pos];pos+=1;trace.append([epoch,i,*map(int,sample_geometry(seed,epoch,i))])
        digest=hashlib.sha256(json.dumps(trace,separators=(',',':')).encode()).hexdigest()
        d=json.loads((DACS/f'seed{seed}/summary.json').read_text())
        if digest!=d['source_trace_sha256']:raise ValueError('source sequence differs from DACS')
        traces[str(seed)]=digest
    # Exclusive creation used for configs and output directory; checkpoint resume requires run identity.
    marker=CHECK/'exclusive_probe'
    with marker.open('x') as f:f.write('exclusive')
    try:
        with marker.open('x'):pass
    except FileExistsError:pass
    else:raise RuntimeError('exclusive output guard failed')
    info={'status':'passed','source_traces':traces,'blocked_data_access_probes':counts['denied'],'source_config_sha256':sha(path_for('source')),'ema_config_sha256':sha(path_for('ema')),'gpu':torch.cuda.get_device_name(0),'torch':torch.__version__,'no_rasters_opened':True,'output_exclusive_probe':True,'previous_dacs_gpu_replay_check':str((ROOT/'experiments/e3_dacs_mechanism_checks_v1/result.json').relative_to(ROOT))}
    write(CHECK/'result.json',info);print('CHECK_PASSED',json.dumps(info),flush=True)

def freeze():
    check=json.loads((CHECK/'result.json').read_text())
    if check['status']!='passed' or check['source_config_sha256']!=sha(path_for('source')) or check['ema_config_sha256']!=sha(path_for('ema')):raise ValueError('check mismatch')
    OUT.mkdir(exist_ok=False)
    c={'status':'frozen_before_training','configs':{m:{'path':str(path_for(m).relative_to(ROOT)),'sha256':sha(path_for(m))} for m in ['source','ema']},'check_sha256':sha(CHECK/'result.json'),'code_hashes':{p:sha(ROOT/p) for p in CODE},'methods':['source','ema'],'seeds':[17,42,123],
       'dacs_config_sha256':sha(DACS/'frozen_config.json'),'no_reuse_reason':'old controls lacked the current DACS deterministic and TF32 setting evidence and included intermediate evaluation','storage_plan':'6 x approximately 408 MiB final complete state, one approximately 408 MiB atomic temporary file, plus 2 GiB reserve; 200 and 400 only'}
    write(OUT/'frozen_config.json',c); print('FROZEN',sha(OUT/'frozen_config.json'),flush=True)

def make(seed,method,cfg):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
    init=cfg['initial_models'][str(seed)];model,_=build_deeplabv3plus('resnet50')
    detail=initialize_student_from_d(model,ROOT/init['path'],init['sha256'],'DeepLabV3Plus')
    if detail['seed']!=seed:raise ValueError('wrong initial seed')
    model.cuda();opt=torch.optim.Adam(model.parameters(),lr=cfg['common']['lr'])
    engine=SelfTrainingEngine(model,opt,cfg['engine'])
    if engine.successful_updates or opt.state:raise RuntimeError('optimizer must be fresh')
    return model,engine,detail

def run():
    setup(); frozen=json.loads((OUT/'frozen_config.json').read_text());identity=sha(OUT/'frozen_config.json')
    if frozen['dacs_config_sha256']!=sha(DACS/'frozen_config.json') or frozen['code_hashes']!={p:sha(ROOT/p) for p in CODE}:raise ValueError('frozen code/input mismatch')
    for m in frozen['methods']:
        if sha(path_for(m))!=frozen['configs'][m]['sha256']:raise ValueError('control config changed')
    phase,counts,_,_,_,_=install_guard();pre=json.loads((ROOT/PROFILE).read_text())['preprocessing']
    for method in frozen['methods']:
      cfg=json.loads(path_for(method).read_text())
      for seed in frozen['seeds']:
        path=OUT/method/f'seed{seed}';path.mkdir(parents=True,exist_ok=True)
        if (path/'summary.json').exists():
            d=json.loads((path/'summary.json').read_text())
            if d['status']!='completed' or d['frozen_sha256']!=identity or sha(path/'last.pt')!=d['checkpoint_sha256']:raise ValueError('existing result mismatch')
            print('REUSE_VERIFIED',method,seed,flush=True);continue
        if (path/'validation_opened.json').exists():raise RuntimeError('Evaluation was opened; do not repeat or overwrite '+str(path))
        if any(path.iterdir()) and not (path/'last.pt').exists():raise FileExistsError('Unrecognized partial output '+str(path))
        access_before=dict(counts)
        source,target=datasets(seed);model,engine,initial=make(seed,method,cfg);bn=bn_snapshot(model)
        cursor,srng,trng=new_cursor(seed,source,target);cursor.update(target_trace=[],frozen_sha256=identity,seed=seed,method=method,teacher_updates=0)
        cp=path/'last.pt'
        if cp.exists():
            cursor=engine.restore(cp)
            if cursor['frozen_sha256']!=identity or cursor['seed']!=seed or cursor['method']!=method:raise ValueError('resume identity mismatch')
            srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng']
        t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
        while engine.successful_updates<400:
            sb,si=next_batch(source,'source',cursor,srng);tb=ti=None
            if method=='ema':tb,ti=next_batch(target,'target',cursor,trng)
            cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si])
            if ti is not None:cursor['target_trace'].extend([[e,i,*map(int,sample_geometry(100*seed+2,e,i))] for e,i in ti])
            r=engine.step(gpu(sb),gpu(tb) if tb is not None else None);cursor['window'].append(r)
            if r['optimizer_step_executed']:cursor['teacher_updates']+=1
            if not bn_ok(model,bn):raise RuntimeError('BN statistics changed')
            step=engine.successful_updates
            if step%50==0:
                rows=cursor['window'];pseudo=[x['pseudo_label_diagnostics'] for x in rows if x['pseudo_label_diagnostics'] is not None]
                rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in rows)/len(rows),'target_loss_mean':sum(x['target_loss'] for x in rows)/len(rows),
                     'target_valid':sum(x['valid_pixels'] for x in pseudo),'retained_positive':sum(x['retained_positive'] for x in pseudo),'retained_negative':sum(x['retained_negative'] for x in pseudo),'teacher_predicted_positive':sum(x['teacher_predicted_positive'] for x in pseudo)}
                cursor['history'].append(rec);cursor['window']=[];print('UPDATE',method,seed,json.dumps(rec),flush=True)
            if step in (200,400):
                cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,elapsed_seconds=cursor['elapsed_seconds']+time.monotonic()-t0)
                t0=time.monotonic();engine.save(cp,extra=cursor);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)});write(path/'history.json',cursor['history'])
        trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
        expected=json.loads((DACS/f'seed{seed}/summary.json').read_text())['source_trace_sha256']
        if trace!=expected:raise ValueError('source trace differs from DACS')
        if method=='source' and counts['target_train']!=access_before['target_train']:raise RuntimeError('Source-only read target images')
        marker=path/'validation_opened.json'
        with marker.open('x') as f:json.dump({'checkpoint_sha256':sha(cp),'seed':seed,'method':method,'frozen_sha256':identity},f)
        phase['eval']=True;val=FormalUAVDataset(SPLIT,RAW,'val',pre)
        if len(val)!=71:raise ValueError('wrong validation count')
        result=evaluate(model,DataLoader(val,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');phase['eval']=False
        target_hash=hashlib.sha256(json.dumps(cursor['target_trace'],separators=(',',':')).encode()).hexdigest() if method=='ema' else None
        record={'status':'completed','method':method,'seed':seed,'updates':400,'initial':initial,'evaluation':result,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace,'target_trace_sha256':target_hash,'teacher_updates':cursor['teacher_updates'],
                'history':cursor['history'],'training_elapsed_seconds':cursor['elapsed_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'access':{k:counts[k]-access_before[k] for k in counts},'frozen_sha256':identity}
        write(path/'summary.json',record);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':record['checkpoint_sha256']});print('DONE',method,seed,json.dumps(result['confusion']['metrics']),flush=True)
        del engine,model,source,target;torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','freeze','run']);a=p.parse_args()
    try:{'prepare':create_configs,'check':validate,'freeze':freeze,'run':run}[a.action]()
    except Exception:traceback.print_exc();raise
