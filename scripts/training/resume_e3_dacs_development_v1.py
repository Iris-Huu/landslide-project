"""Guarded, resumable DACS development; only predeclared D237/A484/71 val paths."""
import argparse, csv, hashlib, json, os, random, sys, time, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader, default_collate
from src.data.e3_training_v1 import ROOT, E3UnlabeledTargetDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY, sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import build_e3_data, initialize_student_from_d
from src.training.e3_dacs import DACSEngine
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE, SPLIT, SPLIT_SHA, bn_snapshot, bn_ok
from src.data_audit.e2_common import sha

CAND = ROOT/'configs/protocols/current/e3_dacs_mechanism_candidate_v1.json'
OLD = ROOT/'configs/protocols/current/e3_deeplab_four_methods_development_v1.json'
OUT = ROOT/'experiments/e3_dacs_mechanism_development_v1'
CHECK = ROOT/'experiments/e3_dacs_mechanism_checks_v1'
RAW = ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
CODE = ['src/training/e3_dacs.py','src/training/e3_classmix.py','src/training/e3_ema_self_training.py','src/training/segmentation_steps.py','src/data/e3_training_v1.py','src/data/e3_m2_histogram.py','src/data/geometric_augmentation.py','scripts/training/run_e3_dacs_development_v1.py']

def write(path, obj):
    p=Path(path); tmp=p.with_name(p.name+'.tmp')
    with tmp.open('w') as f: json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False); f.write('\n')
    os.replace(tmp,p)

def setup():
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8': raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8')
    if not torch.cuda.is_available(): raise RuntimeError('CUDA required')
    torch.set_num_threads(2); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True); torch.backends.cudnn.benchmark=False; torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False

def engine_config():
    cfg=json.loads((ROOT/'experiments/e3_deeplab_single_seed_development_v1/C/config.json').read_text())['engine']
    return cfg

def install_guard():
    if sha(SPLIT)!=SPLIT_SHA: raise ValueError('Split hash mismatch')
    target=E3UnlabeledTargetDataset(PROFILE,None,17)
    source,_=build_e3_data(PROFILE,BASIC_GEOMETRY,17,mode='source_only')
    trainpaths={str(p) for p,_ in target._allowed.values()}
    sourcepaths={str((ROOT/r[k]).resolve()) for r in source.base.data.rows for k in ('img_path','mask_path')}
    valnames=[r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val']
    if len(valnames)!=71: raise ValueError('wrong validation count')
    valpaths={str((RAW/k/n).resolve()) for n in valnames for k in ('img','mask')}
    phase={'eval':False}; counts={'target_train':0,'source':0,'validation':0,'denied':0}
    original=rasterio.open
    def guarded(path,*args,**kw):
        s=str(Path(path).resolve()); allowed=trainpaths|sourcepaths|(valpaths if phase['eval'] else set())
        if s not in allowed: counts['denied']+=1; raise PermissionError('Blocked raster '+s)
        counts['target_train' if s in trainpaths else 'source' if s in sourcepaths else 'validation']+=1
        return original(path,*args,**kw)
    rasterio.open=guarded
    def audit(event,args):
        if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)): return
        p=Path(args[0]).resolve();s=str(p)
        if (RAW.resolve() in p.parents and s not in trainpaths and not (phase['eval'] and s in valpaths)) or (ROOT/'data/raw/GDCLD').resolve() in p.parents:
            counts['denied']+=1; raise PermissionError('Blocked data path '+s)
    sys.addaudithook(audit)
    return phase,counts,source,target,trainpaths,valpaths

def datasets(seed):
    source,target=build_e3_data(PROFILE,BASIC_GEOMETRY,seed,mode='self_training')
    target.seed=100*seed+2
    return source,target

def make(seed):
    torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);random.seed(seed);np.random.seed(seed)
    c=json.loads(OLD.read_text())['initial_D'][str(seed)]
    model,_=build_deeplabv3plus('resnet50')
    init=initialize_student_from_d(model,ROOT/c['path'],c['sha256'],'DeepLabV3Plus')
    if init['seed']!=seed: raise ValueError('initial seed mismatch')
    model.cuda();opt=torch.optim.Adam(model.parameters(),lr=1e-4)
    eng=DACSEngine(model,opt,engine_config(),np.random.default_rng(100*seed+17))
    return model,eng,init

def gpu(b): return {k:v.cuda() if torch.is_tensor(v) else v for k,v in b.items() if k!='matching'}

def next_batch(ds,name,cursor,rng,n=8):
    pieces=[]; ids=[]
    for _ in range(n):
        if cursor[name+'_pos']==len(cursor[name+'_order']):
            cursor[name+'_epoch']+=1; cursor[name+'_pos']=0; cursor[name+'_order']=rng.permutation(len(ds)).tolist()
        epoch=cursor[name+'_epoch']; idx=cursor[name+'_order'][cursor[name+'_pos']];cursor[name+'_pos']+=1
        ds.set_epoch(epoch);pieces.append(ds[idx]);ids.append((epoch,idx))
    return default_collate(pieces),ids

def new_cursor(seed, source, target):
    srng=np.random.default_rng(seed);trng=np.random.default_rng(100*seed+1)
    return {'source_epoch':1,'target_epoch':1,'source_pos':0,'target_pos':0,'source_order':srng.permutation(len(source)).tolist(),
            'target_order':trng.permutation(len(target)).tolist(),'source_rng':srng.bit_generator.state,'target_rng':trng.bit_generator.state,
            'source_trace':[],'history':[],'window':[],'elapsed_seconds':0.0},srng,trng

def check():
    CHECK.mkdir(exist_ok=False)
    setup();phase,counts,_,_,_,_=install_guard()
    source,target=datasets(17); source.set_epoch(1);target.set_epoch(1)
    s=default_collate([source[0]]); t=default_collate([target[0]])
    # A real training image and a real source pair, reduced only for the isolated replay check.
    for b in (s,t):
        for k in ('image','label','valid'):
            if k in b:b[k]=b[k][..., :128, :128].contiguous()
    s,t=gpu(s),gpu(t)
    model,eng,init=make(17); bn=bn_snapshot(model)
    r1=eng.step(s,t); assert r1['optimizer_step_executed'] and bn_ok(model,bn)
    assert all(p.grad is None and not p.requires_grad for p in eng.teacher.parameters())
    assert all(torch.equal(a,b) for a,b in zip(model.parameters(),eng.teacher.model.parameters()))
    cp=CHECK/'replay.pt'; eng.save(cp,extra={'mix_rng':eng.mix_rng.bit_generator.state})
    r2=eng.step(s,t); expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; teacher={k:v.detach().cpu().clone() for k,v in eng.teacher.model.state_dict().items()}
    opt_expected=eng.optimizer.state_dict();rng_expected=eng.mix_rng.bit_generator.state
    extra=eng.restore(cp);eng.mix_rng.bit_generator.state=extra['mix_rng']
    r2b=eng.step(s,t)
    assert r2==r2b and all(torch.equal(v.cpu(),expected[k]) for k,v in model.state_dict().items())
    assert all(torch.equal(v.cpu(),teacher[k]) for k,v in eng.teacher.model.state_dict().items())
    assert eng.mix_rng.bit_generator.state==rng_expected
    for k,v in eng.optimizer.state_dict()['state'].items():
        for a,b in v.items():
            x=opt_expected['state'][k][a]
            assert torch.equal(b,x) if torch.is_tensor(b) else b==x
    # Verify both a train mask and validation image are denied before final evaluation.
    for p in [RAW/'mask'/target.rows[0]['filename'], RAW/'img'/next(iter([r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val']))]:
        try: rasterio.open(p)
        except PermissionError: pass
        else: raise RuntimeError('raster guard failed')
    result={'status':'passed','device':torch.cuda.get_device_name(0),'torch':torch.__version__,'cuda':torch.version.cuda,'initial':init,
            'batch':'one D237 image/label and one A484 image, 128x128 crop for check','replay':'two consecutive updates identical after restore: student, teacher, optimizer, RNG, loss and diagnostics',
            'bn_frozen':True,'teacher_no_grad':True,'guard_denial_probes':counts['denied'],'access':counts,'code_hashes':{p:sha(ROOT/p) for p in CODE},'candidate_sha256':sha(CAND),
            'deterministic':True,'tf32':False,'cublas_workspace_config':os.environ['CUBLAS_WORKSPACE_CONFIG'],'cpu_threads':2,'workers':0}
    write(CHECK/'result.json',result);print('CHECK_PASSED',json.dumps(result),flush=True)

def freeze():
    check=json.loads((CHECK/'result.json').read_text())
    if check['status']!='passed' or check['candidate_sha256']!=sha(CAND) or check['code_hashes']!={p:sha(ROOT/p) for p in CODE}:raise ValueError('Check identity mismatch')
    OUT.mkdir(exist_ok=False)
    data={'status':'frozen_before_training','candidate':json.loads(CAND.read_text()),'candidate_sha256':sha(CAND),'old_config_sha256':sha(OLD),'check_sha256':sha(CHECK/'result.json'),
          'code_hashes':check['code_hashes'],'engine':engine_config(),'seeds':[17,42,123],'updates':400,'batch':8,'lr':1e-4,'sampling':'source rng seed, target rng 100*seed+1; augmentation seeds seed and 100*seed+2; complete batches cross epoch',
          'mix_rng_seed':'100*seed+17','runtime':{'deterministic_algorithms':True,'cudnn_benchmark':False,'cudnn_deterministic':True,'tf32':False,'cublas_workspace_config':':4096:8','cpu_threads':2,'workers':0},
          'control_comparability':'old E3 same initialization/source ordering and geometry, batch/lr/loss/BN; old numerical deterministic settings not fully recorded; DACS mixed confidence/strong augmentation/EMA decay differ by design',
          'evaluation':'only 71 validation tiles at final student step 400, threshold 0.5; no test/E4'}
    write(OUT/'frozen_config.json',data);print('FROZEN',sha(OUT/'frozen_config.json'),flush=True)

def run():
    setup();cfg=json.loads((OUT/'frozen_config.json').read_text()); identity=sha(OUT/'frozen_config.json')
    if cfg['code_hashes']!={p:sha(ROOT/p) for p in CODE} or cfg['candidate_sha256']!=sha(CAND) or cfg['old_config_sha256']!=sha(OLD):raise ValueError('frozen inputs changed')
    phase,counts,_,_,_,_=install_guard();pre=json.loads((ROOT/PROFILE).read_text())['preprocessing']
    for seed in cfg['seeds']:
        path=OUT/f'seed{seed}';path.mkdir(exist_ok=True)
        if (path/'summary.json').exists():
            previous=json.loads((path/'summary.json').read_text())
            status=json.loads((path/'status.json').read_text())
            if previous.get('status')!='completed' or previous.get('updates')!=400 or previous.get('frozen_sha256')!=identity or status.get('status')!='completed' or sha(path/'last.pt')!=previous.get('checkpoint_sha256'):
                raise ValueError('Completed seed identity mismatch '+str(seed))
            print('SKIP_VERIFIED_COMPLETED',seed,flush=True)
            continue
        source,target=datasets(seed);model,eng,init=make(seed);bn=bn_snapshot(model)
        cursor,srng,trng=new_cursor(seed,source,target);cp=path/'last.pt'
        if cp.exists():
            cursor=eng.restore(cp)
            if cursor['frozen_sha256']!=identity or cursor['seed']!=seed:raise ValueError('resume identity mismatch')
            srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];eng.mix_rng.bit_generator.state=cursor['mix_rng']
        else:cursor.update(frozen_sha256=identity,seed=seed)
        t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
        while eng.successful_updates<400:
            sb,si=next_batch(source,'source',cursor,srng);tb,_=next_batch(target,'target',cursor,trng)
            cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si])
            r=eng.step(gpu(sb),gpu(tb));cursor['window'].append(r)
            if not bn_ok(model,bn):raise RuntimeError('student BN changed')
            step=eng.successful_updates
            if r['optimizer_step_executed'] and step%50==0:
                rows=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in rows]; n=sum(x['valid_pixels'] for x in p)
                valid_mixed=sum(x['classmix']['source_contribution']+x['classmix']['target_contribution'] for x in p)
                rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in rows)/len(rows),'mixed_loss_mean':sum(x['target_loss'] for x in rows)/len(rows),
                     'target_valid_pixels':n,'confident_pixels':sum(x['confident_pixels'] for x in p),'pseudo_positive':sum(x['teacher_predicted_positive'] for x in p),
                     'mean_image_confidence':sum(x['mean_confidence_weight'] for x in p)/len(p),'mixed_source_pixels':sum(x['classmix']['source_contribution'] for x in p),
                     'mixed_valid_pixels':valid_mixed,'ignored_pixels':sum(x['classmix']['ignored_pixels'] for x in p)}
                cursor['history'].append(rec);cursor['window']=[];cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,mix_rng=eng.mix_rng.bit_generator.state,elapsed_seconds=cursor['elapsed_seconds']+time.monotonic()-t0)
                t0=time.monotonic();eng.save(cp,extra=cursor);write(path/'history.json',cursor['history']);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)});print('UPDATE',seed,json.dumps(rec),flush=True)
        marker=path/'validation_opened.json'
        with marker.open('x') as f:json.dump({'checkpoint_sha256':sha(cp),'seed':seed,'frozen_sha256':identity},f)
        phase['eval']=True
        val=FormalUAVDataset(SPLIT,RAW,'val',pre)
        if len(val)!=71:raise ValueError('validation count mismatch')
        result=evaluate(model,DataLoader(val,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce')
        phase['eval']=False
        trace=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
        summary={'seed':seed,'updates':400,'initial':init,'evaluation':result,'checkpoint_sha256':sha(cp),'source_trace_sha256':trace,'history':cursor['history'],
                 'training_elapsed_seconds':cursor['elapsed_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'access':dict(counts),'status':'completed','frozen_sha256':identity}
        write(path/'summary.json',summary);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':summary['checkpoint_sha256']});print('DONE',seed,json.dumps(result['confusion']['metrics']),flush=True)
        del eng,model,source,target;torch.cuda.empty_cache()

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['check','freeze','run']);args=a.parse_args()
    try: {'check':check,'freeze':freeze,'run':run}[args.action]()
    except Exception:
        traceback.print_exc();raise
