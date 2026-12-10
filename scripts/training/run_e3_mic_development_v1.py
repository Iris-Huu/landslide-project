"""Guarded DACS+MIC development; 400-step final-student validation only."""
import argparse, csv, hashlib, json, os, random, time, traceback
from pathlib import Path
import numpy as np
import rasterio, torch
from torch.utils.data import DataLoader,default_collate
from src.data.e3_training_v1 import ROOT
from src.data.geometric_augmentation import sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.training.e3_mic import MICEngine,block_keep_mask
from src.training.e3_dacs import DACSEngine,weighted_mixed_loss
from src.training.exploratory import evaluate
from scripts.training.run_e3_deeplab_development import PROFILE,SPLIT,bn_snapshot,bn_ok
from scripts.training.run_e3_dacs_development_v1 import setup,install_guard,datasets,new_cursor,next_batch,gpu,write,make,RAW,CODE as DACS_CODE
from src.data_audit.e2_common import sha

DACS=ROOT/'experiments/e3_dacs_mechanism_development_v1';OUT=ROOT/'experiments/e3_mic_development_v1';CHECK=ROOT/'experiments/e3_mic_checks_v1'
CAND=ROOT/'configs/protocols/current/e3_mic_development_v1.json'
CODE=DACS_CODE+['src/training/e3_mic.py','scripts/training/run_e3_mic_development_v1.py']

def candidate():
    frozen=json.loads((DACS/'frozen_config.json').read_text())
    return {'status':'candidate_pending_checks','reference_paper':'https://openaccess.thecvf.com/content/CVPR2023/papers/Hoyer_MIC_Masked_Image_Consistency_for_Context-Enhanced_Domain_Adaptation_CVPR_2023_paper.pdf',
        'reference_code':'https://github.com/lhoyer/MIC/tree/2f932a98b5dd9f598aaeb32411863ceea0809314','reference_commit':'2f932a98b5dd9f598aaeb32411863ceea0809314',
        'dacs_config_sha256':sha(DACS/'frozen_config.json'),'base_engine':frozen['engine'],'seeds':[17,42,123],'updates':400,'batch':8,'lr':1e-4,'runtime':frozen['runtime'],
        'mic':{'enabled':True,'block_size':64,'mask_ratio':0.7,'loss_weight':1.0,'mode':'target-only strong color/blur then block masking','masked_pixel_value':'0 in ImageNet-normalized space',
               'teacher':'share base DACS EMA teacher, unmasked target, detached binary pseudo-label and confidence 0.95',
               'confidence':'per-image valid-pixel confidence fraction applied to all valid target pixels, no target label','loss':'BCE plus weighted Dice with valid normalization; evaluated over all valid target pixels, including unmasked',
               'random_stream':'independent numpy seed 100*seed+101; base numpy mix RNG unchanged; torch RNG preserved around MIC forward'},
        'differences_from_reference':'binary BCE+Dice and 0.95 rather than multiclass CE/0.968; DACS teacher alpha max 0.99 rather than 0.999; frozen BN, DeepLabV3+/ResNet50, Adam 1e-4, D237/A484, 400 steps; random mask stream numpy and valid-only confidence; strong_image uses existing project DACS photometric transform',
        'evaluation':'only 71 validation tiles at final student step 400, threshold 0.5; no main test/E4',
        'code_hashes':{p:sha(ROOT/p) for p in CODE}}

def prepare():
    d=candidate()
    with CAND.open('x') as f:json.dump(d,f,indent=2,ensure_ascii=False);f.write('\n')
    print('CANDIDATE_CREATED',sha(CAND),flush=True)

def mk(seed,enabled=True):
    model,base,init=make(seed)
    engine=MICEngine(model,base.optimizer,base.config,base.mix_rng,np.random.default_rng(100*seed+101),enabled=enabled)
    return model,engine,init

def compare_states(a,b):
    return all(torch.equal(x,y) for x,y in zip(a.parameters(),b.parameters()))

def check():
    if json.loads(CAND.read_text())!=candidate():raise ValueError('candidate changed')
    d=json.loads((DACS/'frozen_config.json').read_text())
    for p,h in d['code_hashes'].items():
        if sha(ROOT/p)!=h:raise ValueError('DACS frozen code changed '+p)
    CHECK.mkdir(exist_ok=False);setup();phase,counts,_,_,_,_=install_guard()
    source,target=datasets(17);source.set_epoch(1);target.set_epoch(1)
    s=default_collate([source[0]]);t=default_collate([target[0]])
    for b in (s,t):
        for k in ('image','label','valid'):
            if k in b:b[k]=b[k][...,:128,:128].contiguous()
    s,t=gpu(s),gpu(t)
    # Block semantics at extremes, ignored/zero-weight loss and independent RNG.
    z=t['image'];assert block_keep_mask(z,np.random.default_rng(3),64,0).all()
    assert not block_keep_mask(z,np.random.default_rng(3),64,1).any()
    w=torch.zeros_like(t['valid'],dtype=z.dtype);l=weighted_mixed_loss(w,w,t['valid'],w);assert l.item()==0 and torch.isfinite(l)
    model,base,init=make(17);mic=MICEngine(model,base.optimizer,base.config,base.mix_rng,np.random.default_rng(1801),enabled=False)
    # Restore a single initial state so the off-path comparison uses identical torch/mix RNG.
    cp=CHECK/'off_initial.pt';mic.save(cp,extra={'mix_rng':mic.mix_rng.bit_generator.state,'mic_rng':mic.mic_rng.bit_generator.state})
    state_before=mic.mic_rng.bit_generator.state
    a=mic.step(s,t);state_a={k:v.detach().clone() for k,v in model.state_dict().items()};teacher_a={k:v.detach().clone() for k,v in mic.teacher.model.state_dict().items()};mix_a=mic.mix_rng.bit_generator.state
    extra=mic.restore(cp);mic.mix_rng.bit_generator.state=extra['mix_rng'];mic.mic_rng.bit_generator.state=extra['mic_rng']
    # Calling the unmodified base loss on the same engine disables MIC without using MIC RNG.
    original=mic.mic_enabled;mic.mic_enabled=False
    b=DACSEngine.step(mic,s,t);mic.mic_enabled=original
    assert a==b and all(torch.equal(v,state_a[k]) for k,v in model.state_dict().items()) and all(torch.equal(v,teacher_a[k]) for k,v in mic.teacher.model.state_dict().items())
    assert mic.mix_rng.bit_generator.state==mix_a and mic.mic_rng.bit_generator.state==state_before
    # Compare with actual DACSEngine instantiated on the same student and optimizer state.
    extra=mic.restore(cp);mic.mix_rng.bit_generator.state=extra['mix_rng'];mic.mic_rng.bit_generator.state=extra['mic_rng']
    base_engine=DACSEngine(model,mic.optimizer,mic.config,mic.mix_rng);base_engine.teacher.model.load_state_dict(mic.teacher.model.state_dict());base_engine.successful_updates=0
    b=base_engine.step(s,t);assert a==b and all(torch.equal(v,state_a[k]) for k,v in model.state_dict().items())
    extra=mic.restore(cp);mic.mix_rng.bit_generator.state=extra['mix_rng'];mic.mic_rng.bit_generator.state=extra['mic_rng'];mic.mic_enabled=False
    _,off_source,off_mixed,off_stats,_=mic.losses(s,t)
    off_torch=torch.get_rng_state().clone();off_cuda=torch.cuda.get_rng_state().clone();off_mix=mic.mix_rng.bit_generator.state
    extra=mic.restore(cp);mic.mix_rng.bit_generator.state=extra['mix_rng'];mic.mic_rng.bit_generator.state=extra['mic_rng'];mic.mic_enabled=True
    _,on_source,on_mixed,on_stats,_=mic.losses(s,t)
    assert torch.equal(off_source,on_source) and torch.equal(off_mixed,on_mixed)
    assert off_stats=={k:v for k,v in on_stats.items() if k!='mic'}
    assert torch.equal(off_torch,torch.get_rng_state()) and torch.equal(off_cuda,torch.cuda.get_rng_state()) and off_mix==mic.mix_rng.bit_generator.state
    # Fresh MIC from initial state: verify teacher/BN/gradient and exact next-step recovery.
    extra=mic.restore(cp);mic.mix_rng.bit_generator.state=extra['mix_rng'];mic.mic_rng.bit_generator.state=extra['mic_rng'];mic.mic_enabled=True
    bn=bn_snapshot(model);first=mic.step(s,t);assert first['optimizer_step_executed'] and 'mic' in first['pseudo_label_diagnostics'] and bn_ok(model,bn)
    assert all(p.grad is None and not p.requires_grad for p in mic.teacher.parameters()) and any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert compare_states(model,mic.teacher.model)
    mic.save(CHECK/'replay.pt',extra={'mix_rng':mic.mix_rng.bit_generator.state,'mic_rng':mic.mic_rng.bit_generator.state})
    second=mic.step(s,t);expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()};teacher={k:v.detach().cpu().clone() for k,v in mic.teacher.model.state_dict().items()};mix=mic.mix_rng.bit_generator.state;mr=mic.mic_rng.bit_generator.state
    expected_opt={k:{n:(v.detach().cpu().clone() if torch.is_tensor(v) else v) for n,v in state.items()} for k,state in mic.optimizer.state_dict()['state'].items()}
    ex=mic.restore(CHECK/'replay.pt');mic.mix_rng.bit_generator.state=ex['mix_rng'];mic.mic_rng.bit_generator.state=ex['mic_rng'];again=mic.step(s,t)
    assert second==again and all(torch.equal(v.cpu(),expected[k]) for k,v in model.state_dict().items()) and all(torch.equal(v.cpu(),teacher[k]) for k,v in mic.teacher.model.state_dict().items())
    for k,state in mic.optimizer.state_dict()['state'].items():
        for n,v in state.items():
            assert torch.equal(v.cpu(),expected_opt[k][n]) if torch.is_tensor(v) else v==expected_opt[k][n]
    assert mic.mix_rng.bit_generator.state==mix and mic.mic_rng.bit_generator.state==mr
    # This path must reject masks, held-out images and E4 before evaluation.
    for p in [RAW/'mask'/target.rows[0]['filename'], RAW/'img'/next(r['filename'] for r in csv.DictReader(SPLIT.open()) if r['split_v1']=='val'),ROOT/'data/raw/GDCLD/no_access_probe.tif']:
        try:rasterio.open(p)
        except PermissionError:pass
        else:raise RuntimeError('guard failed')
    record={'status':'passed','candidate_sha256':sha(CAND),'code_hashes':candidate()['code_hashes'],'initial':init,'device':torch.cuda.get_device_name(0),'torch':torch.__version__,
        'test_batch':'one source and one unlabeled target crop 128x128','mask_extremes':True,'zero_weight_finite':True,'mic_off_equals_original_dacs_step':True,
        'off_does_not_consume_mic_rng':True,'mic_rng_separate':True,'base_losses_and_torch_mix_rng_unchanged_by_mic_forward':True,'student_gradient_finite':True,'teacher_no_grad':True,'first_ema_equals_student':True,'bn_frozen':True,
        'save_restore_next_step_exact':True,'guard_denial_probes':counts['denied'],'access':counts,
        'replay_optimizer_state_exact':True,'limitation':'isolated 128x128 GPU batch; full-size training governed by frozen config'}
    write(CHECK/'result.json',record);print('CHECK_PASSED',json.dumps(record),flush=True)

def freeze():
    c=json.loads(CAND.read_text());check=json.loads((CHECK/'result.json').read_text())
    if c!=candidate() or check['candidate_sha256']!=sha(CAND) or check['status']!='passed':raise ValueError('checks/config changed')
    OUT.mkdir(exist_ok=False);write(OUT/'frozen_config.json',{'status':'frozen_before_training','candidate':c,'candidate_sha256':sha(CAND),'check_sha256':sha(CHECK/'result.json'),
        'checkpoint_policy':'complete state at 200 and 400; same last.pt atomically replaced','code_hashes':c['code_hashes']})
    print('FROZEN',sha(OUT/'frozen_config.json'),flush=True)

def run():
    setup();frozen=json.loads((OUT/'frozen_config.json').read_text());ident=sha(OUT/'frozen_config.json');cfg=frozen['candidate']
    if sha(CAND)!=frozen['candidate_sha256'] or frozen['code_hashes']!={p:sha(ROOT/p) for p in CODE}:raise ValueError('frozen code/config changed')
    phase,counts,_,_,_,_=install_guard();pre=json.loads((ROOT/PROFILE).read_text())['preprocessing']
    for seed in cfg['seeds']:
        path=OUT/f'seed{seed}';path.mkdir(exist_ok=True)
        if (path/'summary.json').exists():
            prev=json.loads((path/'summary.json').read_text())
            if prev['status']!='completed' or prev['frozen_sha256']!=ident or sha(path/'last.pt')!=prev['checkpoint_sha256']:raise ValueError('completed seed mismatch')
            print('SKIP_VERIFIED',seed,flush=True);continue
        if (path/'validation_opened.json').exists():raise RuntimeError('validation opened; refuse repeat')
        if any(path.iterdir()) and not (path/'last.pt').exists():raise FileExistsError('unrecognized output')
        access_before=dict(counts);source,target=datasets(seed);model,eng,init=mk(seed);bn=bn_snapshot(model)
        cursor,srng,trng=new_cursor(seed,source,target);cursor.update(target_trace=[],frozen_sha256=ident,seed=seed)
        cp=path/'last.pt'
        if cp.exists():
            cursor=eng.restore(cp)
            if cursor['frozen_sha256']!=ident or cursor['seed']!=seed:raise ValueError('resume identity mismatch')
            srng.bit_generator.state=cursor['source_rng'];trng.bit_generator.state=cursor['target_rng'];eng.mix_rng.bit_generator.state=cursor['mix_rng'];eng.mic_rng.bit_generator.state=cursor['mic_rng']
        t0=time.monotonic();torch.cuda.reset_peak_memory_stats()
        while eng.successful_updates<400:
            sb,si=next_batch(source,'source',cursor,srng);tb,ti=next_batch(target,'target',cursor,trng)
            cursor['source_trace'].extend([[e,i,*map(int,sample_geometry(seed,e,i))] for e,i in si]);cursor['target_trace'].extend([[e,i,*map(int,sample_geometry(100*seed+2,e,i))] for e,i in ti])
            r=eng.step(gpu(sb),gpu(tb));cursor['window'].append(r)
            if not bn_ok(model,bn):raise RuntimeError('student BN changed')
            step=eng.successful_updates
            if step%50==0 and r['optimizer_step_executed']:
                rows=cursor['window'];p=[x['pseudo_label_diagnostics'] for x in rows];m=[x['mic'] for x in p]
                rec={'updates':step,'source_loss_mean':sum(x['source_loss'] for x in rows)/len(rows),'base_mixed_loss_mean':sum(x['target_loss'] for x in rows)/len(rows),'mic_loss_mean':sum(x['loss'] for x in m)/len(rows),
                     'total_loss_mean':sum(x['total_loss'] for x in rows)/len(rows),'target_valid':sum(x['valid_pixels'] for x in p),'confident_pixels':sum(x['confident_pixels'] for x in p),'pseudo_positive':sum(x['teacher_predicted_positive'] for x in p),
                     'masked_pixels':sum(x['masked_pixels'] for x in m),'mask_total_pixels':sum(x['total_pixels'] for x in m),'base_mixed_source_pixels':sum(x['classmix']['source_contribution'] for x in p),'base_mixed_valid_pixels':sum(x['classmix']['source_contribution']+x['classmix']['target_contribution'] for x in p)}
                cursor['history'].append(rec);cursor['window']=[];print('UPDATE',seed,json.dumps(rec),flush=True)
            if step in (200,400) and r['optimizer_step_executed']:
                cursor.update(source_rng=srng.bit_generator.state,target_rng=trng.bit_generator.state,mix_rng=eng.mix_rng.bit_generator.state,mic_rng=eng.mic_rng.bit_generator.state,elapsed_seconds=cursor['elapsed_seconds']+time.monotonic()-t0)
                t0=time.monotonic();eng.save(cp,extra=cursor);write(path/'status.json',{'status':'training','step':step,'checkpoint_sha256':sha(cp)});write(path/'history.json',cursor['history'])
        digest=hashlib.sha256(json.dumps(cursor['source_trace'],separators=(',',':')).encode()).hexdigest()
        if digest!=json.loads((DACS/f'seed{seed}/summary.json').read_text())['source_trace_sha256']:raise ValueError('source trajectory mismatch')
        with (path/'validation_opened.json').open('x') as f:json.dump({'checkpoint_sha256':sha(cp),'seed':seed,'frozen_sha256':ident},f)
        phase['eval']=True;val=FormalUAVDataset(SPLIT,RAW,'val',pre)
        if len(val)!=71:raise ValueError('wrong validation count')
        ev=evaluate(model,DataLoader(val,batch_size=8,num_workers=0,shuffle=False,generator=torch.Generator().manual_seed(7)),'cuda:0',threshold=.5,loss_kind='dice_bce');phase['eval']=False
        target_hash=hashlib.sha256(json.dumps(cursor['target_trace'],separators=(',',':')).encode()).hexdigest()
        result={'status':'completed','seed':seed,'updates':400,'initial':init,'evaluation':ev,'checkpoint_sha256':sha(cp),'source_trace_sha256':digest,'target_trace_sha256':target_hash,
                'history':cursor['history'],'training_elapsed_seconds':cursor['elapsed_seconds'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),
                'access':{k:counts[k]-access_before[k] for k in counts},'frozen_sha256':ident}
        write(path/'summary.json',result);write(path/'status.json',{'status':'completed','step':400,'checkpoint_sha256':result['checkpoint_sha256']});print('DONE',seed,json.dumps(ev['confusion']['metrics']),flush=True)
        del eng,model,source,target;torch.cuda.empty_cache()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','check','freeze','run']);a=p.parse_args()
    try:{'prepare':prepare,'check':check,'freeze':freeze,'run':run}[a.action]()
    except Exception:traceback.print_exc();raise
