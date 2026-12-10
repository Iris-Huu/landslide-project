"""A484 fixed successful-update training with explicit data cursor and resume."""
import json
import hashlib
import random
import time
from pathlib import Path
import numpy as np
import torch
from src.data.geometric_augmentation import sample_geometry, validate_augmentation
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.segmentation_steps import masked_dice_bce
from scripts.training.uav_a_v1 import load_pretrained_config, sha

ROOT=Path(__file__).resolve().parents[2]


def next_batch_indices(n, seed, epoch, position, batch_size):
    if n < 1 or epoch < 1 or not 0 <= position < n or batch_size < 1:
        raise ValueError('Invalid data cursor')
    selected=[]
    while len(selected)<batch_size:
        permutation=torch.randperm(n,generator=torch.Generator().manual_seed(seed+epoch-1)).tolist()
        take=min(batch_size-len(selected),n-position)
        selected.extend((epoch,i) for i in permutation[position:position+take])
        position+=take
        if position==n: epoch+=1;position=0
    return selected,epoch,position


def scaler_optimizer_step(scaler, optimizer):
    """GradScaler decreases its scale exactly when it skips an overflowing step."""
    before=scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= before


def model_state_sha256(model):
    digest=hashlib.sha256()
    for name,value in model.state_dict().items():
        value=value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'));digest.update(str(value.dtype).encode('ascii'))
        digest.update(str(tuple(value.shape)).encode('ascii'));digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def evaluate_segformer_development(model, loader, device, config, cursor):
    """Fail if development validation alters training mode, RNG or buffers."""
    from src.training.exploratory import evaluate
    py=random.getstate(); npstate=np.random.get_state(); cpu=torch.get_rng_state().clone()
    cuda=[x.clone() for x in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else []
    buffers={k:v.detach().cpu().clone() for k,v in model.named_buffers()}; was_training=model.training
    before_cursor=tuple(cursor)
    value=evaluate(model,loader,device,loss_kind='dice_bce',dice_smooth=config['dice_smooth'],
                   bce_weight=config['bce_weight'],dice_weight=config['dice_weight'])
    n=np.random.get_state()
    if random.getstate()!=py or n[0]!=npstate[0] or not np.array_equal(n[1],npstate[1]) or n[2:]!=npstate[2:]:raise ValueError('Validation changed Python/NumPy RNG')
    if not torch.equal(cpu,torch.get_rng_state()) or any(not torch.equal(a,b) for a,b in zip(cuda,torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])):raise ValueError('Validation changed torch RNG')
    if model.training!=was_training or not was_training:raise ValueError('Validation did not restore training mode')
    if any(not torch.equal(v.detach().cpu(),buffers[k]) for k,v in model.named_buffers()):raise ValueError('Validation changed model buffers')
    if tuple(cursor)!=before_cursor:raise ValueError('Validation changed training cursor')
    return value,{'train_mode_restored':True,'python_numpy_torch_rng_unchanged':True,'buffers_unchanged':True,'cursor_unchanged':True}


def train_fixed(config_path, output, stop_after, device='cuda:0', resume=None, unit=None, validation_every=None, checkpoint_every=None, training_seed=None):
    config_path=Path(config_path).resolve(); config=json.loads(config_path.read_text())
    e2=config.get('data_mode')=='e2_n237'
    if e2 and unit not in ('A','B','C','D'):raise ValueError('E2 requires a unit A/B/C/D')
    if not e2 and unit is not None:raise ValueError('Unit is only available in E2 mode')
    if validation_every is not None and (not e2 or unit!='A' or not isinstance(validation_every,int) or validation_every<1):
        raise ValueError('Target validation is permitted only for explicitly requested A_N development')
    if checkpoint_every is not None and (not isinstance(checkpoint_every,int) or checkpoint_every<1):
        raise ValueError('Invalid checkpoint interval')
    if (config['optimizer']!='Adam' or config['lr_scheduler'] is not None or config['early_stopping'] is not False
        or config['checkpoint_selection']!='last' or config['loss']!='BCE + batch-pooled soft Dice'):
        raise ValueError('Unsupported fixed-update protocol')
    if config['micro_batch_size']!=8 or config['gradient_accumulation_steps']!=1:
        raise ValueError('This protocol currently supports an actual batch of 8 only')
    if not isinstance(config['max_updates'],int) or not 0 < stop_after <= config['max_updates']:
        raise ValueError('Invalid stop_after/max_updates')
    if not torch.cuda.is_available() or not str(device).startswith('cuda'):
        raise RuntimeError('CUDA required')
    augmentation=validate_augmentation(config['augmentation'])
    architecture=config.get('architecture','deeplabv3plus')
    if architecture not in ('deeplabv3plus','segformer'):raise ValueError('Unsupported architecture')
    profile_path=ROOT/config['pretrained_profile']
    if architecture=='segformer':
        from src.data.preprocessing import canonical_preprocessing,IMAGENET
        profile=json.loads(profile_path.read_text())
        if profile.get('profile')!='smp_mit_b2_imagenet1k_encoder_v1' or profile.get('pretrained_required') is not True or canonical_preprocessing(profile['preprocessing'])!=IMAGENET:raise ValueError('Expected required MiT-B2 ImageNet profile')
        weights=ROOT/profile['weights']['path']
        if not weights.is_file():raise FileNotFoundError(weights)
        if sha(weights)!=profile['weights']['sha256']:raise ValueError('MiT-B2 pretrained SHA256 mismatch')
    else:profile,weights=load_pretrained_config(profile_path)
    seed=config['seed'] if training_seed is None else training_seed
    allowed_seeds=config.get('training_seeds',[config['seed']])
    if seed not in allowed_seeds:raise ValueError('Training seed is not registered in the protocol')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(2);torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    if e2:
        from src.data.e2_training_v1 import E2TrainingDataset
        if sha(ROOT/config['data_registry']) != config['data_registry_sha256']:
            raise ValueError('Adopted data registry SHA256 mismatch')
        dataset=E2TrainingDataset(ROOT/config['data_registry'],unit,profile['preprocessing'],augmentation,seed)
    else:
        manifest=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
        data=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
        dataset=FormalUAVDataset(manifest,data,'train',profile['preprocessing'],augmentation,seed if augmentation else None)
    validation_loader=None
    if validation_every is not None:
        from torch.utils.data import DataLoader
        validation_data=FormalUAVDataset(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv',
            ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m','val',profile['preprocessing'])
        if len(validation_data)!=71:raise ValueError('Unexpected A validation count')
        # A separate generator prevents validation iterator construction consuming
        # the model's training RNG (e.g. dropout) at each observation.
        validation_loader=DataLoader(validation_data,batch_size=8,shuffle=False,num_workers=0,
                                     generator=torch.Generator().manual_seed(seed))
    source_paths=[Path(__file__), ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/geometric_augmentation.py',
                  ROOT/'src/data/preprocessing.py',ROOT/'src/data/nodata_v1.py',ROOT/'src/data/uav_data.py',
                  ROOT/'src/models/deeplabv3plus.py',ROOT/'src/training/segmentation_steps.py',
                  ROOT/'scripts/training/uav_a_v1.py']
    if e2:
        source_paths += [ROOT/'src/data/e2_training_v1.py',ROOT/'src/metrics/checkpoint_evaluation.py',
                         ROOT/'src/data_audit/e2_common.py']
    if architecture=='segformer':source_paths.append(ROOT/'src/models/segformer.py')
    identity={'config_sha256':sha(config_path),'profile_sha256':sha(profile_path),
              'manifest_sha256':dataset.manifest_sha256,'weights_sha256':sha(weights),
              'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in source_paths}}
    if e2:
        identity.update(unit=unit,training_seed=seed,registry_sha256=dataset.registry_sha256,validation_every=validation_every,checkpoint_every=checkpoint_every,
                        validation_manifest_sha256=validation_data.manifest_sha256 if validation_every is not None else None)
    if architecture=='segformer':
        from src.models.segformer import build_segformer
        model,provenance=build_segformer('mit_b2',weights if resume is None else None,
            pretrained_required=resume is None,expected_sha256=profile['weights']['sha256'] if resume is None else None)
    else:model,provenance=build_deeplabv3plus('resnet50',weights if resume is None else None)
    if resume is None:
        provenance['initial_model_state_sha256']=model_state_sha256(model)
    model.to(device); optimizer=torch.optim.Adam(model.parameters(),lr=config['learning_rate'])
    scaler=torch.amp.GradScaler('cuda',enabled=config['amp_enabled'])
    updates=0;attempts=0;skips=0;epoch=1;position=0;history=[]
    if resume:
        checkpoint=torch.load(resume,map_location='cpu',weights_only=False)
        if checkpoint['identity']!=identity: raise ValueError('Resume configuration, data, weights, or source differs')
        model.load_state_dict(checkpoint['model'],strict=True);optimizer.load_state_dict(checkpoint['optimizer'])
        scaler.load_state_dict(checkpoint['amp_scaler'])
        if checkpoint['scheduler'] is not None: raise ValueError('Unexpected scheduler in checkpoint')
        updates=checkpoint['successful_updates'];attempts=checkpoint['attempts'];skips=checkpoint['skipped_updates']
        epoch=checkpoint['data_cursor']['epoch'];position=checkpoint['data_cursor']['position']
        history=checkpoint['history'];provenance=checkpoint['weight_provenance']
        random.setstate(checkpoint['rng_python']);np.random.set_state(checkpoint['rng_numpy'])
        torch.set_rng_state(checkpoint['rng_torch'].cpu())
        torch.cuda.set_rng_state_all([s.cpu() for s in checkpoint['rng_cuda']])
    if not 0 <= updates < stop_after: raise ValueError('stop_after must exceed restored updates')
    output=Path(output).resolve()
    if output.exists():
        if not resume or Path(resume).resolve()!=output/'last.pt':
            raise FileExistsError('Existing output is permitted only when resuming its own last.pt')
    else:output.mkdir(parents=True,exist_ok=False)
    checkpoint_config={'model':'DeepLabV3Plus','encoder':'resnet50','encoder_weights':str(weights),
        'initialization':'imagenet_pretrained_encoder','seed':seed,'batch_size':config['micro_batch_size'],
        'lr':config['learning_rate'],'optimizer':'Adam','loss':config['loss'],'dice_smooth':config['dice_smooth'],
        'bce_weight':config['bce_weight'],'dice_weight':config['dice_weight'],'threshold':0.5,
        'normalization':profile['preprocessing'],'augmentation':config['augmentation'],'augmentation_seed':seed,
        'valid_policy':'edge_connected_black_4_neighbors_keep_positive_v1','manifest_sha256':dataset.manifest_sha256,
        'train_count':len(dataset),'training_mode':'successful_optimizer_updates', 'candidate_max_updates':config['max_updates'],
        'micro_batch_size':config['micro_batch_size'],'gradient_accumulation_steps':config['gradient_accumulation_steps'],
        'effective_batch_size':config['micro_batch_size']*config['gradient_accumulation_steps'],
        'early_stopping':False,'scheduler':None,'checkpoint_selection':'last','amp_enabled':config['amp_enabled']}
    if architecture=='segformer':checkpoint_config.update(model='SMP Segformer',architecture='segformer',encoder='mit_b2')
    if e2:
        checkpoint_config.update(unit=unit,data_registry_sha256=dataset.registry_sha256,
                                 manifest_path=str(dataset.manifest_path),validation_policy='A_N explicit development only' if validation_loader else 'none',
                                 budget_status=config.get('budget_status'),fixed_max_updates=config['max_updates'])
    record={'status':'started','config':config,'checkpoint_config':checkpoint_config,'identity':identity,
            'resume':str(Path(resume).resolve()) if resume else None,'initial_updates':updates,
            'initial_cursor':{'epoch':epoch,'position':position},'target_this_run':stop_after}
    if e2:
        record.update(unit=unit,training_manifest=str(dataset.manifest_path),
                      target_validation_access='explicit_A_N_development' if validation_loader else 'disabled',
                      target_test_access='disabled',sampling_seed=17,training_seed=seed)
    def save_state():
        state={'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':None,
               'amp_scaler':scaler.state_dict(),'successful_updates':updates,'attempts':attempts,'skipped_updates':skips,
               'data_cursor':{'epoch':epoch,'position':position},'rng_python':random.getstate(),
               'rng_numpy':np.random.get_state(),'rng_torch':torch.get_rng_state(),
               'rng_cuda':torch.cuda.get_rng_state_all(),'identity':identity,'history':history,
               'config':checkpoint_config,'epoch':epoch,'weight_provenance':provenance}
        temp=output/'last.pt.tmp';torch.save(state,temp);temp.replace(output/'last.pt')
        return state
    try:
        model.train()
        started=time.monotonic()
        while updates<stop_after:
            selected,next_epoch,next_position=next_batch_indices(len(dataset),seed,epoch,position,config['micro_batch_size'])
            batch=[];transforms=[]
            for sample_epoch,index in selected:
                if augmentation: dataset.set_epoch(sample_epoch)
                batch.append(dataset[index])
                params=sample_geometry(seed,sample_epoch,index) if augmentation else None
                transforms.append({'index':index,'epoch':sample_epoch,'filename':dataset.samples[index].filename,
                                   'source':getattr(dataset.samples[index],'source','Moxitaidi_UAV_0.6m'),
                                   'sample_id':getattr(dataset.samples[index],'source','Moxitaidi_UAV_0.6m')+'/'+dataset.samples[index].filename,
                                   'geometry':list(params) if params else None})
            x,y,v=(torch.stack([item[k] for item in batch]).to(device) for k in range(3))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda',enabled=config['amp_enabled']):
                logits=model(x)
                if logits.shape!=y.shape or not torch.isfinite(logits).all():raise ValueError('Invalid output dimensions or nonfinite logits')
                loss=masked_dice_bce(logits,y,v,config['bce_weight'],config['dice_weight'],config['dice_smooth'])
            if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
            scaler.scale(loss).backward()
            gradients=[p.grad for p in model.parameters() if p.grad is not None]
            gradients_finite=bool(gradients) and all(torch.isfinite(g).all().item() for g in gradients)
            if not config['amp_enabled'] and not gradients_finite:
                raise ValueError('Nonfinite gradient; optimizer update aborted')
            success=scaler_optimizer_step(scaler,optimizer)
            attempts+=1;epoch,position=next_epoch,next_position
            if success:updates+=1
            else:skips+=1
            history.append({'attempt':attempts,'successful_updates':updates,'step_executed':success,
                            'loss':float(loss.detach().cpu()),'learning_rate':optimizer.param_groups[0]['lr'],
                            'output_shape':list(logits.shape),'gradients_finite':gradients_finite,
                            'gradient_tensor_count':len(gradients),'valid_pixels':int(v.sum()),
                            'data_cursor_after':{'epoch':epoch,'position':position},'samples':transforms})
            if success and validation_loader is not None and updates % validation_every == 0:
                if architecture=='segformer':
                    value,safety=evaluate_segformer_development(model,validation_loader,device,config,(epoch,position))
                    history[-1]['validation_safety']=safety
                else:
                    from src.training.exploratory import evaluate
                    value=evaluate(model,validation_loader,device,loss_kind='dice_bce',
                                   dice_smooth=config['dice_smooth'],bce_weight=config['bce_weight'],dice_weight=config['dice_weight'])
                history[-1]['A_development_validation']=value
                window=[h['loss'] for h in history if h['step_executed'] and updates-validation_every < h['successful_updates'] <= updates]
                if len(window)!=validation_every:raise ValueError('Incomplete training-loss observation window')
                history[-1]['window_mean_train_loss']=sum(window)/len(window)
                curve=[{'updates':h['successful_updates'],'mean_train_loss':h['window_mean_train_loss'],
                        'validation':h['A_development_validation']} for h in history if 'A_development_validation' in h]
                temporary=output/'curve.json.tmp';temporary.write_text(json.dumps(curve,indent=2,allow_nan=False)+'\n');temporary.replace(output/'curve.json')
                print(json.dumps({'updates':updates,'window_mean_train_loss':history[-1]['window_mean_train_loss'],
                                  'validation':value},ensure_ascii=False),flush=True)
            if success and checkpoint_every is not None and updates % checkpoint_every == 0:
                save_state()
                record.update(status='running',successful_updates=updates,attempts=attempts,skipped_updates=skips,
                              final_cursor={'epoch':epoch,'position':position},checkpoint=str(output/'last.pt'),history=history)
                temporary=output/'run.json.tmp';temporary.write_text(json.dumps(record,indent=2,allow_nan=False)+'\n');temporary.replace(output/'run.json')
            if success and (updates == record['initial_updates'] + 1 or updates % 30 == 0):
                print(json.dumps({'successful_updates':updates,'target':stop_after,'loss':float(loss.detach().cpu()),
                                  'elapsed_seconds':round(time.monotonic()-started,2)},ensure_ascii=False),flush=True)
        state=save_state()
        record.update(status='completed' if updates==config['max_updates'] else 'paused_at_requested_update',
                      successful_updates=updates,attempts=attempts,skipped_updates=skips,
                      final_cursor=state['data_cursor'],learning_rate=optimizer.param_groups[0]['lr'],
                      checkpoint=str(output/'last.pt'),checkpoint_sha256=sha(output/'last.pt'),history=history,
                      weight_provenance=provenance)
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'run.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    return record
