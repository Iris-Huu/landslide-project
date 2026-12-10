"""One A_N batch/one update SegFormer pretrained integration check; no holdouts."""
import argparse,csv,json,random,sys
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import segmentation_models_pytorch as smp
import torch
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.geometric_augmentation import apply_geometry,sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import read_tile
from src.models.segformer import build_segformer
from src.training.segmentation_steps import masked_dice_bce
import src.metrics.checkpoint_evaluation as generic

CONFIG=ROOT/'configs/protocols/current/e2_an237_segformer_pretrained_smoke_v1.json'

def write(path,value):
 with path.open('x') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 record={'status':'started','scope':'one A_N training batch, one optimization update; no holdout access','started_utc':datetime.now(timezone.utc).isoformat()}
 try:
  cfg=json.loads(CONFIG.read_text());profile_path=ROOT/cfg['profile'];profile=json.loads(profile_path.read_text());w=profile['weights'];weights=ROOT/w['path']
  if cfg['unit']!='A' or cfg['successful_updates']!=1 or not profile['pretrained_required']:raise ValueError('Unexpected smoke configuration')
  if sha(ROOT/cfg['data_registry'])!=cfg['data_registry_sha256']:raise ValueError('Registry hash mismatch')
  if sha(ROOT/'weights/mit_b2/config.json')!=w['source_config_sha256']:raise ValueError('Upstream preprocessing config hash mismatch')
  if not torch.cuda.is_available():raise RuntimeError('CUDA required')
  random.seed(cfg['seed']);np.random.seed(cfg['seed']);torch.manual_seed(cfg['seed']);torch.cuda.manual_seed_all(cfg['seed']);torch.set_num_threads(2)
  data=E2TrainingDataset(ROOT/cfg['data_registry'],'A',profile['preprocessing'],cfg['augmentation'],cfg['seed']);data.set_epoch(1)
  if len(data)!=237:raise ValueError('Unexpected A_N size')
  idx=torch.randperm(len(data),generator=torch.Generator().manual_seed(cfg['seed']))[:cfg['batch_size']].tolist();batch=[data[i] for i in idx]
  align=[]
  for i,got in zip(idx,batch):
   raw,label,valid=read_tile(data.rows[i],ROOT,512);params=sample_geometry(cfg['seed'],1,i);im,lab,vm=apply_geometry(raw,label,valid,*params)
   expected=(torch.from_numpy(preprocess_rgb_uint8(im.copy(),profile['preprocessing']).copy()),torch.from_numpy(lab.copy()).unsqueeze(0).float(),torch.from_numpy(vm.copy()).unsqueeze(0))
   if not all(torch.equal(a,b) for a,b in zip(got,expected)):raise ValueError('Geometry/normalization alignment mismatch')
   align.append({'sample_id':data.rows[i]['source']+'/'+data.rows[i]['filename'],'geometry':list(params),'valid_pixels':int(vm.sum()),'excluded_pixels':int(vm.size-vm.sum()),'synchronized':True})
  model,provenance=build_segformer('mit_b2',weights,pretrained_required=True,expected_sha256=w['sha256'])
  if not provenance['all_encoder_values_match'] or provenance['missing_keys'] or provenance['unexpected_keys']:raise ValueError('Pretrained encoder verification failed')
  model.cuda().train();opt=torch.optim.Adam(model.parameters(),lr=cfg['learning_rate'])
  x,y,v=(torch.stack([item[k] for item in batch]).cuda() for k in range(3));shapes={}
  hook=model.segmentation_head[0].register_forward_hook(lambda m,i,o:shapes.update(head_logits_before_upsampling=list(o.shape)))
  opt.zero_grad(set_to_none=True);logits=model(x);hook.remove()
  if logits.shape!=y.shape or tuple(logits.shape)!=(cfg['batch_size'],1,512,512) or not bool(torch.isfinite(logits).all()):raise ValueError('Invalid output dimensions/values')
  loss=masked_dice_bce(logits,y,v,1.0,1.0,cfg['dice_smooth'])
  if not bool(torch.isfinite(loss)):raise ValueError('Nonfinite loss')
  # In addition to the actual data mask, mask a small synthetic region and
  # perturb its logits; loss must stay identical, without changing labels.
  testmask=v.clone();testmask[:,:,:16,:16]=False
  original=masked_dice_bce(logits.detach(),y,testmask,1.,1.,cfg['dice_smooth'])
  modified=logits.detach().clone();modified[~testmask]=1e4
  changed=masked_dice_bce(modified,y,testmask,1.,1.,cfg['dice_smooth'])
  if not torch.equal(original,changed):raise ValueError('NoData contributes to loss')
  loss.backward();grads=[p.grad for p in model.parameters() if p.grad is not None]
  if not grads or not all(bool(torch.isfinite(g).all()) for g in grads):raise ValueError('Nonfinite gradients')
  candidates=[(n,p) for n,p in model.encoder.named_parameters() if p.grad is not None and bool((p.grad!=0).any())]
  if not candidates:raise ValueError('No nonzero encoder gradient')
  name,param=candidates[0];before=param.detach().clone();opt.step()
  if torch.equal(before,param.detach()):raise ValueError('Encoder parameter did not update')
  checkpoint=output/'last.pt';cpconfig={'model':'SMP Segformer','architecture':'segformer','encoder':'mit_b2','seed':cfg['seed'],
      'normalization':profile['preprocessing'],'initialization':'imagenet_pretrained_encoder','encoder_weights_sha256':w['sha256'],
      'valid_policy':'edge_connected_black_4_neighbors_keep_positive_v1','manifest_sha256':data.manifest_sha256,
      'augmentation':cfg['augmentation'],'training_mode':'smoke_one_update','profile_sha256':sha(profile_path)}
  torch.save({'model':model.state_dict(),'optimizer':opt.state_dict(),'config':cpconfig,'successful_updates':1,'weight_provenance':provenance},checkpoint)
  record.update(configuration=cfg,profile=str(profile_path.relative_to(ROOT)),profile_sha256=sha(profile_path),manifest_sha256=data.manifest_sha256,
      initialization={'encoder':provenance,'decoder':'random','segmentation_head':'random'},preprocessing=profile['preprocessing'],
      smp_version=smp.__version__,torch_version=torch.__version__,cuda_version=torch.version.cuda,
      shape={'input':list(x.shape),'target':list(y.shape),'valid_mask':list(v.shape),'output':list(logits.shape),**shapes,
             'output_restoration':'SMP segmentation head bilinear upsampling scale factor 4; label/validity kept at original grid'},
      augmentation_checks=align,valid_pixels=int(v.sum()),excluded_pixels=int((~v).sum()),loss=float(loss.detach().cpu()),
      masked_loss_ignores_modified_invalid_logits=True,gradients_finite=True,encoder_parameter_updated=name,checkpoint_sha256=sha(checkpoint))
  del before,param,grads,candidates,model,opt,x,y,v,logits,loss,original,modified,changed,testmask
  torch.cuda.empty_cache()
  row=data.rows[idx[0]];erow={'source':row['source'],'component':'training_smoke_only','grid_row':0,'grid_col':0,
      'img_path':str((ROOT/row['img_path']).resolve()),'mask_path':str((ROOT/row['mask_path']).resolve()),'img_sha256':row['img_sha256'],'mask_sha256':row['mask_sha256']}
  manifest=output/'evaluation_train_tile.csv'
  with manifest.open('x',newline='') as f:writer=csv.DictWriter(f,fieldnames=erow);writer.writeheader();writer.writerow(erow)
  run={'id':'smoke','configuration':'smoke','seed':cfg['seed'],'checkpoint_sha256':sha(checkpoint),'model':{'architecture':'segformer','encoder':'mit_b2'}}
  protocol={'schema_version':1,'approved_for_evaluation':True,'scope':'single A_N training tile engineering smoke only','manifest':str(manifest),'manifest_sha256':sha(manifest),
      'runs':[run],'tile_size':512,'grid_step':256,'valid_policy':'valid_mask_v1','threshold':0.5,'max_mosaic_pixels':512*512,
      'block_side_pixels':512,'boundary_tolerance_pixels':2,'bootstrap_replicates':10,'bootstrap_seed':17}
  protocol_path=output/'evaluation_protocol.json';write(protocol_path,protocol)
  captured={};original_load=generic.load_evaluation_checkpoint
  def capture(*args,**kwargs):
   m,pre=original_load(*args,**kwargs);captured.update(model=m,before={k:v.detach().cpu().clone() for k,v in m.state_dict().items()},preprocessing=pre);return m,pre
  generic.load_evaluation_checkpoint=capture
  try:result=generic.evaluate_checkpoints(protocol_path,sha(protocol_path),{'smoke':checkpoint},output/'evaluation','cuda:0')
  finally:generic.load_evaluation_checkpoint=original_load
  same=all(torch.equal(t.cpu(),captured['before'][k]) for k,t in captured['model'].state_dict().items())
  if not same or captured['preprocessing']!=profile['preprocessing'] or result['status']!='completed':raise ValueError('Evaluation changed state or preprocessing')
  record.update(status='completed',generic_evaluation={'status':'passed','scope':'one A_N train tile only; metric not a formal result',
       'preprocessing_from_checkpoint':True,'parameters_and_buffers_unchanged':same},finished_utc=datetime.now(timezone.utc).isoformat(),
       source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),ROOT/'src/models/segformer.py',ROOT/'src/metrics/checkpoint_evaluation.py',ROOT/'src/data/e2_training_v1.py',ROOT/'src/data/preprocessing.py']})
  write(output/'run.json',record);print('COMPLETED',json.dumps({'loss':record['loss'],'shape':record['shape'],'valid_pixels':record['valid_pixels'],'excluded_pixels':record['excluded_pixels'],'encoder_updated':name,'evaluation_state_unchanged':same}),flush=True)
 except BaseException as e:
  record.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'run.json',record);print('FAILED',record['error'],flush=True);raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True,type=Path);main(p.parse_args().output_dir)
