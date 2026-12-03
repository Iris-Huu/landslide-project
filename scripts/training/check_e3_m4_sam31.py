"""SAM 3.1 eight fixed-image interface check; no target labels or test data."""
import json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import rasterio,torch
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.preprocessing import preprocess_rgb_uint8
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import initialize_student_from_d
from src.training.e3_sam2_refinement import refine
from src.training.e3_sam31_box_adapter import Sam31BoxAdapter
from src.training.e3_sam31_checkpoint import complete_rope_state
from src.training.e3_sam31_session import fix_session_init_compatibility
from src.data_audit.e2_common import sha
PROFILE='configs/protocols/current/uav_a_resnet50_imagenet_v1.json'

def write(path,obj):
 p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n');q.replace(p)
from sam3.model_builder import build_sam3_multiplex_video_predictor
ASSET=Path('/root/autodl-tmp/sam3_m4_assets');OUT=ROOT/'experiments/e3_m4_sam31_smoke_v1';CONFIG=ROOT/'configs/protocols/current/e3_m4_sam31_box_candidate_v1.json'

def main():
 c=json.loads(CONFIG.read_text());weights=ASSET/c['checkpoint'];repo=ASSET/'sam3'
 if not weights.is_file():raise FileNotFoundError('SAM 3.1 checkpoint unavailable')
 if weights.stat().st_size!=c['checkpoint_size_bytes'] or sha(weights)!=c['official_sha256_expected']:raise ValueError('SAM 3.1 weight size/SHA mismatch')
 if sha(ROOT/'src/training/e3_sam2_refinement.py')!=c['refinement_sha256'] or sha(ROOT/'src/training/e3_sam31_box_adapter.py')!=c['sam_adapter_sha256']:raise ValueError('Refinement source hash mismatch')
 rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 if rev!=c['official_code_commit'] or sha(ROOT/c['teacher_checkpoint'])!=c['teacher_sha256']:raise ValueError('Model source or teacher hash mismatch')
 ds=E3UnlabeledTargetDataset(PROFILE,None,17)
 if ds.manifest_sha256!=c['target_manifest_sha256'] or len(c['selected'])!=8:raise ValueError('Target manifest mismatch')
 for z in c['selected']:
  if ds.rows[z['index']]['filename']!=z['filename'] or ds.rows[z['index']]['img_sha256']!=z['image_sha256']:raise ValueError('Fixed target selection mismatch')
 allowed={str((ROOT/ds.rows[z['index']]['img_path']).resolve()) for z in c['selected']};rawroot=(ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m').resolve();realopen=rasterio.open;access={'image_opens':0,'denied':0,'probe':False}
 def guarded(path,*args,**kw):
  p=str(Path(path).resolve())
  if p not in allowed:access['denied']+=1;raise PermissionError('Blocked raster '+p)
  access['image_opens']+=1;return realopen(path,*args,**kw)
 rasterio.open=guarded
 def audit(event,args):
  if event!='open' or not args or not isinstance(args[0],(str,bytes,Path)):return
  p=Path(args[0]).resolve()
  if rawroot in p.parents and str(p) not in allowed:access['denied']+=1;raise PermissionError('Blocked target nonselected image or mask')
 sys.addaudithook(audit)
 try:rasterio.open(rawroot/'mask'/c['selected'][0]['filename'])
 except PermissionError:access['probe']=True
 else:raise RuntimeError('Mask guard failed')
 torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats();start=time.perf_counter()
 teacher,_=build_deeplabv3plus('resnet50');initialize_student_from_d(teacher,ROOT/c['teacher_checkpoint'],c['teacher_sha256'],'DeepLabV3Plus');teacher.cuda().eval().requires_grad_(False)
 loads=[];original_load=torch.nn.Module.load_state_dict
 def guarded_load(module,state,*args,**kwargs):
  if module.__class__.__name__!='Sam3MultiplexTrackingWithInteractivity':return original_load(module,state,*args,**kwargs)
  augmented,derived=complete_rope_state(module,state)
  result=original_load(module,augmented,strict=True)
  actual=module.state_dict();unequal=[]
  for name,value in augmented.items():
   if not torch.equal(actual[name].detach().cpu(),value.detach().cpu()):unequal.append(name)
  report={'original_missing_derived_buffers':derived,'original_unexpected':[],'loaded_original_keys':len(state),'verified_keys':len(augmented),'unequal_keys':unequal,'final_missing':list(result.missing_keys),'final_unexpected':list(result.unexpected_keys)}
  write(OUT/'load_key_audit_verified.json',report);loads.append(report)
  if unequal or result.missing_keys or result.unexpected_keys:raise ValueError('SAM3.1 checkpoint value mismatch')
  return result
 torch.nn.Module.load_state_dict=guarded_load
 try:predictor=build_sam3_multiplex_video_predictor(checkpoint_path=str(weights),compile=False,use_fa3=False)
 finally:torch.nn.Module.load_state_dict=original_load
 if len(loads)!=1:raise RuntimeError('Could not verify SAM checkpoint loading')
 session_compatibility=fix_session_init_compatibility(predictor);sam=predictor.model;sam.eval().requires_grad_(False);tb={k:v.clone() for k,v in teacher.named_buffers()};sb={k:v.clone() for k,v in sam.named_buffers()}
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 from matplotlib.patches import Rectangle
 records=[]
 for j,z in enumerate(c['selected']):
  t=time.perf_counter();rgb,valid=ds.read_raw(z['index']);x=torch.from_numpy(preprocess_rgb_uint8(rgb.copy(),ds.preprocessing)).unsqueeze(0).cuda()
  with torch.inference_mode():
   prob=teacher(x).sigmoid()[0,0].cpu().numpy();adapter=Sam31BoxAdapter(predictor,np.transpose(rgb,(1,2,0)).copy());all_masks=[]
   def predict(box):
    masks,scores=adapter(box);all_masks.append(masks);return masks,scores
   try:result=refine(prob,valid,predict,tau=c['tau_iou'],min_area=c['min_component_pixels'],enabled=True)
   finally:adapter.close()
  sam_visual=np.zeros(valid.shape,dtype=bool)
  for masks,r in zip(all_masks,result['records']):
   if 'selected_candidate_index' in r:sam_visual |= masks[r['selected_candidate_index']]
  rec={'index':z['index'],'filename':z['filename'],'valid_pixels':int(valid.sum()),'teacher_components':result['teacher_components'],'valid_boxes':result['boxes'],'sam_candidate_masks':result['candidate_masks'],'accepted':sum(r['status']=='accepted' for r in result['records']),'rejected':sum(r['status']!='accepted' for r in result['records']),'teacher_positive_pixels':int(((prob>=.5)&valid).sum()),'refined_positive_pixels':int(result['mask'].sum()),'loss_valid_pixels':int(result['loss_valid'].sum()),'ignored_pixels':result['ignored_pixels'],'small_pixels':result['small_pixels'],'conflict_pixels':result['conflict_pixels'],'seconds':time.perf_counter()-t,'components':result['records']};records.append(rec);write(OUT/'per_image.json',{'images':records,'access':access})
  fig,ax=plt.subplots(1,5,figsize=(20,4));ax[0].imshow(np.transpose(rgb,(1,2,0)));ax[0].set_title('Input RGB');ax[1].imshow((prob>=.5)&valid,cmap='gray');ax[1].set_title('Teacher & prompts')
  for r in result['records']:
   x1,y1,x2,y2=r['bbox_xyxy'];ax[1].add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor='red',linewidth=1))
  ax[2].imshow(sam_visual,cmap='gray');ax[2].set_title('Selected SAM masks');ax[3].imshow(result['mask'],cmap='gray');ax[3].set_title('Final pseudo-positive');ax[4].imshow(valid&~result['loss_valid'],cmap='gray');ax[4].set_title('Ignored valid pixels')
  for a in ax:a.axis('off')
  fig.tight_layout();fig.savefig(OUT/f'example_{j+1:02d}.png',dpi=100);plt.close(fig);print('IMAGE',j+1,'boxes',rec['valid_boxes'],'accepted',rec['accepted'],flush=True)
 if not all(torch.equal(v,tb[k]) for k,v in teacher.named_buffers()) or not all(torch.equal(v,sb[k]) for k,v in sam.named_buffers()):raise RuntimeError('Inference changed model buffers')
 if teacher.training or sam.training or any(p.requires_grad or p.grad is not None for p in sam.parameters()):raise RuntimeError('Model freeze violated')
 rows=[x for r in records for x in r['components']];ious=[x['iou'] for x in rows if x['iou'] is not None]
 area=[x['sam_area']-x['teacher_area'] for x in rows if x['iou'] is not None]
 summary={'status':'completed','config_sha256':sha(CONFIG),'checkpoint_sha256':sha(weights),'code_commit':rev,'images':len(records),'teacher_components':sum(r['teacher_components'] for r in records),'valid_boxes':sum(r['valid_boxes'] for r in records),'candidate_masks':sum(r['sam_candidate_masks'] for r in records),'accepted':sum(r['accepted'] for r in records),'rejected':sum(r['rejected'] for r in records),'iou_quantiles':[float(x) for x in np.quantile(ious,[0,.25,.5,.75,1])] if ious else None,'area_change_quantiles':[float(x) for x in np.quantile(area,[0,.25,.5,.75,1])] if area else None,'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'frozen_eval_no_grad':True,'buffers_unchanged':True,'access':access,'torch_version':torch.__version__,'device':torch.cuda.get_device_name(0),'load_check':loads,'session_compatibility':session_compatibility,'attention_backend':'official use_fa3=False PyTorch fallback','limitations':['teacher agreement is not accuracy','no boxes means missing objects cannot be recovered','candidate count varies by official SAM 3.1 interface']};write(OUT/'summary.json',summary);print('ALL_COMPLETED',json.dumps(summary),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
