"""Eight preselected training-image SAM2.1 box refinement check, no target labels."""
import hashlib,json,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import rasterio,torch
from src.data.e3_training_v1 import ROOT,E3UnlabeledTargetDataset
from src.data.preprocessing import preprocess_rgb_uint8
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.e3_ema_self_training import initialize_student_from_d
from src.training.e3_sam2_refinement import refine
from src.data_audit.e2_common import sha
from scripts.training.run_e3_deeplab_development import PROFILE,write
from sam2.build_sam import build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor
ASSET=Path('/root/autodl-tmp/sam2_m4_assets');OUT=ROOT/'experiments/e3_m4_sam21_smoke_v1';CONFIG=ROOT/'configs/protocols/current/e3_m4_sam21_box_candidate_v1.json'

def main():
 c=json.loads(CONFIG.read_text());weights=ASSET/'sam2.1_hiera_large.pt';repo=ASSET/'sam2'
 if sha(weights)!=c['model_sha256_expected'] or sha(ROOT/'src/training/e3_sam2_refinement.py')!=c['source_code_sha256']:raise ValueError('Weight or code SHA mismatch')
 rev=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
 if rev!=c['official_repo_commit']:raise ValueError('SAM code commit mismatch')
 if sha(ROOT/c['teacher_checkpoint'])!=c['teacher_sha256']:raise ValueError('Teacher checkpoint mismatch')
 ds=E3UnlabeledTargetDataset(PROFILE,None,17)
 if ds.manifest_sha256!=c['target_manifest_sha256'] or len(c['selected'])!=8:raise ValueError('Target manifest mismatch')
 for z in c['selected']:
  if ds.rows[z['index']]['filename']!=z['filename'] or ds.rows[z['index']]['img_sha256']!=z['image_sha256']:raise ValueError('Preselected target changed')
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
 sam=build_sam2(c['sam_config'],str(weights),device='cuda',mode='eval',apply_postprocessing=False);sam.eval().requires_grad_(False);predictor=SAM2ImagePredictor(sam)
 tb={k:v.clone() for k,v in teacher.named_buffers()};sb={k:v.clone() for k,v in sam.named_buffers()}
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 records=[]
 for j,selected in enumerate(c['selected']):
  t=time.perf_counter();rgb,valid=ds.read_raw(selected['index']);x=torch.from_numpy(preprocess_rgb_uint8(rgb.copy(),ds.preprocessing)).unsqueeze(0).cuda()
  with torch.inference_mode():
   prob=teacher(x).sigmoid()[0,0].cpu().numpy();predictor.set_image(np.transpose(rgb,(1,2,0)).copy())
   def predict(box):
    masks,scores,_=predictor.predict(box=np.asarray(box,dtype=np.float32),multimask_output=True)
    return masks,scores
   result=refine(prob,valid,predict,tau=c['candidate_tau_iou'],min_area=c['min_component_pixels'],enabled=c['enabled'])
  rec={'index':selected['index'],'filename':selected['filename'],'valid_pixels':int(valid.sum()),'teacher_components':result['teacher_components'],'valid_boxes':result['boxes'],'sam_candidate_masks':result['candidate_masks'],'accepted':sum(r['status']=='accepted' for r in result['records']),'rejected':sum(r['status']!='accepted' for r in result['records']),'teacher_positive_pixels':int(((prob>=.5)&valid).sum()),'refined_positive_pixels':int(result['mask'].sum()),'loss_valid_pixels':int(result['loss_valid'].sum()),'ignored_pixels':result['ignored_pixels'],'small_pixels':result['small_pixels'],'conflict_pixels':result['conflict_pixels'],'seconds':time.perf_counter()-t,'components':result['records']}
  records.append(rec);write(OUT/'per_image.json',{'images':records,'access':access});print('IMAGE',j+1,'boxes',rec['valid_boxes'],'accepted',rec['accepted'],'rejected',rec['rejected'],flush=True)
  if j<2:
   fig,ax=plt.subplots(1,3,figsize=(12,4));ax[0].imshow(np.transpose(rgb,(1,2,0)));ax[0].set_title('Training RGB');ax[1].imshow((prob>=.5)&valid,cmap='gray');ax[1].set_title('Teacher p >= 0.5');ax[2].imshow(result['mask'],cmap='gray');ax[2].set_title('Accepted SAM positive')
   for a in ax:a.axis('off')
   fig.tight_layout();fig.savefig(OUT/f'example_{j+1}.png',dpi=100);plt.close(fig)
 if not all(torch.equal(v,tb[k]) for k,v in teacher.named_buffers()) or not all(torch.equal(v,sb[k]) for k,v in sam.named_buffers()):raise RuntimeError('Inference changed model buffers')
 if teacher.training or sam.training or any(p.requires_grad or p.grad is not None for p in sam.parameters()):raise RuntimeError('Model freeze violated')
 allrows=[x for r in records for x in r['components']];ious=[x['iou'] for x in allrows if x['iou'] is not None]
 area=[x['sam_area']-x['teacher_area'] for x in allrows if x['iou'] is not None]
 summary={'status':'completed','config_sha256':sha(CONFIG),'sam_source':'https://github.com/facebookresearch/sam2','sam_commit':rev,'sam_configuration':c['sam_config'],'sam_config_sha256':sha(repo/'sam2'/c['sam_config']),'weights_source':c['model_url'],'weights_sha256':sha(weights),'license':'Apache-2.0','torch':torch.__version__,'device':torch.cuda.get_device_name(0),'images':len(records),'teacher_components':sum(r['teacher_components'] for r in records),'valid_boxes':sum(r['valid_boxes'] for r in records),'candidate_masks':sum(r['sam_candidate_masks'] for r in records),'accepted':sum(r['accepted'] for r in records),'rejected':sum(r['rejected'] for r in records),'iou_quantiles':dict(zip(['min','q25','median','q75','max'],[float(x) for x in np.quantile(ious,[0,.25,.5,.75,1])])) if ious else None,'area_change_pixels_quantiles':dict(zip(['min','q25','median','q75','max'],[float(x) for x in np.quantile(area,[0,.25,.5,.75,1])])) if area else None,'teacher_positive_pixels':sum(r['teacher_positive_pixels'] for r in records),'refined_positive_pixels':sum(r['refined_positive_pixels'] for r in records),'seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'frozen_eval_no_grad':True,'buffers_unchanged':True,'access':access,'limitations':['No target labels; IoU compares SAM with teacher, not accuracy','Only teacher-proposed boxes; undetected events not recovered','tau=0.5 for interface check only']}
 write(OUT/'summary.json',summary);print('ALL_COMPLETED',json.dumps(summary),flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(OUT/'failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
