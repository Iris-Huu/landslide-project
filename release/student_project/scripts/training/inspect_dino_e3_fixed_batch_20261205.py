"""Read-only fixed training-sample diagnostics. No validation/test or updates."""
import csv, hashlib, json, random
from pathlib import Path
import numpy as np, rasterio, torch
from torch.utils.data import default_collate
from src.data.e2_training_v1 import ROOT,E2TrainingDataset
from src.data.e3_training_v1 import E3UnlabeledTargetDataset
from src.data.e3_m2_histogram import empirical_cdf_match,select_reference_index
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.models.dinov3_segmentation import build_local_dinov3
from src.metrics.checkpoint_evaluation import read_tile
from src.data.preprocessing import preprocess_rgb_uint8

OUT=ROOT/'experiments/dino_e3_fixed_batch_diagnostics_20261205';old=ROOT/'experiments/dino_lvd_an237_seed17_development_400_v1';identity='RGB uint8 / 255';registry=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def statistics(p):
 return {'min':float(p.min()),'max':float(p.max()),'mean':float(p.mean()),'quantiles':{str(q):float(np.quantile(p,q)) for q in (0,.01,.1,.25,.5,.75,.9,.99,1)},'positive_fraction_0_5':float((p>=.5).mean())}
def main():
 torch.set_num_threads(4);torch.manual_seed(17);torch.cuda.manual_seed_all(17);random.seed(17);np.random.seed(17)
 ds=E2TrainingDataset(registry,'A',identity,BASIC_GEOMETRY,17);idx=np.random.default_rng(17).permutation(len(ds))[:4].tolist();ds.set_epoch(1)
 x,y,v=default_collate([ds[i] for i in idx]); counts={'positive':int(((y==1)&v).sum()),'valid':int(v.sum()),'invalid':int((~v).sum()),'label_values':torch.unique(y).tolist()}
 color=[]
 for i in idx:
  r=ds.rows[i]
  with rasterio.open(ROOT/r['img_path']) as im: color.append({'filename':r['filename'],'color_interpretation':[str(c) for c in im.colorinterp]})
 model=build_local_dinov3(ROOT/'weights/dinov3/dinov3-vitl16-pretrain-lvd1689m').cuda();initial={k:t.detach().cpu().clone() for k,t in model.head.state_dict().items()};model.train()
 output={'scope':'DINO first seed17 four A_N train images epoch 1, same augmentation; M2 first four D237 sources epoch 1; no validation/test, no model updates','dino':{'indices':idx,'samples':[ds.rows[i]['filename'] for i in idx],'rgb_interpretation':color,'ground_truth':counts,'encoder_frozen':all(not p.requires_grad for p in model.encoder.parameters()),'encoder_eval_after_train':not model.encoder.training,'head_initialization':'same seed17 and model construction as actual run','endpoints':{}},'m2':[]}
 for step in (200,400):
  cp=torch.load(old/f'checkpoint_{step}.pt',map_location='cpu',weights_only=False);model.head.load_state_dict(cp['head']);model.eval()
  with torch.no_grad():logits=model(x.cuda());probs=torch.sigmoid(logits).cpu(); yy=y.bool();keep=v.bool();pred=probs>=.5
  validprobs=probs[keep].numpy(); rec={'logits_min':float(logits.min()),'logits_max':float(logits.max()),'probabilities_valid':statistics(validprobs),'probabilities_true_positive':statistics(probs[keep&yy].numpy()) if (keep&yy).any() else None,'probabilities_true_negative':statistics(probs[keep&~yy].numpy()),'tp':int((pred&yy&keep).sum()),'fp':int((pred&~yy&keep).sum()),'fn':int((~pred&yy&keep).sum()),'tn':int((~pred&~yy&keep).sum()),'head_l2_change_from_initial':sum(float((initial[k]-cp['head'][k]).square().sum()) for k in initial)**.5,'head_l2_from_200':None,'optimizer_param_groups':len(cp['optimizer']['param_groups']),'optimizer_param_count':sum(len(z['params']) for z in cp['optimizer']['param_groups']),'optimizer_steps':[float(z['step']) for z in cp['optimizer']['state'].values()]}
  if step==200:head200={k:t.clone() for k,t in cp['head'].items()}
  else:rec['head_l2_from_200']=sum(float((head200[k]-cp['head'][k]).square().sum()) for k in head200)**.5
  output['dino']['endpoints'][str(step)]=rec
 # E3 style samples: only the image-only target interface, no A mask reading.
 src=E2TrainingDataset(registry,'D',identity,None,17);target=E3UnlabeledTargetDataset('configs/protocols/current/uav_a_resnet50_imagenet_v1.json',None,17)
 profile=json.loads((ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json').read_text())['preprocessing']
 for i in range(4):
  img,label,valid=read_tile(src.rows[i],ROOT,512);refid=select_reference_index(17,1,i,len(target));ref,rv=target.read_raw(refid,allow_empty=True);matched,meta=empirical_cdf_match(img,valid,ref,rv)
  change=matched.astype(np.int16)-img.astype(np.int16);delta=change[:,valid]
  output['m2'].append({'source':src.rows[i]['source']+'/'+src.rows[i]['filename'],'reference':target.rows[refid]['filename'],'reference_index':refid,'valid':int(valid.sum()),'reference_valid':int(rv.sum()),'matching':meta,'input_range':[int(img.min()),int(img.max())],'output_range':[int(matched.min()),int(matched.max())],'mean_abs_delta_per_channel':[float(np.abs(a).mean()) for a in delta],'mean_signed_delta_per_channel':[float(a.mean()) for a in delta],'unchanged_invalid':bool(np.array_equal(matched[:,~valid],img[:,~valid])),'normalized_range':[float(preprocess_rgb_uint8(matched,profile).min()),float(preprocess_rgb_uint8(matched,profile).max())]})
 output['provenance']={'dino_checkpoints_sha256':{str(n):sha(old/f'checkpoint_{n}.pt') for n in (200,400)},'script_sha256':sha(__file__),'test_access':False,'m2_target_labels_read':False,'not_inference_on_validation':True,'limitation':'Four nonrandom training samples; cannot estimate global distribution or match quality'}
 (OUT/'diagnostics.json').write_text(json.dumps(output,indent=2,ensure_ascii=False)+'\n');print(json.dumps(output,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
