"""Optional valid-only RGB histogram matching for E3 labeled source data."""
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.e3_training_v1 import E3LabeledSourceDataset,E3UnlabeledTargetDataset,ROOT
from src.data.geometric_augmentation import apply_geometry,sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile

CONFIG=ROOT/'configs/protocols/current/e3_m2_histogram_match_v1.json'

def select_reference_index(seed,epoch,source_index,count):
 if any(not isinstance(x,int) or x<0 for x in (seed,source_index)) or not isinstance(epoch,int) or epoch<1 or not isinstance(count,int) or count<1:raise ValueError('Invalid reference selection parameters')
 return int(np.random.default_rng(np.random.SeedSequence([seed,epoch,source_index])).integers(0,count))

def empirical_cdf_match(source,source_valid,reference,reference_valid):
 """Return uint8 CHW; use only valid pixels, preserving every invalid source pixel."""
 source=np.asarray(source);reference=np.asarray(reference);sv=np.asarray(source_valid);rv=np.asarray(reference_valid)
 if source.dtype!=np.uint8 or reference.dtype!=np.uint8 or source.ndim!=3 or reference.ndim!=3 or source.shape[0]!=3 or reference.shape[0]!=3:raise ValueError('RGB uint8 CHW inputs required')
 if sv.dtype!=np.bool_ or rv.dtype!=np.bool_ or source.shape[1:]!=sv.shape or reference.shape[1:]!=rv.shape:raise ValueError('Matching boolean valid masks required')
 out=source.copy()
 if not sv.any() or not rv.any():
  reason='empty_source_validity' if not sv.any() else 'empty_reference_validity'
  return out,{'status':'identity','reason':reason,'channel_status':['identity']*3}
 statuses=[]
 for channel in range(3):
  src=source[channel][sv];ref=reference[channel][rv]
  sc=np.bincount(src,minlength=256);rc=np.bincount(ref,minlength=256)
  si=np.flatnonzero(sc);ri=np.flatnonzero(rc)
  if len(si)==1 or len(ri)==1:
   statuses.append('identity_constant_source' if len(si)==1 else 'identity_constant_reference');continue
  scdf=np.cumsum(sc[si],dtype=np.float64)/len(src);rcdf=np.cumsum(rc[ri],dtype=np.float64)/len(ref)
  mapped=np.clip(np.rint(np.interp(scdf,rcdf,ri)),0,255).astype(np.uint8)
  lut=np.arange(256,dtype=np.uint8);lut[si]=mapped;out[channel][sv]=lut[src];statuses.append('matched')
 return out,{'status':'matched' if 'matched' in statuses else 'identity','channel_status':statuses}

class E3M2LabeledSourceDataset(Dataset):
 """Disabled delegates exactly to E3 source; enabled matches then augments/normalizes."""
 def __init__(self,profile_path,augmentation=None,seed=17,config_path=CONFIG):
  self.config=json.loads(Path(config_path).read_text());self.enabled=self.config.get('enabled')
  if type(self.enabled) is not bool or self.config.get('method')!='per-channel empirical CDF matching':raise ValueError('Invalid M2 config')
  self.base=E3LabeledSourceDataset(profile_path,augmentation,seed);self.seed=seed;self.epoch=None
  self.reference_seed=self.config.get('reference_seed')
  if not isinstance(self.reference_seed,int) or self.reference_seed<0:raise ValueError('Invalid reference seed')
  self.target=E3UnlabeledTargetDataset(profile_path,None,seed) if self.enabled else None
 def __len__(self):return len(self.base)
 def set_epoch(self,epoch):
  self.base.set_epoch(epoch);self.epoch=epoch
 def __getitem__(self,index):
  if not self.enabled:return self.base[index]
  if self.epoch is None:raise ValueError('Set epoch before matching')
  source=self.base.data;row=source.rows[index];image,label,valid=read_tile(row,ROOT,512)
  target_index=select_reference_index(self.reference_seed,self.epoch,index,len(self.target))
  ref,refvalid=self.target.read_raw(target_index,allow_empty=True)
  image,match=empirical_cdf_match(image,valid,ref,refvalid)
  params=(False,False,0)
  if source.augmentation:
   params=sample_geometry(self.seed,self.epoch,index);image,label,valid=apply_geometry(image,label,valid,*params)
  normalized=preprocess_rgb_uint8(image.copy(),source.normalization)
  return {'image':torch.from_numpy(normalized.copy()),'label':torch.from_numpy(label.copy()).unsqueeze(0).float(),
          'valid':torch.from_numpy(valid.copy()).unsqueeze(0),'sample_id':row['source']+'/'+row['filename'],'index':index,
          'matching':{'status':match['status'],'reason':match.get('reason','none'),'channel_status':match['channel_status'],'reference_id':'Moxitaidi_UAV_0.6m/'+self.target.rows[target_index]['filename'],
                      'reference_index':target_index,'geometry':torch.tensor([int(params[0]),int(params[1]),params[2]],dtype=torch.int64)}}
