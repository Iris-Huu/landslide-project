"""E3 D237 labeled source and A484 strictly image-only target data interfaces."""
import csv,json
from pathlib import Path
import numpy as np
import rasterio
from rasterio.enums import ColorInterp
import torch
from torch.utils.data import Dataset
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.geometric_augmentation import sample_geometry,validate_augmentation
from src.data.inference_validity import inference_valid_mask
from src.data.preprocessing import canonical_preprocessing,preprocess_rgb_uint8
from src.data_audit.e2_common import sha

ROOT=Path(__file__).resolve().parents[2]
CONFIG=ROOT/'configs/protocols/current/e3_d237_a484_unlabeled_data_v1.json'
TARGET_DIR=(ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img').resolve()

def _config():
 c=json.loads(CONFIG.read_text())
 if c.get('status')!='data_interface_preparation_only_no_adaptation_training' or c.get('source_unit')!='D' or c.get('target_count')!=484:raise ValueError('Unexpected E3 data protocol')
 return c

def _preprocessing(config,profile_path):
 name=str(profile_path)
 if name not in config['normalization_profiles']:raise ValueError('Unregistered model preprocessing profile')
 return canonical_preprocessing(json.loads((ROOT/name).read_text())['preprocessing'])

class E3UnlabeledTargetDataset(Dataset):
 """Return image, label-free validity, ID and geometry; no mask path or label."""
 def __init__(self,profile_path,augmentation=None,seed=17):
  c=_config();manifest=ROOT/c['target_manifest'];split=ROOT/c['target_membership_frozen_split']
  if sha(manifest)!=c['target_manifest_sha256'] or sha(split)!=c['target_membership_frozen_split_sha256']:raise ValueError('E3 target manifest/split hash mismatch')
  with manifest.open(newline='',encoding='utf-8-sig') as f:
   reader=csv.DictReader(f)
   if reader.fieldnames!=['filename','img_path','img_sha256','component','grid_row','grid_col']:raise ValueError('Unexpected target manifest fields')
   self.rows=list(reader)
  with split.open(newline='',encoding='utf-8-sig') as f:
   frozen={r['filename'] for r in csv.DictReader(f) if r['split_v1']=='train'}
  if len(self.rows)!=484 or len(frozen)!=484 or {r['filename'] for r in self.rows}!=frozen or len({r['filename'] for r in self.rows})!=484:raise ValueError('Target membership differs from frozen A training pool')
  for row in self.rows:
   name=row['filename'];expected=(TARGET_DIR/name).resolve();actual=(ROOT/row['img_path']).resolve()
   if Path(name).name!=name or expected.parent!=TARGET_DIR or actual!=expected or row['component']!='2' or len(row['img_sha256'])!=64:raise ValueError('Target image path outside frozen train pool')
  self._allowed={r['filename']:((ROOT/r['img_path']).resolve(),r['img_sha256']) for r in self.rows}
  self.preprocessing=_preprocessing(c,profile_path);self.augmentation=validate_augmentation(augmentation)
  if not isinstance(seed,int) or seed<0:raise ValueError('Invalid augmentation seed')
  self.seed=seed;self.epoch=None;self.manifest_sha256=c['target_manifest_sha256']
 def __len__(self):return len(self.rows)
 def set_epoch(self,epoch):
  if not isinstance(epoch,int) or epoch<1:raise ValueError('Positive epoch required')
  self.epoch=epoch
 def read_raw(self,index,*,allow_empty=False):
  """Return verified unnormalized RGB and label-free validity for one target image."""
  row=self.rows[index];path=(ROOT/row['img_path']).resolve()
  if path.parent!=TARGET_DIR or path.name!=row['filename'] or self._allowed.get(row['filename'])!=(path,row['img_sha256']):raise ValueError('Target image path escaped allowlist')
  if sha(path)!=row['img_sha256']:raise ValueError('Target training image SHA256 mismatch')
  with rasterio.Env(GDAL_PAM_ENABLED='NO'):
   with rasterio.open(path) as ds:
    if ds.count!=3 or any(d!='uint8' for d in ds.dtypes) or ds.colorinterp!=(ColorInterp.red,ColorInterp.green,ColorInterp.blue):raise ValueError('Target RGB uint8 required')
    rgb=ds.read()
  if rgb.shape!=(3,512,512):raise ValueError('Target tile must be 512x512')
  valid=inference_valid_mask(rgb)
  if not valid.any() and not allow_empty:raise ValueError('Target tile has no valid pixels')
  return rgb,valid
 def __getitem__(self,index):
  row=self.rows[index];rgb,valid=self.read_raw(index)
  params=(False,False,0)
  if self.augmentation:
   if self.epoch is None:raise ValueError('Set epoch before augmented loading')
   params=sample_geometry(self.seed,self.epoch,index)
   if params[0]:rgb=np.flip(rgb,axis=-1);valid=np.flip(valid,axis=-1)
   if params[1]:rgb=np.flip(rgb,axis=-2);valid=np.flip(valid,axis=-2)
   if params[2]:rgb=np.rot90(rgb,params[2],axes=(-2,-1));valid=np.rot90(valid,params[2],axes=(-2,-1))
  image=preprocess_rgb_uint8(rgb.copy(),self.preprocessing)
  return {'image':torch.from_numpy(image.copy()),'valid':torch.from_numpy(valid.copy()).unsqueeze(0),
          'sample_id':'Moxitaidi_UAV_0.6m/'+row['filename'],'index':index,
          'geometry':torch.tensor([int(params[0]),int(params[1]),params[2]],dtype=torch.int64)}

class E3LabeledSourceDataset(Dataset):
 """Wrap the adopted D237 source without changing its mask or NoData policy."""
 def __init__(self,profile_path,augmentation=None,seed=17):
  c=_config();registry=ROOT/c['source_registry']
  if sha(registry)!=c['source_registry_sha256']:raise ValueError('Source registry hash mismatch')
  self.data=E2TrainingDataset(registry,'D',_preprocessing(c,profile_path),augmentation,seed)
  if self.data.manifest_sha256!=c['source_manifest']['sha256'] or len(self.data)!=237:raise ValueError('D237 source manifest mismatch')
 def __len__(self):return len(self.data)
 def set_epoch(self,epoch):self.data.set_epoch(epoch)
 def __getitem__(self,index):
  image,label,valid=self.data[index];sample=self.data.samples[index]
  return {'image':image,'label':label,'valid':valid,'sample_id':sample.source+'/'+sample.filename,'index':index}
