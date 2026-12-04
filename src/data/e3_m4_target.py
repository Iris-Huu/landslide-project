"""M4 target views: original RGB/valid plus synchronized student geometry."""
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.e3_training_v1 import E3UnlabeledTargetDataset
from src.data.geometric_augmentation import sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8

class M4TargetDataset(Dataset):
 def __init__(self,profile,augmentation,seed):
  self.base=E3UnlabeledTargetDataset(profile,augmentation,seed)
 def __len__(self):return len(self.base)
 def set_epoch(self,epoch):self.base.set_epoch(epoch)
 def __getitem__(self,index):
  b=self.base;rgb,valid=b.read_raw(index);params=(False,False,0)
  if b.augmentation:
   if b.epoch is None:raise ValueError('Set epoch before augmented loading')
   params=sample_geometry(b.seed,b.epoch,index)
  image=rgb;view_valid=valid
  if params[0]:image=np.flip(image,-1);view_valid=np.flip(view_valid,-1)
  if params[1]:image=np.flip(image,-2);view_valid=np.flip(view_valid,-2)
  if params[2]:image=np.rot90(image,params[2],axes=(-2,-1));view_valid=np.rot90(view_valid,params[2],axes=(-2,-1))
  return {'image':torch.from_numpy(preprocess_rgb_uint8(image.copy(),b.preprocessing).copy()),
   'valid':torch.from_numpy(view_valid.copy()).unsqueeze(0),'teacher_image':torch.from_numpy(preprocess_rgb_uint8(rgb.copy(),b.preprocessing).copy()),
   'raw_rgb':torch.from_numpy(rgb.copy()),'raw_valid':torch.from_numpy(valid.copy()).unsqueeze(0),
   'geometry':torch.tensor([int(params[0]),int(params[1]),params[2]],dtype=torch.int64),
   'sample_id':'Moxitaidi_UAV_0.6m/'+b.rows[index]['filename'],'index':index}
