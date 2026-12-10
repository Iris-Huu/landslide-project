import builtins,copy,io,os,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rasterio
import torch
from torch.utils.data import DataLoader
from src.data.e3_training_v1 import E3UnlabeledTargetDataset,E3LabeledSourceDataset,ROOT,TARGET_DIR
from src.data.geometric_augmentation import BASIC_GEOMETRY,sample_geometry
from src.data.inference_validity import inference_valid_mask
from src.data.preprocessing import preprocess_rgb_uint8

PROFILE='configs/protocols/current/segformer_mit_b2_imagenet_v1.json'

class E3TargetAccessTest(unittest.TestCase):
 def test_validity_rgb_only(self):
  image=np.full((3,5,5),255,dtype=np.uint8);image[:,0,0]=0;image[:,1,0]=0;image[:,3,3]=0
  valid=inference_valid_mask(image)
  self.assertFalse(valid[0,0]);self.assertFalse(valid[1,0]);self.assertTrue(valid[3,3]);self.assertTrue(valid[4,4])
  with self.assertRaises(TypeError):inference_valid_mask(image,np.zeros((5,5)))
 def test_target_read_allowlist_augmentation_and_source_target_batches(self):
  torch.set_num_threads(2)
  target=E3UnlabeledTargetDataset(PROFILE,BASIC_GEOMETRY,17);target.set_epoch(1)
  self.assertEqual(len(target),484);self.assertEqual(len(target._allowed),484)
  self.assertTrue(all('mask' not in k and 'label' not in k for k in target.rows[0]))
  allowed={str(p) for p,h in target._allowed.values()};seen=[]
  real_rasterio_open=rasterio.open;real_builtin_open=builtins.open;real_io_open=io.open;real_os_open=os.open
  def audit_path(path):
   if isinstance(path,(str,bytes,os.PathLike)):
    p=Path(os.fsdecode(path)).resolve();s=str(p)
    if '/data/raw/CAS/Moxitaidi_UAV_0.6m/' in s:
     if s not in allowed:raise AssertionError('Forbidden target raw data access: '+s)
     seen.append(s)
  def rio_guard(path,*a,**k):audit_path(path);return real_rasterio_open(path,*a,**k)
  def builtin_guard(path,*a,**k):audit_path(path);return real_builtin_open(path,*a,**k)
  def io_guard(path,*a,**k):audit_path(path);return real_io_open(path,*a,**k)
  def os_guard(path,*a,**k):audit_path(path);return real_os_open(path,*a,**k)
  with patch('rasterio.open',side_effect=rio_guard),patch('builtins.open',side_effect=builtin_guard),patch('io.open',side_effect=io_guard),patch('os.open',side_effect=os_guard),patch('src.data.nodata_v1.valid_mask_v1',side_effect=AssertionError('label-assisted rule forbidden')),patch('src.data.e2_training_v1.read_tile',side_effect=AssertionError('labeled tile loader forbidden')):
   a,b=target[0],target[1]
  self.assertTrue(seen);self.assertTrue(set(seen)<=allowed)
  self.assertEqual(set(a),{'image','valid','sample_id','index','geometry'});self.assertEqual(tuple(a['image'].shape),(3,512,512));self.assertEqual(tuple(a['valid'].shape),(1,512,512));self.assertEqual(a['valid'].dtype,torch.bool)
  with rasterio.open(TARGET_DIR/target.rows[0]['filename']) as ds:raw=ds.read()
  valid=inference_valid_mask(raw);h,v,k=sample_geometry(17,1,0)
  if h:raw=np.flip(raw,axis=-1);valid=np.flip(valid,axis=-1)
  if v:raw=np.flip(raw,axis=-2);valid=np.flip(valid,axis=-2)
  if k:raw=np.rot90(raw,k,axes=(-2,-1));valid=np.rot90(valid,k,axes=(-2,-1))
  self.assertTrue(torch.equal(a['image'],torch.from_numpy(preprocess_rgb_uint8(raw.copy(),target.preprocessing).copy())))
  self.assertTrue(torch.equal(a['valid'],torch.from_numpy(valid.copy()).unsqueeze(0)))
  self.assertEqual(a['geometry'].tolist(),[int(h),int(v),k])
  original=copy.deepcopy(target.rows[0]);target.rows[0]['filename']='luding_UAV0846.tif';target.rows[0]['img_path']='data/raw/CAS/Moxitaidi_UAV_0.6m/img/luding_UAV0846.tif'
  with self.assertRaisesRegex(ValueError,'allowlist'):target[0]
  target.rows[0]=original
  source=E3LabeledSourceDataset(PROFILE,BASIC_GEOMETRY,17);source.set_epoch(1)
  sb=next(iter(DataLoader(source,batch_size=2,num_workers=0)));tb=next(iter(DataLoader(target,batch_size=2,num_workers=0)))
  self.assertEqual(len(source),237);self.assertEqual(tuple(sb['image'].shape),(2,3,512,512));self.assertEqual(tuple(sb['label'].shape),(2,1,512,512));self.assertEqual(tuple(sb['valid'].shape),(2,1,512,512))
  self.assertEqual(tuple(tb['image'].shape),(2,3,512,512));self.assertEqual(tuple(tb['valid'].shape),(2,1,512,512));self.assertNotIn('label',tb)
  self.assertEqual(sb['image'].device.type,'cpu');self.assertEqual(tb['image'].device.type,'cpu')

if __name__=='__main__':unittest.main()
