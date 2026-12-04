import builtins,io,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import rasterio,torch
from src.data.e3_m2_histogram import E3M2LabeledSourceDataset,empirical_cdf_match,select_reference_index,CONFIG
from src.data.e3_training_v1 import E3LabeledSourceDataset,ROOT
from src.data.geometric_augmentation import BASIC_GEOMETRY
PROFILE='configs/protocols/current/segformer_mit_b2_imagenet_v1.json'

class HistogramM2Test(unittest.TestCase):
 def test_valid_pixels_only_and_deterministic(self):
  source=np.array([[[0,10,20],[30,40,50]],[[5,15,25],[35,45,55]],[[9,19,29],[39,49,59]]],dtype=np.uint8)
  ref=np.array([[[15,30,60],[120,180,240]],[[20,40,80],[120,160,200]],[[10,60,90],[130,190,250]]],dtype=np.uint8)
  sv=np.array([[True,False,True],[True,True,False]]);rv=np.array([[True,True,False],[True,False,True]])
  before=source.copy();before_sv=sv.copy();a,info=empirical_cdf_match(source,sv,ref,rv);b,info2=empirical_cdf_match(source,sv,ref,rv)
  self.assertTrue(np.array_equal(a,b));self.assertEqual(info,info2);self.assertEqual(a.dtype,np.uint8);self.assertEqual(a.shape,source.shape);self.assertTrue(np.isfinite(a).all())
  self.assertTrue(np.array_equal(source,before));self.assertTrue(np.array_equal(sv,before_sv));self.assertTrue(np.array_equal(a[:,~sv],source[:,~sv]))
  s2=source.copy();s2[:,~sv]=255-s2[:,~sv];r2=ref.copy();r2[:,~rv]=255-r2[:,~rv]
  c,_=empirical_cdf_match(s2,sv,r2,rv);self.assertTrue(np.array_equal(a[:,sv],c[:,sv]))
  self.assertEqual(select_reference_index(17,2,3,484),select_reference_index(17,2,3,484))
 def test_empty_and_constant_are_explicit_identity(self):
  a=np.zeros((3,4,4),dtype=np.uint8);b=np.ones_like(a)*100;v=np.ones((4,4),dtype=bool)
  for sv,rv,reason in ((~v,v,'empty_source_validity'),(v,~v,'empty_reference_validity')):
   out,meta=empirical_cdf_match(a,sv,b,rv);self.assertEqual(meta['reason'],reason);self.assertTrue(np.array_equal(out,a))
  out,meta=empirical_cdf_match(a,v,b,v);self.assertEqual(meta['status'],'identity');self.assertTrue(all('constant' in x for x in meta['channel_status']));self.assertTrue(np.array_equal(out,a))
  varying=np.tile(np.arange(16,dtype=np.uint8).reshape(1,4,4),(3,1,1));out,meta=empirical_cdf_match(varying,v,b,v)
  self.assertTrue(np.array_equal(out,varying));self.assertEqual(meta['channel_status'],['identity_constant_reference']*3)
 def test_real_training_path_guard_disabled_identity_and_alignment(self):
  torch.set_num_threads(2);base=E3LabeledSourceDataset(PROFILE,BASIC_GEOMETRY,17);base.set_epoch(1)
  with patch('src.data.e3_m2_histogram.E3UnlabeledTargetDataset',side_effect=AssertionError('disabled must not access target')):
   off=E3M2LabeledSourceDataset(PROFILE,BASIC_GEOMETRY,17);off.set_epoch(1);actual=off[0]
  expected=base[0]
  self.assertEqual(actual.keys(),expected.keys())
  for k in ('image','label','valid'):self.assertTrue(torch.equal(actual[k],expected[k]))
  cfg=json.loads(CONFIG.read_text());cfg['enabled']=True
  with tempfile.TemporaryDirectory() as folder:
   file=Path(folder)/'enabled.json';file.write_text(json.dumps(cfg));m=E3M2LabeledSourceDataset(PROFILE,BASIC_GEOMETRY,17,file);m.set_epoch(1)
   allowed={str(p) for p,h in m.target._allowed.values()};seen=[]
   orig_rio=rasterio.open;orig_io=io.open;orig_open=builtins.open;orig_os=os.open
   def audit(path):
    if isinstance(path,(str,bytes,os.PathLike)):
     p=str(Path(os.fsdecode(path)).resolve())
     if '/data/raw/CAS/Moxitaidi_UAV_0.6m/' in p:
      if p not in allowed:raise AssertionError('Forbidden target access: '+p)
      seen.append(p)
   def rio(p,*a,**k):audit(p);return orig_rio(p,*a,**k)
   def iopen(p,*a,**k):audit(p);return orig_io(p,*a,**k)
   def bopen(p,*a,**k):audit(p);return orig_open(p,*a,**k)
   def osopen(p,*a,**k):audit(p);return orig_os(p,*a,**k)
   with patch('rasterio.open',side_effect=rio),patch('io.open',side_effect=iopen),patch('builtins.open',side_effect=bopen),patch('os.open',side_effect=osopen):
    a=m[0];b=m[0];c=m[1]
   self.assertTrue(seen);self.assertTrue(set(seen)<=allowed);self.assertEqual(a['matching']['reference_index'],b['matching']['reference_index'])
   self.assertTrue(torch.equal(a['image'],b['image']));self.assertTrue(torch.equal(a['label'],expected['label']));self.assertTrue(torch.equal(a['valid'],expected['valid']))
   self.assertEqual(tuple(a['image'].shape),(3,512,512));self.assertEqual(tuple(a['label'].shape),(1,512,512));self.assertEqual(tuple(a['valid'].shape),(1,512,512));self.assertTrue(torch.isfinite(a['image']).all())
   self.assertTrue(a['matching']['status'] in ('matched','identity'));self.assertEqual(c['image'].device.type,'cpu')

if __name__=='__main__':unittest.main()
