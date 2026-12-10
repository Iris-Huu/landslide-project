import csv,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src.training.mixed_sources import train_mixed
from src.training.segmentation_steps import train_step
from src.data_audit.e2_common import sha
from src.data.degradation import degrade_rgb,inherit_variants
from src.data.inference_validity import inference_valid_mask
from src.data.nodata_v1 import valid_mask_v1

class MixedAndCurveTest(unittest.TestCase):
 def test_fixed_updates_resume_and_quotas(self):
  torch.set_num_threads(2)
  with tempfile.TemporaryDirectory() as folder:
   root=Path(folder);rows=[]
   for i in range(3):
    file=root/f't{i}.npz';image=np.full((3,16,16),100,dtype=np.uint8);label=np.zeros((16,16),dtype=np.uint8);label[4:12,4:12]=1;np.savez(file,image=image,label=label)
    rows.append(dict(source='s'+str(i%2),filename=file.name,component='1',grid_row=0,grid_col=i,format='npz',tile_path=file.name,tile_sha256=sha(file)))
   specs=[]
   for name,selected in [('train',rows[:2]),('val',rows[2:])]:
    file=root/(name+'.csv')
    with file.open('w',newline='') as stream:w=csv.DictWriter(stream,fieldnames=rows[0]);w.writeheader();w.writerows(selected)
    specs.append({'path':file.name,'sha256':sha(file)})
   cfg=dict(execution_authorized=True,experiment='synthetic_only',common_n=2,max_updates=4,sampling_seed=20261129,training_seeds=[17],units={'C':{'train_manifest':specs[0],'source_quotas':{'s0':1,'s1':1}}},validation_manifest=specs[1],model={'architecture':'small_unet','base_channels':2},learning_rate=.001,tile_size=16,batch_size=1,validate_every_updates=1)
   file=root/'config.json';file.write_text(json.dumps(cfg));calls=[0]
   def interrupted(*args,**kwargs):
    calls[0]+=1
    if calls[0]==3:raise RuntimeError('synthetic interruption')
    return train_step(*args,**kwargs)
   with patch('src.training.mixed_sources.train_step',side_effect=interrupted):
    with self.assertRaisesRegex(RuntimeError,'interruption'):train_mixed(file,'C',17,root/'partial')
   result=train_mixed(file,'C',17,root/'resumed',resume=root/'partial/last.pt')
   self.assertEqual(result['completed_updates'],4)
   train_mixed(file,'C',17,root/'fresh')
   a=torch.load(root/'resumed/last.pt',weights_only=False);b=torch.load(root/'fresh/last.pt',weights_only=False)
   self.assertTrue(all(torch.equal(a['model'][k],b['model'][k]) for k in a['model']))
   # Verify validation-selected checkpoint from this training entry reaches the
   # real generic evaluation path; previous tests already cover large bootstrap.
   from src.metrics.checkpoint_evaluation import evaluate_checkpoints
   best=torch.load(root/'fresh/best.pt',weights_only=False)
   log=json.loads((root/'fresh/run.json').read_text())
   scores=[v['values']['confusion']['metrics']['iou'] for v in log['validation']]
   self.assertEqual(best['epoch'],log['validation'][scores.index(max(scores))]['update'])
   self.assertEqual(best['best'],max(scores))
   protocol=dict(schema_version=1,approved_for_evaluation=True,scope='synthetic training-to-evaluation linkage',manifest='val.csv',manifest_sha256=specs[1]['sha256'],runs=[dict(id='C17',configuration='synthetic_C',seed=17,model=cfg['model'],checkpoint_sha256=sha(root/'fresh/best.pt'))],tile_size=16,grid_step=8,valid_policy='valid_mask_v1',threshold=.5,block_side_pixels=8,boundary_tolerance_pixels=2,bootstrap_replicates=16,bootstrap_seed=20261127,max_mosaic_pixels=1024)
   protocol_path=root/'evaluate.json';protocol_path.write_text(json.dumps(protocol))
   scored=evaluate_checkpoints(protocol_path,sha(protocol_path),{'C17':str(root/'fresh/best.pt')},root/'evaluation')
   self.assertEqual(scored['status'],'completed')
   self.assertEqual(sum(scored['runs'][0]['confusion'].values()),256)
   cfg['units']['C']['source_quotas']={'s0':2};file.write_text(json.dumps(cfg))
   with self.assertRaisesRegex(ValueError,'quota'):train_mixed(file,'C',17,root/'bad')
   self.assertFalse((root/'bad').exists())
 def test_no_label_inference_and_variant_split(self):
  image=np.full((3,16,16),255,dtype=np.uint8);image[:,:,0]=0;label=np.zeros((16,16),dtype=np.uint8);label[2,0]=1
  self.assertFalse(inference_valid_mask(image)[2,0]);self.assertTrue(valid_mask_v1(image,label)[2,0]);self.assertTrue(inference_valid_mask(image)[2,1])
  self.assertTrue(np.array_equal(degrade_rgb(image,1,0),image));self.assertEqual(degrade_rgb(image,2,1).shape,image.shape)
  rows=[{'parent_id':'a','split':'train'},{'parent_id':'b','split':'test'}]
  variants=inherit_variants(rows,['original','low'])
  self.assertEqual({r['split'] for r in variants if r['parent_id']=='a'},{'train'})
  with self.assertRaises(ValueError):inherit_variants([{'parent_id':'a','split':'unassigned'}],['original'])

if __name__=='__main__':unittest.main()
