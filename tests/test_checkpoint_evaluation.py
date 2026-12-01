import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.models.unet import SmallUNet
from src.training.exploratory import save_checkpoint, load_checkpoint
from src.training.segmentation_steps import train_step
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import evaluate_checkpoints

class CheckpointEvaluationTest(unittest.TestCase):
    def test_frozen_uav_adapter_and_paired_effects_synthetic(self):
        import rasterio
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'img').mkdir();(root/'mask').mkdir()
            name='synthetic.tif'
            for sub,arr in [('img',np.full((3,16,16),120,dtype=np.uint8)),('mask',np.ones((1,16,16),dtype=np.uint8))]:
                with rasterio.open(root/sub/name,'w',driver='GTiff',width=16,height=16,count=arr.shape[0],dtype='uint8') as dst:dst.write(arr)
            manifest=root/'split.csv'
            with manifest.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['platform','filename','component','grid_row','grid_col','split_v1']);w.writeheader()
                w.writerow(dict(platform='UAV',filename=name,component='2',grid_row=0,grid_col=0,split_v1='test'))
            model=SmallUNet(2);cp=root/'m.pt'
            save_checkpoint(cp,model,torch.optim.Adam(model.parameters()),1,{'seed':17},0)
            runs=[dict(id=k,configuration=k,seed=17,model={'architecture':'small_unet','base_channels':2},checkpoint_sha256=sha(cp)) for k in ('A','B','C','D')]
            protocol=dict(schema_version=1,approved_for_evaluation=True,manifest_format='frozen_uav_split_v1',test_split='test',test_count=1,target_data_dir=str(root),manifest=str(manifest),manifest_sha256=sha(manifest),runs=runs,tile_size=16,grid_step=8,valid_policy='valid_mask_v1',threshold=.5,block_side_pixels=8,boundary_tolerance_pixels=2,bootstrap_replicates=50,bootstrap_seed=7,max_mosaic_pixels=1024,effect_contrasts={'interaction':{'A':1,'B':-1,'C':-1,'D':1}})
            path=root/'protocol.json';path.write_text(json.dumps(protocol))
            result=evaluate_checkpoints(path,sha(path),{k:str(cp) for k in ('A','B','C','D')},root/'out')
            effect=result['paired_effect_bootstrap']['interaction']
            self.assertEqual(effect['point_percentage_points'],0.)
            self.assertEqual(effect['percentile_95_percentage_points'],[0.,0.])
            self.assertEqual(len(result['target_tile_hashes_at_evaluation']),1)

    def test_new_checkpoint_end_to_end(self):
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); rows=[]
            # Two 16px tiles overlap by 8px, with identical global truth and RGB.
            image=np.full((3,16,24),120,dtype=np.uint8)
            truth=np.zeros((16,24),dtype=np.uint8); truth[4:12,4:20]=1
            for i in range(2):
                tile=root/f'tile{i}.npz'
                np.savez(tile,image=image[:,:,i*8:i*8+16],label=truth[:,i*8:i*8+16])
                rows.append(dict(source='synthetic',component='1',grid_row=0,grid_col=i,format='npz',tile_path=tile.name,tile_sha256=sha(tile)))
            manifest=root/'tiles.csv'
            with manifest.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
            runs=[];checkpoints={}
            for config in ('config_a','config_b'):
                for seed in (17,42):
                    torch.manual_seed(seed);model=SmallUNet(2);optimizer=torch.optim.Adam(model.parameters(),lr=.001)
                    x=torch.from_numpy(image[:,:,:16].copy()).unsqueeze(0).float()/255
                    y=torch.from_numpy(truth[:,:16].copy()).unsqueeze(0).unsqueeze(0).float()
                    train_step(model,optimizer,x,y,torch.ones_like(y,dtype=torch.bool))
                    name=f'{config}_{seed}'; checkpoint=root/f'{name}.pt'
                    save_checkpoint(checkpoint,model,optimizer,1,{'seed':seed},.1)
                    restored=SmallUNet(2);opt=torch.optim.Adam(restored.parameters(),lr=.001)
                    load_checkpoint(checkpoint,restored,opt,'cpu')
                    self.assertTrue(all(torch.equal(a,b) for a,b in zip(model.parameters(),restored.parameters())))
                    checkpoints[name]=str(checkpoint)
                    runs.append(dict(id=name,configuration=config,seed=seed,model={'architecture':'small_unet','base_channels':2},checkpoint_sha256=sha(checkpoint)))
            protocol=dict(schema_version=1,approved_for_evaluation=True,scope='synthetic only',manifest=manifest.name,manifest_sha256=sha(manifest),runs=runs,tile_size=16,grid_step=8,valid_policy='valid_mask_v1',threshold=.5,block_side_pixels=8,boundary_tolerance_pixels=2,bootstrap_replicates=10000,bootstrap_seed=20261127,max_mosaic_pixels=1024)
            path=root/'new_protocol.json';path.write_text(json.dumps(protocol))
            command=[sys.executable,'scripts/training/evaluate_checkpoints.py','--protocol',str(path),'--protocol-sha256',sha(path),'--output-dir',str(root/'evaluation')]
            for name,p in checkpoints.items():command.extend(['--checkpoint',name+'='+p])
            subprocess.run(command,check=True,capture_output=True,text=True)
            result=json.loads((root/'evaluation/run.json').read_text())
            self.assertEqual(result['status'],'completed')
            self.assertEqual(set(result['configurations']),{'config_a','config_b'})
            for run in result['runs']:
                self.assertEqual(sum(run['confusion'].values()),16*24)
                self.assertEqual(run['components'][0]['valid_tile_contributions'],2*16*16)
                self.assertIn('boundary_f1',run['boundary_metrics'])
            for config in result['configurations'].values():
                self.assertEqual(config['spatial_bootstrap']['replicates'],10000)
                self.assertEqual(len(config['spatial_bootstrap']['per_seed']),2)
            checkpoints[runs[0]['id']]=str(root/'absent.pt')
            with self.assertRaises(FileNotFoundError):
                evaluate_checkpoints(path,sha(path),checkpoints,root/'rejected')
            self.assertFalse((root/'rejected').exists())
            # Tampering must be rejected before creating any output.
            with self.assertRaisesRegex(ValueError,'hash mismatch'):
                evaluate_checkpoints(path,'0'*64,checkpoints,root/'tampered')
            self.assertFalse((root/'tampered').exists())
            self.assertFalse((root/'reports').exists())

if __name__=='__main__':unittest.main()
