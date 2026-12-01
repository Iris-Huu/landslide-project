import unittest
import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src.data.preprocessing import (IMAGENET, RGB_255, normalize_rgb01,
                                    preprocess_rgb_uint8, resolve_preprocessing)
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import evaluate_checkpoints,load_evaluation_checkpoint


class PreprocessingProtocolTests(unittest.TestCase):
    def test_explicit_and_legacy_rules(self):
        self.assertEqual(resolve_preprocessing({'normalization': 'RGB uint8 / 255'}, require_explicit=True), RGB_255)
        self.assertEqual(resolve_preprocessing({'normalization': IMAGENET}, require_explicit=True), IMAGENET)
        with self.assertRaisesRegex(ValueError, 'missing'):
            resolve_preprocessing({}, require_explicit=True)
        with self.assertRaisesRegex(ValueError, 'disagree'):
            resolve_preprocessing({'normalization': IMAGENET}, RGB_255, require_explicit=True)
        self.assertEqual(resolve_preprocessing({}, RGB_255, require_explicit=True), RGB_255)

    def test_exact_input_and_double_normalization_rejected(self):
        raw = np.array([[[0, 255]], [[128, 64]], [[255, 0]]], dtype=np.uint8)
        rgb01 = raw.astype(np.float32)/np.float32(255)
        self.assertTrue(np.array_equal(preprocess_rgb_uint8(raw, IMAGENET), normalize_rgb01(rgb01, IMAGENET)))
        with self.assertRaises(ValueError):
            normalize_rgb01(normalize_rgb01(rgb01, IMAGENET), IMAGENET)

    def test_segformer_checkpoint_preprocessing_and_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.pt'
            run={'seed':17,'model':{'architecture':'segformer'}}
            for value,expected in ((IMAGENET,IMAGENET),('RGB uint8 / 255',RGB_255)):
                torch.save({'config':{'seed':17,'normalization':value},'model':{}},path)
                run['checkpoint_sha256']=sha(path)
                with patch('src.metrics.checkpoint_evaluation.build_model',return_value=torch.nn.Identity()):
                    _,pre=load_evaluation_checkpoint(run,path,Path(folder))
                self.assertEqual(pre,expected)
            torch.save({'config':{'seed':17},'model':{}},path);run['checkpoint_sha256']=sha(path)
            with patch('src.metrics.checkpoint_evaluation.build_model',return_value=torch.nn.Identity()):
                with self.assertRaisesRegex(ValueError,'missing'):load_evaluation_checkpoint(run,path,Path(folder))

    def test_generic_deeplab_evaluation_uses_checkpoint_normalization(self):
        class Capture(torch.nn.Module):
            def __init__(self): super().__init__(); self.inputs=[]
            def forward(self, x): self.inputs.append(x.cpu().clone()); return x[:, :1]
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder); image=np.full((3,8,8),128,dtype=np.uint8)
            tile=root/'tile.npz'; np.savez(tile,image=image,label=np.zeros((8,8),dtype=np.uint8))
            manifest=root/'manifest.csv'
            row={'source':'synthetic','component':'1','grid_row':0,'grid_col':0,'format':'npz',
                 'tile_path':str(tile),'tile_sha256':sha(tile)}
            with manifest.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=row);writer.writeheader();writer.writerow(row)
            cp=root/'model.pt';torch.save({'config':{'seed':17,'normalization':IMAGENET},'model':{}},cp)
            run={'id':'one','configuration':'one','seed':17,'model':{'architecture':'deeplabv3plus'},'checkpoint_sha256':sha(cp)}
            protocol={'schema_version':1,'approved_for_evaluation':True,'valid_policy':'valid_mask_v1',
                      'manifest':str(manifest),'manifest_sha256':sha(manifest),'runs':[run],
                      'tile_size':8,'grid_step':8,'threshold':0.5,'max_mosaic_pixels':128,
                      'block_side_pixels':8,'boundary_tolerance_pixels':2,'bootstrap_replicates':10,'bootstrap_seed':1}
            path=root/'protocol.json';path.write_text(json.dumps(protocol))
            model=Capture()
            with patch('src.metrics.checkpoint_evaluation.build_model',return_value=model):
                result=evaluate_checkpoints(path,sha(path),{'one':cp},root/'out')
            self.assertTrue(torch.equal(model.inputs[0],torch.from_numpy(preprocess_rgb_uint8(image,IMAGENET)).unsqueeze(0)))
            self.assertEqual(result['runs'][0]['preprocessing'],IMAGENET)


if __name__ == '__main__': unittest.main()
