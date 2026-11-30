import json
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.data.preprocessing import IMAGENET
from src.training.fixed_updates import train_fixed

ROOT=Path(__file__).resolve().parents[1]
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
CONFIG=ROOT/'configs/protocols/current/e2_n237_deeplab_development_v1.json'


class E2N237Tests(unittest.TestCase):
    def test_hash_pinned_manifests_and_independent_source_ids(self):
        for unit in 'ABCD':
            data=E2TrainingDataset(REGISTRY,unit,IMAGENET,BASIC_GEOMETRY,17)
            self.assertEqual(len(data),237)
            self.assertTrue(all(s.source and s.filename for s in data.samples))
            if unit=='B':self.assertNotIn('Moxitaidi_Satellite100.tif',[s.filename for s in data.samples])

    def test_synchronized_geometry_and_normalization(self):
        label=np.zeros((512,512),dtype=np.uint8);label[20:35,70:90]=1
        valid=np.ones((512,512),dtype=bool);valid[200:210,40:55]=False
        image=np.stack([label*255,valid.astype(np.uint8)*255,np.full_like(label,128)])
        data=E2TrainingDataset(REGISTRY,'C',IMAGENET,BASIC_GEOMETRY,17);data.set_epoch(1)
        with patch('src.data.e2_training_v1.read_tile',return_value=(image,label,valid)):
            x,y,v=data[0]
        # Reverse only normalization to compare positions; valid counts are invariant.
        self.assertTrue(torch.equal(x[0]>0,y[0].bool()))
        self.assertTrue(torch.equal(x[1]>0,v[0]))
        self.assertEqual(int(v.sum()),int(valid.sum()))
        self.assertEqual(int((y*v).sum()),int((label*valid).sum()))

    def test_target_validation_is_rejected_for_bcd_before_data_access(self):
        with patch('src.training.fixed_updates.FormalUAVDataset',side_effect=AssertionError('target accessed')):
            for unit in 'BCD':
                with self.assertRaisesRegex(ValueError,'only.*A_N'):
                    train_fixed(CONFIG,ROOT/'not-created',2,unit=unit,validation_every=1)
        self.assertFalse((ROOT/'not-created').exists())
        config=json.loads(CONFIG.read_text())
        self.assertNotIn('validation_manifest',config)
        self.assertFalse(config['early_stopping']);self.assertEqual(config['checkpoint_selection'],'last')

    def test_explicit_a_development_validation_path_is_available(self):
        # Stop at the construction boundary: no validation images or training are read.
        with (patch('torch.cuda.is_available',return_value=True),
              patch('torch.cuda.manual_seed_all'),
              patch('src.data.e2_training_v1.E2TrainingDataset'),
              patch('src.training.fixed_updates.FormalUAVDataset',side_effect=RuntimeError('validation-construction-marker')) as target):
            with self.assertRaisesRegex(RuntimeError,'validation-construction-marker'):
                train_fixed(CONFIG,ROOT/'not-created',2,unit='A',validation_every=1)
        self.assertEqual(target.call_args.args[2],'val')
        self.assertFalse((ROOT/'not-created').exists())


if __name__=='__main__':unittest.main()
