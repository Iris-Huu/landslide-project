import itertools
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from src.data.geometric_augmentation import BASIC_GEOMETRY, apply_geometry, sample_geometry, validate_augmentation
from src.data.uav_formal_v1 import FormalUAVDataset

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
DATA = ROOT / 'data/raw/CAS/Moxitaidi_UAV_0.6m'


class GeometryTests(unittest.TestCase):
    def test_all_flip_rotation_combinations_preserve_alignment_and_counts(self):
        label = np.zeros((512, 512), dtype=np.uint8)
        label[25:37, 56:102] = 1
        valid = np.ones((512, 512), dtype=bool)
        valid[430:457, 12:48] = False
        image = np.stack((label, valid.astype(np.uint8), np.arange(512*512).reshape(512,512)), axis=0)
        for horizontal, vertical, turns in itertools.product((False, True), (False, True), range(4)):
            x, y, v = apply_geometry(image, label, valid, horizontal, vertical, turns)
            self.assertEqual(x.shape, (3, 512, 512))
            self.assertTrue(np.array_equal(x[0], y))
            self.assertTrue(np.array_equal(x[1].astype(bool), v))
            self.assertEqual(set(np.unique(y)), {0, 1})
            self.assertEqual(set(np.unique(v)), {False, True})
            self.assertEqual(int(v.sum()), int(valid.sum()))
            self.assertEqual(int((y * v).sum()), int((label * valid).sum()))

    def test_seed_epoch_and_index_are_reproducible(self):
        first = [sample_geometry(17, 1, i) for i in range(64)]
        self.assertEqual(first, [sample_geometry(17, 1, i) for i in range(64)])
        self.assertNotEqual(first, [sample_geometry(17, 2, i) for i in range(64)])
        self.assertNotEqual(first, [sample_geometry(42, 1, i) for i in range(64)])
        self.assertIsNone(validate_augmentation({**BASIC_GEOMETRY, 'enabled': False}))
        self.assertEqual(validate_augmentation(BASIC_GEOMETRY), BASIC_GEOMETRY)

    @unittest.skipUnless(MANIFEST.is_file(), 'frozen A manifest unavailable')
    def test_evaluation_has_no_random_augmentation(self):
        raw = np.full((3, 512, 512), 0.25, dtype=np.float32)
        label = np.zeros((512, 512), dtype=np.uint8)
        label[4:8, 20:30] = 1
        fake = {'image': raw, 'mask': label}
        evaluation = FormalUAVDataset(MANIFEST, DATA, 'train')
        validation = FormalUAVDataset(MANIFEST, DATA, 'val')
        with patch('src.data.uav_formal_v1.read_sample', return_value=fake):
            with patch('src.data.uav_formal_v1.sample_geometry', side_effect=AssertionError('unexpected augmentation')):
                self.assertTrue(torch.equal(evaluation[0][1], evaluation[0][1]))
                validation[0]
            train1 = FormalUAVDataset(MANIFEST, DATA, 'train', augmentation=BASIC_GEOMETRY, augmentation_seed=17)
            train2 = FormalUAVDataset(MANIFEST, DATA, 'train', augmentation=BASIC_GEOMETRY, augmentation_seed=17)
            with self.assertRaisesRegex(ValueError, 'epoch'):
                train1[0]
            train1.set_epoch(3); train2.set_epoch(3)
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(train1[0], train2[0])))
        with self.assertRaisesRegex(ValueError, 'only permitted'):
            FormalUAVDataset(MANIFEST, DATA, 'val', augmentation=BASIC_GEOMETRY, augmentation_seed=17)


if __name__ == '__main__': unittest.main()
