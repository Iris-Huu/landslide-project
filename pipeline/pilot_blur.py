"""D unit with random blur augmentation (reviewer-suggested control). Same recipe as pilot.py (DeepLab, 400 updates,
constant LR, batch 8, flips/rotations); additionally, with probability 0.5 each training tile is degraded by the
student's degrade_to_gsd with a random relative factor drawn uniformly from [1, 5] (labels and validity unchanged).
Evaluates on the 71 validation tiles; the 149 test tiles are never opened.
usage: python pilot_blur.py --seed 17 --out runs/X5b_D_bluraug_s17.json"""
import sys

import numpy as np

import pilot
from src.data.degradation import degrade_to_gsd
from src.data.geometric_augmentation import apply_geometry, sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile
import torch


class BlurAugSet(pilot.PilotTrainSet):
    def __getitem__(self, index):
        row = self.rows[index]
        image, label, valid = read_tile(row, pilot.ROOT, 512)
        rng = np.random.default_rng([self.seed, self.epoch, index, 7])
        if rng.random() < 0.5:
            image, label, valid, _ = degrade_to_gsd(image, label, valid, 1.0, float(rng.uniform(1.0, 5.0)))
        image, label, valid = apply_geometry(image, label, valid, *sample_geometry(self.seed, self.epoch, index))
        image = preprocess_rgb_uint8(image.copy(), pilot.PROFILE['preprocessing'])
        return (torch.from_numpy(image.copy()), torch.from_numpy(label.copy()).unsqueeze(0).float(),
                torch.from_numpy(valid.copy()).unsqueeze(0))


pilot.PilotTrainSet = BlurAugSet
if __name__ == '__main__':
    sys.argv = [sys.argv[0], '--unit', 'D', '--steps', '400', '--sched', 'const'] + sys.argv[1:]
    pilot.main()
