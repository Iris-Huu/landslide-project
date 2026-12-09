"""X1 (pre-test, no test tile is read): (1) random-split control - X1_random models evaluated on the 111 random
held-out tiles (tile-level pooled IoU; these tiles overlap the random training area by construction);
(2) in-sample training IoU of the formal A-unit DeepLab models (their 237 training tiles), for the three-level table.
usage: python x1_eval.py formal/x1_eval.json"""
import csv
import json
import sys
from pathlib import Path

import torch

import pilot
import formal_common as FC
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.preprocessing import IMAGENET, preprocess_rgb_uint8
from src.metrics.checkpoint_evaluation import read_tile


class Rows(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, label, valid = read_tile(self.rows[i], pilot.ROOT, 512)
        return (torch.from_numpy(preprocess_rgb_uint8(image.copy(), IMAGENET).copy()),
                torch.from_numpy(label.copy()).unsqueeze(0).float(), torch.from_numpy(valid.copy()).unsqueeze(0))


def run(model, rows, prior):
    names = [str(i) for i in range(len(rows))]
    loader = torch.utils.data.DataLoader(Rows(rows), batch_size=8, shuffle=False, num_workers=4)
    r = pilot.evaluate(model, loader, names, {n: 0 for n in names}, 'cuda:0', prior)
    return {k: r[k] for k in ('iou@0.5', 'ap', 'pred_pos_frac@0.5', 'true_pos_frac', 'oracle_iou')}


out = Path(sys.argv[1])
models = {m['id']: m for m in json.loads(Path('formal/models.json').read_text())}
held = list(csv.DictReader(open('manifests/random_heldout111.csv', encoding='utf-8')))
train_a = E2TrainingDataset(pilot.REGISTRY, 'A', IMAGENET, None, 17).rows
res = {'random_heldout': {}, 'A_train_in_sample': {}}
for s in (17, 42, 123):
    m = models[f'X1_random_s{s}']
    res['random_heldout'][s] = run(FC.load_dl_sf(m, 'cuda:0'), held, m['source_prior'])
    print('random', s, res['random_heldout'][s], flush=True)
for s in (17, 42, 123, 1, 2, 3, 4, 5, 6, 7):
    m = models[f'E2_DL_A_s{s}']
    res['A_train_in_sample'][s] = run(FC.load_dl_sf(m, 'cuda:0'), train_a, m['source_prior'])
    print('A train', s, res['A_train_in_sample'][s], flush=True)
out.write_text(json.dumps(res, indent=1))
print('X1_DONE', flush=True)
