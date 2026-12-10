"""Hash-pinned multi-source training tiles; never opens target holdouts."""
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import Dataset
from src.data.geometric_augmentation import apply_geometry, sample_geometry, validate_augmentation
from src.data.preprocessing import preprocess_rgb_uint8
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import read_tile

ROOT=Path(__file__).resolve().parents[2]


class E2TrainingDataset(Dataset):
    def __init__(self,registry_path,unit,normalization,augmentation,seed):
        if unit not in ('A','B','C','D'):raise ValueError('Unknown E2 unit')
        registry_path=Path(registry_path).resolve();registry=json.loads(registry_path.read_text())
        if registry.get('status')!='adopted_data_manifests' or not registry.get('shared_across_models_and_training_seeds'):
            raise ValueError('N237 manifest registry is not adopted')
        summary_path=ROOT/registry['source_summary']
        if sha(summary_path)!=registry['source_summary_sha256']:raise ValueError('Candidate summary hash mismatch')
        summary=json.loads(summary_path.read_text())
        entry=registry['units'][unit];path=ROOT/entry['path']
        if sha(path)!=entry['sha256'] or summary['output_sha256'][path.name]!=entry['sha256']:
            raise ValueError('Adopted manifest SHA256 mismatch')
        with path.open(newline='',encoding='utf-8-sig') as f:self.rows=list(csv.DictReader(f))
        if len(self.rows)!=237 or any(r['unit']!=unit for r in self.rows):raise ValueError('Wrong unit/count')
        quotas={q['source']:q['quota'] for q in summary['source_quotas'] if q['unit']==unit}
        if Counter(r['source'] for r in self.rows)!=Counter(quotas):raise ValueError('Source quota mismatch')
        if len({(r['source'],r['filename']) for r in self.rows})!=len(self.rows):raise ValueError('Duplicate IDs')
        if unit=='B' and any(r['filename']=='Moxitaidi_Satellite100.tif' for r in self.rows):raise ValueError('Excluded tile present')
        self.samples=[SimpleNamespace(filename=r['filename'],source=r['source']) for r in self.rows]
        self.manifest_sha256=entry['sha256'];self.manifest_path=path;self.registry_sha256=sha(registry_path)
        self.unit=unit;self.normalization=normalization;self.augmentation=validate_augmentation(augmentation)
        if self.augmentation and (not isinstance(seed,int) or seed<0):raise ValueError('Invalid augmentation seed')
        self.seed=seed;self.epoch=None

    def __len__(self):return len(self.rows)
    def set_epoch(self,epoch):
        if not isinstance(epoch,int) or epoch<1:raise ValueError('Invalid epoch')
        self.epoch=epoch
    def __getitem__(self,index):
        row=self.rows[index];image,label,valid=read_tile(row,ROOT,512)
        if not valid.any() or ((label==1)&~valid).any():raise ValueError('Invalid NoData mask')
        if self.augmentation:
            if self.epoch is None:raise ValueError('Training epoch must be set')
            image,label,valid=apply_geometry(image,label,valid,*sample_geometry(self.seed,self.epoch,index))
        image=preprocess_rgb_uint8(image.copy(),self.normalization)
        return torch.from_numpy(image.copy()),torch.from_numpy(label.copy()).unsqueeze(0).float(),torch.from_numpy(valid.copy()).unsqueeze(0)
