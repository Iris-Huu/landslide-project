"""Evaluate one trusted A484 DeepLab checkpoint on its train or val split."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.data.preprocessing import resolve_preprocessing
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--split',choices=['train','val'],required=True)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if sha(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Checkpoint SHA256 mismatch')
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False); cfg=cp['config']
    manifest=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
    if cfg['manifest_sha256']!=sha(manifest) or cfg['model']!='DeepLabV3Plus' or cfg['encoder']!='resnet50':
        raise ValueError('Checkpoint model or frozen manifest mismatch')
    if cfg['valid_policy']!='edge_connected_black_4_neighbors_keep_positive_v1':raise ValueError('Unknown validity')
    preproc=resolve_preprocessing(cfg,require_explicit=True)
    dataset=FormalUAVDataset(manifest,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m',a.split,preproc)
    if len(dataset)!={'train':484,'val':71}[a.split]:raise ValueError('Unexpected split count')
    torch.set_num_threads(2)
    model,_=build_deeplabv3plus('resnet50',None);model.load_state_dict(cp['model'],strict=True);model.cuda()
    metrics=evaluate(model,DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0),'cuda:0',
                     threshold=cfg['threshold'],loss_kind='dice_bce',dice_smooth=cfg['dice_smooth'],
                     bce_weight=cfg['bce_weight'],dice_weight=cfg['dice_weight'])
    out={'status':'completed','scope':f'A484 {a.split} full tiles, no augmentation',
         'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':a.checkpoint_sha256,
         'successful_updates':cp['successful_updates'],'manifest':str(manifest),'manifest_sha256':sha(manifest),
         'split':a.split,'samples':len(dataset),'preprocessing':preproc,'augmentation':'none',
         'valid_policy':cfg['valid_policy'],'aggregation':'tile-pooled valid pixels, overlaps not deduplicated',
         'evaluation':metrics,'source_sha256':{str(Path(__file__).relative_to(ROOT)):sha(Path(__file__))}}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'split':a.split,'updates':cp['successful_updates'],'metrics':metrics['confusion']['metrics']}),flush=True)


if __name__=='__main__':main()
