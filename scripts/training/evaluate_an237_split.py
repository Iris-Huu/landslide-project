"""Evaluate A_N checkpoint on adopted training manifest or frozen A validation."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.preprocessing import resolve_preprocessing
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.models.segformer import build_segformer
from src.training.exploratory import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--split',choices=['train','val'],required=True);p.add_argument('--output',required=True,type=Path)
    p.add_argument('--expected-updates',type=int,default=600)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if sha(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Checkpoint SHA256 mismatch')
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=cp['config']
    if cfg['unit']!='A' or cfg['model'] not in ('DeepLabV3Plus','SMP Segformer') or cp['successful_updates']!=a.expected_updates:
        raise ValueError('Unexpected A_N checkpoint or update count')
    preprocess=resolve_preprocessing(cfg,require_explicit=True)
    if a.split=='train':
        registry=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
        if sha(registry)!=cfg['data_registry_sha256']:raise ValueError('Registry hash mismatch')
        dataset=E2TrainingDataset(registry,'A',preprocess,None,cfg['seed'])
        if dataset.manifest_sha256!=cfg['manifest_sha256'] or len(dataset)!=237:raise ValueError('Training manifest mismatch')
    else:
        path=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
        frozen_sha='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba'
        if sha(path)!=frozen_sha or cp['identity'].get('validation_manifest_sha256') not in (None,frozen_sha):
            raise ValueError('Validation manifest mismatch')
        dataset=FormalUAVDataset(path,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m','val',preprocess)
        if len(dataset)!=71:raise ValueError('Validation count mismatch')
    torch.set_num_threads(2)
    model,_=(build_segformer('mit_b2',None) if cfg['model']=='SMP Segformer' else build_deeplabv3plus('resnet50',None))
    model.load_state_dict(cp['model'],strict=True);model.cuda()
    result=evaluate(model,DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0),'cuda:0',
                    threshold=cfg['threshold'],loss_kind='dice_bce',dice_smooth=cfg['dice_smooth'],
                    bce_weight=cfg['bce_weight'],dice_weight=cfg['dice_weight'])
    output={'status':'completed','scope':f'A_N {a.split}, full split, no augmentation',
            'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':a.checkpoint_sha256,
            'successful_updates':cp['successful_updates'],'manifest_sha256':dataset.manifest_sha256,
            'samples':len(dataset),'split':a.split,'preprocessing':preprocess,'augmentation':'none',
            'valid_policy':cfg['valid_policy'],'aggregation':'tile-pooled valid pixels, overlaps not deduplicated','evaluation':result}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'split':a.split,'samples':len(dataset),'loss':result['loss'],'metrics':result['confusion']['metrics']}),flush=True)


if __name__=='__main__':main()
