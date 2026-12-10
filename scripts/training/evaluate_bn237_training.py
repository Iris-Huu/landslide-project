"""Evaluate an adopted E2 training manifest without accessing holdouts."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader,Subset
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.preprocessing import resolve_preprocessing
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.models.segformer import build_segformer
from src.training.exploratory import evaluate


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path);p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--unit',choices=('B','C','D'),default='B')
    p.add_argument('--skip-source-breakdown',action='store_true')
    p.add_argument('--expected-updates',type=int,default=600)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    if sha(a.checkpoint)!=a.checkpoint_sha256:raise ValueError('Checkpoint SHA256 mismatch')
    cp=torch.load(a.checkpoint,map_location='cpu',weights_only=False);cfg=cp['config']
    if cfg['unit']!=a.unit or cfg['model'] not in ('DeepLabV3Plus','SMP Segformer') or cp['successful_updates']!=a.expected_updates:
        raise ValueError('Unexpected unit, checkpoint, or update count')
    preprocess=resolve_preprocessing(cfg,require_explicit=True)
    registry=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
    if sha(registry)!=cfg['data_registry_sha256']:raise ValueError('Registry hash mismatch')
    dataset=E2TrainingDataset(registry,a.unit,preprocess,None,cfg['seed'])
    if dataset.manifest_sha256!=cfg['manifest_sha256'] or len(dataset)!=237:raise ValueError('Training manifest mismatch')
    torch.set_num_threads(2)
    model,_=(build_segformer('mit_b2',None) if cfg['model']=='SMP Segformer' else build_deeplabv3plus('resnet50',None))
    model.load_state_dict(cp['model'],strict=True);model.cuda()
    result=evaluate(model,DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0),'cuda:0',
                    threshold=cfg['threshold'],loss_kind='dice_bce',dice_smooth=cfg['dice_smooth'],
                    bce_weight=cfg['bce_weight'],dice_weight=cfg['dice_weight'])
    output={'status':'completed','scope':f'{a.unit} full training split, no augmentation',
            'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':a.checkpoint_sha256,
            'successful_updates':cp['successful_updates'],'manifest_sha256':dataset.manifest_sha256,
            'samples':len(dataset),'split':'train','preprocessing':preprocess,'augmentation':'none',
            'valid_policy':cfg['valid_policy'],'aggregation':'tile-pooled valid pixels, overlaps not deduplicated','evaluation':result}
    if a.unit=='D' and not a.skip_source_breakdown:
        output['by_source']={}
        for source in sorted({row['source'] for row in dataset.rows}):
            indexes=[i for i,row in enumerate(dataset.rows) if row['source']==source]
            source_result=evaluate(model,DataLoader(Subset(dataset,indexes),batch_size=8,shuffle=False,num_workers=0),'cuda:0',
                        threshold=cfg['threshold'],loss_kind='dice_bce',dice_smooth=cfg['dice_smooth'],
                        bce_weight=cfg['bce_weight'],dice_weight=cfg['dice_weight'])
            output['by_source'][source]={'samples':len(indexes),'evaluation':source_result}
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x') as f:json.dump(output,f,indent=2,allow_nan=False);f.write('\n')
    print(json.dumps({'split':'train','samples':len(dataset),'loss':result['loss'],'metrics':result['confusion']['metrics']}),flush=True)


if __name__=='__main__':main()
