"""Evaluate one trusted A484 DeepLab checkpoint on its matching training split."""
import argparse
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from src.metrics.training_evaluation import evaluate_training_checkpoint


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',required=True,type=Path)
    p.add_argument('--checkpoint-sha256',required=True)
    p.add_argument('--manifest',required=True,type=Path)
    p.add_argument('--data-dir',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path)
    p.add_argument('--device',default='cpu')
    p.add_argument('--preprocessing-json',type=Path,
                   help='Explicit verified protocol preprocessing when absent from checkpoint')
    args=p.parse_args()
    spec=json.loads(args.preprocessing_json.read_text()) if args.preprocessing_json else None
    out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    record={'status':'started'}
    try:
        record['result']=evaluate_training_checkpoint(args.checkpoint,args.checkpoint_sha256,args.manifest,
                                                       args.data_dir,args.device,spec)
        record['status']='completed'
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (out/'run.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
    print(record['status'],out/'run.json')


if __name__=='__main__':main()
