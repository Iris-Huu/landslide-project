"""Evaluate new checkpoints under an explicitly hash-pinned new protocol."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from src.metrics.checkpoint_evaluation import evaluate_checkpoints

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',required=True,type=Path)
    parser.add_argument('--protocol-sha256',required=True)
    parser.add_argument('--checkpoint',action='append',required=True,metavar='RUN_ID=PATH')
    parser.add_argument('--output-dir',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args()
    checkpoints={}
    for item in args.checkpoint:
        name,path=item.split('=',1)
        if name in checkpoints: parser.error('Duplicate checkpoint ID')
        checkpoints[name]=path
    result=evaluate_checkpoints(args.protocol,args.protocol_sha256,checkpoints,args.output_dir,args.device)
    print(result['status'], args.output_dir/'run.json')

if __name__=='__main__': main()
