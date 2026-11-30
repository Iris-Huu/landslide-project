"""Run a specified number of successful A484 optimizer updates in a new directory."""
import argparse
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.training.fixed_updates import train_fixed


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--stop-after-updates',type=int,required=True)
    p.add_argument('--resume',type=Path)
    p.add_argument('--unit',choices=('A','B','C','D'),help='N237 unit when using E2 data mode')
    p.add_argument('--seed',type=int,help='Registered training seed; defaults to configuration seed')
    p.add_argument('--a-development-validation-every',type=int,help='Optional A_N-only target validation interval')
    p.add_argument('--checkpoint-every',type=int,help='Atomically replace last.pt every N successful updates')
    p.add_argument('--device',default='cuda:0')
    a=p.parse_args()
    r=train_fixed(a.config,a.output_dir,a.stop_after_updates,a.device,a.resume,a.unit,a.a_development_validation_every,a.checkpoint_every,a.seed)
    print(r['status'],r['successful_updates'],Path(a.output_dir)/'last.pt',flush=True)


if __name__=='__main__':main()
