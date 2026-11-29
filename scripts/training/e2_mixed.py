"""Run an authorized E2 unit with configurable N, quotas, seed and update budget."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from src.training.mixed_sources import train_mixed

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);p.add_argument('--unit',choices=list('ABCD'));p.add_argument('--seed',type=int);p.add_argument('--output-dir',type=Path);p.add_argument('--device',default='cpu');p.add_argument('--resume',type=Path);p.add_argument('--check-config',action='store_true');a=p.parse_args()
 if a.check_config:
  c=json.loads(a.config.read_text());print(json.dumps({'status':c.get('status'),'execution_authorized':c.get('execution_authorized'),'common_n':c.get('common_n'),'design_pending':c.get('design_pending',[]),'max_updates':c.get('max_updates'),'unresolved':[k for k in ['common_n','max_updates','validate_every_updates','validation_manifest'] if c.get(k) is None]},indent=2));return
 if a.unit is None or a.seed is None or a.output_dir is None:p.error('--unit, --seed and --output-dir are required for training')
 print(train_mixed(a.config,a.unit,a.seed,a.output_dir,a.device,a.resume)['status'])
if __name__=='__main__':main()
