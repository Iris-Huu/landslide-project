"""Calculate A484 training metrics for the three archived best checkpoints."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
from src.data_audit.e2_common import sha
from src.metrics.training_evaluation import evaluate_training_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    summary_path = ROOT / 'experiments/results/uav_A_v1_training_summary.json'
    summary = json.loads(summary_path.read_text())
    manifest = ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
    data = ROOT / 'data/raw/CAS/Moxitaidi_UAV_0.6m'
    torch.set_num_threads(2)
    result = {'status': 'started', 'created_utc': datetime.now(timezone.utc).isoformat(),
              'scope': 'A484 train metrics for historical best checkpoints; no test evaluation',
              'historical_summary': str(summary_path), 'historical_summary_sha256': sha(summary_path),
              'device': args.device, 'torch': torch.__version__, 'runs': [],
              'source_sha256': {str(p.relative_to(ROOT)): sha(p) for p in
                                [Path(__file__), ROOT/'src/metrics/training_evaluation.py',
                                 ROOT/'src/data/preprocessing.py', ROOT/'src/data/uav_formal_v1.py',
                                 ROOT/'src/data/nodata_v1.py', ROOT/'src/training/exploratory.py',
                                 ROOT/'src/metrics/binary_segmentation.py']}}
    try:
        for historical in summary['runs']:
            entry = {'seed': historical['seed']}
            try:
                run_file = ROOT / historical['directory'] / 'run.json'
                if not run_file.is_file(): raise FileNotFoundError(run_file)
                if sha(run_file) != historical['run_json_sha256']: raise ValueError('Historical run SHA256 mismatch')
                run = json.loads(run_file.read_text())
                if run['best_epoch'] != historical['best_epoch']: raise ValueError('Best epoch mismatch')
                cp = historical['checkpoints']['best.pt']
                entry['training'] = evaluate_training_checkpoint(ROOT / cp['path'], cp['sha256'], manifest, data, args.device)
                if entry['training']['epoch'] != historical['best_epoch'] or entry['training']['seed'] != historical['seed']:
                    raise ValueError('Checkpoint epoch or seed mismatch')
                entry['validation'] = historical['best_validation']
                entry['historical_run'] = str(run_file)
                entry['historical_run_sha256'] = historical['run_json_sha256']
                entry['status'] = 'completed'
            except (FileNotFoundError, ValueError, KeyError) as exc:
                entry.update(status='unavailable', error=f'{type(exc).__name__}: {exc}')
            result['runs'].append(entry)
        result['status'] = 'completed' if all(r['status']=='completed' for r in result['runs']) else 'partial'
    except BaseException as exc:
        result.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'run.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    print(result['status'], output/'run.json')


if __name__ == '__main__': main()
