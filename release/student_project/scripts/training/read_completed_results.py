"""Read completed A484 results and verify historical inputs without inference."""
import argparse
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.project_paths import resolve_artifact, historical_source, verified_artifact
from src.data_audit.e2_common import sha

RESULTS = {
    'deeplab': 'experiments/results/uav_A_v1_test_summary.json',
    'segformer': 'experiments/results/uav_segformer_A_v1_test_summary.json',
    'dinov3': 'experiments/results/dinov3_linear_A_v1_test_summary.json',
}

def main(default=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=RESULTS, default=default or 'dinov3')
    parser.add_argument('--verify-history', action='store_true')
    args = parser.parse_args()
    result = json.loads(resolve_artifact(RESULTS[args.model]).read_text())
    if args.verify_history:
        protocol = verified_artifact(result['protocol'], result['protocol_sha256'])
        data = json.loads(protocol.read_text())
        for name, expected in data.get('source_sha256', {}).items():
            historical_source(name, expected)
        if result.get('source_run'):
            run = resolve_artifact(result['source_run'])
            if run.is_file():
                verified_artifact(result['source_run'], result['source_run_sha256'])
            else:
                print(f'Historical run unavailable on this machine: {run}', file=sys.stderr)
        print('Historical protocol and source hashes verified; no imagery read.')
    print(json.dumps({'record_kind':'archived_summary_not_original_run', 'original_run_available':resolve_artifact(result['source_run']).is_file() if result.get('source_run') else None, 'model':args.model, 'status':result.get('status', 'historical_result'), 'historical_result':RESULTS[args.model], 'seed_summary':result.get('seed_summary')}, ensure_ascii=False, indent=2))

if __name__ == '__main__': main()
