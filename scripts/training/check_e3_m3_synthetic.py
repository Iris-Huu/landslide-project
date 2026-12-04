"""CPU-only synthetic M3 verification; no real data or pretrained models."""
import argparse,json,sys,unittest
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from src.data_audit.e2_common import sha

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 torch.set_num_threads(2)
 if torch.cuda.is_initialized():raise RuntimeError('CPU-only test cannot initialize CUDA')
 suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_e3_ema_self_training')
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 if not result.wasSuccessful() or torch.cuda.is_initialized():raise RuntimeError('Synthetic M3 check failed or used CUDA')
 config=ROOT/'configs/protocols/current/e3_m3_ema_self_training_candidate_v1.json'
 paths=[config,ROOT/'src/training/e3_ema_self_training.py',ROOT/'tests/test_e3_ema_self_training.py',Path(__file__)]
 report={'status':'completed','scope':'CPU synthetic fixtures only; no real training or target images/labels','completed_utc':datetime.now(timezone.utc).isoformat(),
   'tests_run':result.testsRun,'cuda_initialized':False,'candidate_config':str(config.relative_to(ROOT)),
   'checks':{'ema_full_copy_floats_and_integer_buffers':True,'teacher_eval_no_grad_rng_and_bn_unchanged':True,
    'positive_negative_confidence_and_invalid_filtering':True,'all_ignored_finite_zero':True,'source_and_target_backpropagate':True,
    'amp_overflow_does_not_increment_or_ema':True,'source_only':True,'student_teacher_optimizer_rng_and_count_restore':True,
    'explicit_hash_verified_D_checkpoint_interface':True,'target_label_fields_rejected':True},
   'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in paths},'limitations':['CPU fixtures and simulated AMP overflow only; no real GPU AMP or resumed real-model training performed.','No DACS mixing, MIC masked consistency, or adaptation training implemented.']}
 with (output/'run.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2);f.write('\n')
 print('COMPLETED',json.dumps({'tests':result.testsRun,'cuda_initialized':False}),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True,type=Path);main(p.parse_args().output_dir)
