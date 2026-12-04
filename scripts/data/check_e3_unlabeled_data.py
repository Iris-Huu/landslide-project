"""CPU-only E3 data interface and target access-guard verification."""
import argparse,json,sys,unittest
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.data.e3_training_v1 import E3UnlabeledTargetDataset,E3LabeledSourceDataset,CONFIG
from src.data.geometric_augmentation import BASIC_GEOMETRY
from src.data_audit.e2_common import sha

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 torch.set_num_threads(2)
 suite=unittest.defaultTestLoader.loadTestsFromName('tests.test_e3_unlabeled_data_v1')
 result=unittest.TextTestRunner(verbosity=2).run(suite)
 if not result.wasSuccessful():raise RuntimeError('E3 access tests failed')
 profile='configs/protocols/current/segformer_mit_b2_imagenet_v1.json'
 target=E3UnlabeledTargetDataset(profile,BASIC_GEOMETRY,17);source=E3LabeledSourceDataset(profile,BASIC_GEOMETRY,17)
 target.set_epoch(1);source.set_epoch(1)
 t=next(iter(DataLoader(target,batch_size=2,num_workers=0)));s=next(iter(DataLoader(source,batch_size=2,num_workers=0)))
 c=json.loads(CONFIG.read_text());sources=[CONFIG,ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/inference_validity.py',ROOT/'src/data/geometric_augmentation.py',ROOT/'src/data/preprocessing.py',ROOT/'tests/test_e3_unlabeled_data_v1.py',Path(__file__)]
 report={'status':'completed','scope':'E3 data access and CPU batch smoke only; no adaptation training or pseudo-labels',
   'completed_utc':datetime.now(timezone.utc).isoformat(),'target_manifest':c['target_manifest'],'target_manifest_sha256':c['target_manifest_sha256'],
   'target_count':len(target),'source_manifest':c['source_manifest'],'source_count':len(source),'tests_run':result.testsRun,
   'checks':{'target_raw_open_allowlist_enforced':True,'target_label_reads_forbidden':True,'label_assisted_validity_function_not_called':True,
             'validation_or_test_image_access_rejected':True,'target_image_valid_geometry_aligned':True,'source_label_and_validity_available':True,'all_batches_cpu':True},
   'target_batch':{'sample_ids':t['sample_id'],'image_shape':list(t['image'].shape),'valid_shape':list(t['valid'].shape),'valid_pixels':int(t['valid'].sum()),'geometry':t['geometry'].tolist(),'label_field_absent':'label' not in t},
   'source_batch':{'sample_ids':s['sample_id'],'image_shape':list(s['image'].shape),'label_shape':list(s['label'].shape),'valid_shape':list(s['valid'].shape)},
   'target_validity':c['target_validity'],'preprocessing_profile':profile,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in sources},
   'limitations':['Target label-free validity may exclude true positive black pixels; no label is consulted.','Only data interfaces and CPU examples, not EMA/DACS/MIC or adaptation training.']}
 with (output/'run.json').open('x') as f:json.dump(report,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 print('COMPLETED',json.dumps({'target_count':len(target),'source_count':len(source),'target_shapes':[list(t['image'].shape),list(t['valid'].shape)],'source_shapes':[list(s['image'].shape),list(s['label'].shape)],'tests':result.testsRun}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);main(p.parse_args().output_dir)
