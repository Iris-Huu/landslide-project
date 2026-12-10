"""Run pinned SegFormer E2 test via the existing resumable evaluation runner."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import scripts.training.run_deeplab_n237_target_test as common
from src.data_audit.e2_common import sha
BASE=ROOT/'configs/protocols/current/e2_n237_deeplab_target_test_v1.json'
CONFIG=ROOT/'configs/protocols/current/e2_n237_segformer_target_test_v1.json'
PRIOR=ROOT/'experiments/deeplab_n237_target_test_xYpsv4Wh'

def main(output,expected_hash):
 if sha(CONFIG)!=expected_hash:raise ValueError('SegFormer protocol hash mismatch')
 p=json.loads(CONFIG.read_text());old=json.loads(BASE.read_text());prior=json.loads((PRIOR/'summary.json').read_text())
 if sha(BASE)!=p['base_deeplab_protocol_sha256'] or prior['status']!='completed' or prior['protocol_sha256']!=sha(BASE):raise ValueError('Frozen DeepLab baseline mismatch')
 for key in ('manifest','manifest_sha256','manifest_format','test_split','test_count','target_data_dir','grid_coordinates','tile_size','grid_step','valid_policy','threshold','max_mosaic_pixels','inference','mosaic','boundary_tolerance_pixels','boundary','block_side_pixels','bootstrap_replicates','bootstrap_seed','bootstrap','effect_contrasts'):
  if p[key]!=old[key] and key!='inference':raise ValueError('Changed frozen evaluation rule: '+key)
  if key=='inference':
   for field in ('augmentation','model_mode','gradients','preprocessing'):
    if p[key][field]!=old[key][field]:raise ValueError('Changed inference rule: '+field)
 if sha(PRIOR/'target_manifest_verified.csv')!=p['reference_target_manifest_sha256'] or sha(PRIOR/'all_spatial_block_counts.npz')!=prior['all_spatial_block_counts_sha256']:raise ValueError('Prior frozen target inputs/blocks changed')
 with np.load(PRIOR/'all_spatial_block_counts.npz',allow_pickle=False) as f:oldids=f['block_ids'].copy();oldcounts=f['counts'][0].copy()
 if len(oldids)!=28 or p['bootstrap_replicates']!=10000 or p['bootstrap_seed']!=20261127:raise ValueError('Unexpected block/bootstrapping protocol')
 common.PROTOCOL=CONFIG;common.EXPECTED_PROTOCOL=expected_hash
 original_prepare=common.prepare_manifest;original_calculate=common.calculate
 def prepare(protocol,out):
  manifest,metadata=original_prepare(protocol,out)
  if sha(manifest)!=protocol['reference_target_manifest_sha256']:raise ValueError('Target image/mask/coordinates differ from DeepLab')
  return manifest,metadata
 def calculate(protocol,out,records,arrays):
  for item in arrays:
   c=item['counts']
   if not np.array_equal(item['ids'],oldids) or not np.array_equal(c[:,0]+c[:,2],oldcounts[:,0]+oldcounts[:,2]) or not np.array_equal(c[:,1]+c[:,3],oldcounts[:,1]+oldcounts[:,3]):raise ValueError('Target block identity or truth/valid counts differ from DeepLab')
  result=original_calculate(protocol,out,records,arrays)
  result['reference_deeplab_protocol_sha256']=sha(BASE);result['reference_deeplab_summary_sha256']=sha(PRIOR/'summary.json')
  result['cross_model_comparison']='descriptive only; no predeclared cross-model paired significance test'
  result['limitations']=['Spatial intervals are conditional on fixed models and this target region.','Seed variation is separate from spatial uncertainty.','A_N seeds 17 and 42 participated in A-domain development.']
  return result
 common.prepare_manifest=prepare;common.calculate=calculate
 common.main(output)

if __name__=='__main__':
 if len(sys.argv)!=3:raise SystemExit('Specify output directory and fixed protocol SHA256')
 main(sys.argv[1],sys.argv[2])
