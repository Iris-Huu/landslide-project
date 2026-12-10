import json,unittest
from pathlib import Path
from src.data_audit.e2_common import stratified_source_sample,read_csv
from scripts.audit.e2_build_equal234_candidates_v1 import normalize,STRATA,SEED
ROOT=Path(__file__).resolve().parents[1]

class E2SamplingTests(unittest.TestCase):
 def test_rounding_capacity_and_reproducibility(self):
  rows=[dict(filename=str(i),stratum=STRATA[k]) for i,k in enumerate([1,1,1,2,3])]
  chosen,allocation=stratified_source_sample(rows,3,'C','source',STRATA,SEED)
  self.assertEqual([r['selected_count'] for r in allocation],[0,2,1,0,0])
  self.assertEqual(len({r['filename'] for r in chosen}),3)
  self.assertEqual(chosen,stratified_source_sample(list(reversed(rows)),3,'C','source',STRATA,SEED)[0])
  with self.assertRaises(ValueError):stratified_source_sample(rows,6,'C','source',STRATA,SEED)
 def test_metadata_replay_matches_original234_sampling(self):
  # Existing cached training audits only; no pixels or labels are opened.
  folder=ROOT/'data/interim/splits/e2_equal234_candidates_v1'
  old=read_csv(folder/'all_candidates.csv');plan=json.loads((folder/'summary.json').read_text())
  pool=[normalize(r,'A','Moxitaidi_UAV_0.6m') for r in read_csv(folder/'a_train_pool_audit.csv')]
  pool += [normalize(r,'B','Moxitaidi_SAT') for r in read_csv(ROOT/'data/interim/audits/e2_b_candidate_audit_v2/per_image.csv')]
  pool += [normalize(r,r['unit'],r['source']) for r in read_csv(ROOT/'data/interim/audits/e2_cd_candidate_audit_v1/per_image.csv')]
  selected=[]
  for q in plan['source_quotas']:
   selected.extend(stratified_source_sample([r for r in pool if r['unit']==q['unit'] and r['source']==q['source']],q['quota'],q['unit'],q['source'],STRATA,SEED)[0])
  keys=lambda rows:{(r['unit'],r['source'],r['filename']) for r in rows}
  self.assertEqual(keys(selected),keys(old))

if __name__=='__main__':unittest.main()
