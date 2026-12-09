"""Summarize stored MIC and DACS-matched controls; no model evaluation."""
import json,statistics
from pathlib import Path
from src.data_audit.e2_common import sha
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/e3_mic_development_v1';DACS=ROOT/'experiments/e3_dacs_mechanism_development_v1';CONTROL=ROOT/'experiments/e3_dacs_matched_controls_v1'

def stats(x):return {'mean':statistics.mean(x),'sample_sd':statistics.stdev(x)}
def main():
 p=OUT/'summary.json'
 if p.exists():raise FileExistsError('Refusing to overwrite summary')
 baselines=json.loads((CONTROL/'summary.json').read_text());indexed={r['seed']:r for r in baselines['rows']};rows=[]
 for seed in [17,42,123]:
  path=OUT/f'seed{seed}';x=json.loads((path/'summary.json').read_text());marker=json.loads((path/'validation_opened.json').read_text());status=json.loads((path/'status.json').read_text());base=indexed[seed]
  if x['status']!='completed' or x['updates']!=400 or len(x['history'])!=8 or x['access']['denied']!=0:raise ValueError('incomplete MIC run')
  if x['evaluation']['confusion']['samples']!=71 or x['evaluation']['confusion']['valid_pixels']!=18548943:raise ValueError('validation support mismatch')
  if sha(path/'last.pt')!=x['checkpoint_sha256'] or marker['checkpoint_sha256']!=x['checkpoint_sha256'] or status['checkpoint_sha256']!=x['checkpoint_sha256']:raise ValueError('checkpoint mismatch')
  if x['source_trace_sha256']!=base['ema_source_trace_sha256'] or x['target_trace_sha256']!=base['ema_target_trace_sha256']:raise ValueError('sampling or geometry mismatch')
  original=json.loads((DACS/f'seed{seed}/summary.json').read_text())
  if any(a['base_mixed_source_pixels']!=b['mixed_source_pixels'] or a['base_mixed_valid_pixels']!=b['mixed_valid_pixels'] for a,b in zip(x['history'],original['history'])):raise ValueError('base mix trajectory differs')
  m=x['evaluation']['confusion']['metrics'];h=x['history'];n=sum(a['target_valid'] for a in h);maskn=sum(a['mask_total_pixels'] for a in h);mixn=sum(a['base_mixed_valid_pixels'] for a in h)
  r={'seed':seed,'mic':m,'dacs':base['dacs'],'source':base['source'],'ema':base['ema'],'initial':base['initial'],
     'source_trace_sha256':x['source_trace_sha256'],'target_trace_sha256':x['target_trace_sha256'],'target_and_source_trace_match_ema':True,'base_mixed_source_and_valid_pixel_counts_match_dacs_each_window':True,
     'confidence_coverage':sum(a['confident_pixels'] for a in h)/n,'pseudo_positive_fraction':sum(a['pseudo_positive'] for a in h)/n,
     'masked_fraction':sum(a['masked_pixels'] for a in h)/maskn,'base_mixed_source_fraction':sum(a['base_mixed_source_pixels'] for a in h)/mixn,
     'source_loss_mean':statistics.mean(a['source_loss_mean'] for a in h),'base_mixed_loss_mean':statistics.mean(a['base_mixed_loss_mean'] for a in h),'mic_loss_mean':statistics.mean(a['mic_loss_mean'] for a in h),
     'training_seconds':x['training_elapsed_seconds'],'peak_allocated_bytes':x['peak_allocated_bytes'],'peak_reserved_bytes':x['peak_reserved_bytes'],'checkpoint_bytes':(path/'last.pt').stat().st_size,'access':x['access']}
  for name in ['initial','source','ema','dacs']:r['mic_minus_'+name]=m['iou']-r[name]['iou']
  rows.append(r)
 result={'status':'completed','scope':'71 development tiles, pooled valid pixels, 400-step final students, no test/E4','rows':rows,'stats':{},'failures':[],
         'limitations':'MIC shares DACS backbone, teacher, NoData policy and base loss; binary weighted BCE+Dice, alpha 0.99 and 0.95 threshold differ from paper multiclass CE, alpha 0.999 and 0.968; validation development only; no convergence or paper result replication claim'}
 for method in ['mic','dacs','ema','source']:
  result['stats'][method]={k:stats([r[method][k] for r in rows]) for k in ['iou','f1','precision','recall']}
 for key in ['mic_minus_initial','mic_minus_source','mic_minus_ema','mic_minus_dacs']:result['stats'][key]=stats([r[key] for r in rows])
 with p.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
 print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
