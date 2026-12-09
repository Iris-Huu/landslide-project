"""Summarize stored validation results, without running evaluation."""
import json, statistics
from pathlib import Path
from src.data_audit.e2_common import sha
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'experiments/e3_dacs_matched_controls_v1';DACS=ROOT/'experiments/e3_dacs_mechanism_development_v1'

def stats(values):return {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values)}
def main():
 p=OUT/'summary.json'
 if p.exists():raise FileExistsError('Summary already exists')
 initial=json.loads((ROOT/'experiments/e3_deeplab_four_methods_three_seeds_v1/summary.json').read_text())['reference_original_D']
 old17=json.loads((ROOT/'experiments/e3_seed17_budget_400_continuation_v1/summary.json').read_text())['groups']
 oldother=json.loads((ROOT/'experiments/e3_seed42_123_budget_400_continuation_v1/summary.json').read_text())['groups']
 rows=[]
 for seed in [17,42,123]:
  d=json.loads((DACS/f'seed{seed}/summary.json').read_text());dm=d['evaluation']['confusion']['metrics']
  row={'seed':seed,'initial':initial[str(seed)]['validation']['confusion']['metrics'],'dacs':dm}
  for method,group in [('source','A'),('ema','C')]:
   path=OUT/method/f'seed{seed}';x=json.loads((path/'summary.json').read_text()); st=json.loads((path/'status.json').read_text());marker=json.loads((path/'validation_opened.json').read_text())
   if x['status']!='completed' or x['updates']!=400 or x['teacher_updates']!=400 or x['access']['denied']!=0 or len(x['history'])!=8:raise ValueError('incomplete run')
   if method=='source' and x['access']['target_train']!=0:raise ValueError('source run opened target data')
   if x['source_trace_sha256']!=d['source_trace_sha256']:raise ValueError('source trace mismatch')
   if x['evaluation']['confusion']['samples']!=71 or x['evaluation']['confusion']['valid_pixels']!=18548943:raise ValueError('validation support mismatch')
   if sha(path/'last.pt')!=x['checkpoint_sha256'] or st['checkpoint_sha256']!=x['checkpoint_sha256'] or marker['checkpoint_sha256']!=x['checkpoint_sha256']:raise ValueError('checkpoint integrity mismatch')
   row[method]=x['evaluation']['confusion']['metrics']
   o=old17[group] if seed==17 else oldother[f'{group}_{seed}'];row['historical_'+method]=o['evaluation_400']['validation']['confusion']['metrics']
   row[method+'_training_seconds']=x['training_elapsed_seconds'];row[method+'_peak_allocated_bytes']=x['peak_allocated_bytes'];row[method+'_peak_reserved_bytes']=x['peak_reserved_bytes'];row[method+'_checkpoint_bytes']=(path/'last.pt').stat().st_size
   row[method+'_source_trace_sha256']=x['source_trace_sha256'];row[method+'_target_trace_sha256']=x['target_trace_sha256'];row[method+'_teacher_updates']=x['teacher_updates'];row[method+'_access']=x['access']
   h=x['history'];valid=sum(a['target_valid'] for a in h)
   row[method+'_source_loss_mean']=statistics.mean(a['source_loss_mean'] for a in h);row[method+'_target_loss_mean']=statistics.mean(a['target_loss_mean'] for a in h)
   row[method+'_pseudo_retained_fraction']=sum(a['retained_positive']+a['retained_negative'] for a in h)/valid if valid else None
   row[method+'_pseudo_positive_fraction']=sum(a['teacher_predicted_positive'] for a in h)/valid if valid else None
  for m in ['initial','source','ema']:row['dacs_minus_'+m]=dm['iou']-row[m]['iou']
  for m in ['source','ema']:row[m+'_minus_historical']=row[m]['iou']-row['historical_'+m]['iou']
  rows.append(row)
 result={'status':'completed','scope':'71 development tiles pooled valid pixels; final students at 400 successful updates; no test or E4','rows':rows,'stats':{},'failures':[],
         'runtime_comparison':'DACS and current controls have same deterministic FP32/TF32-off runtime, E2 D initial models, source batches/geometry, optimizer, LR, source loss and BN freeze; EMA uses same target sampling seeds. DACS-specific mixing, strong augment, scalar confidence, adaptive teacher and mixed loss are method differences.',
         'historical_comparison':'old controls have 200-step validation and resumed 400-step run, and incomplete deterministic/TF32 environment evidence; report both, do not select baseline based on result.'}
 for method in ['initial','source','ema','dacs','historical_source','historical_ema']:
  result['stats'][method]={k:stats([r[method][k] for r in rows]) for k in ['iou','f1','precision','recall']}
 for key in ['dacs_minus_initial','dacs_minus_source','dacs_minus_ema','source_minus_historical','ema_minus_historical']:
  result['stats'][key]=stats([r[key] for r in rows])
 with p.open('x') as f:json.dump(result,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
 print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
