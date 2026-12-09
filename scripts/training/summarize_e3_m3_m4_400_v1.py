"""Summarize only completed, frozen M3-original/M4 endpoint records."""
import csv, json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
P=ROOT/'experiments/e3_m3_original_m4_400_v1'
metrics=('iou','f1','precision','recall')
selection=json.loads((P/'tau_selection.json').read_text())
tau=selection['selected_tau']
def read(method,seed):
 p=P/method/f'seed{seed}'/'summary.json'
 s=json.loads(p.read_text())
 if s['status']!='completed' or s['protocol_sha256']!=selection['protocol_sha256'] or s['updates']!=400:raise ValueError(f'Invalid record {p}')
 return s
def pack(s):
 h=s['history']; n=sum(z['total_pixels'] for z in h)
 sam={}
 for z in h:
  for k,v in z['sam'].items():sam[k]=sam.get(k,0)+v
 return {'metrics':s['evaluation']['confusion']['metrics'],'source_loss_mean':statistics.mean(z['source_loss_mean'] for z in h),'target_loss_mean':statistics.mean(z['target_loss_mean'] for z in h),'target_positive_pixels':sum(z['positive_pixels'] for z in h),'target_negative_pixels':sum(z['negative_pixels'] for z in h),'ignored_fraction_including_nodata':1-sum(z['positive_pixels']+z['negative_pixels'] for z in h)/n,'sam':sam,'training_elapsed_seconds':s['training_elapsed_seconds'],'peak_allocated_bytes':s['peak_allocated_bytes'],'peak_reserved_bytes':s['peak_reserved_bytes'],'source_trace_sha256':s['source_trace_sha256'],'target_trace_sha256':s['target_trace_sha256'],'checkpoint_sha256':s['checkpoint_sha256']}
seeds=(17,42,123);runs={}
for method in ('M3',f'M4_tau_{tau}'):
 runs[method]={str(seed):pack(read(method,seed)) for seed in seeds}
for seed in seeds:
 a=runs['M3'][str(seed)];b=runs[f'M4_tau_{tau}'][str(seed)]
 if (a['source_trace_sha256'],a['target_trace_sha256'])!=(b['source_trace_sha256'],b['target_trace_sha256']):raise ValueError('Mismatched trajectories')
summary={}
for method,by_seed in runs.items():
 summary[method]={m:{'mean':statistics.mean(by_seed[str(s)]['metrics'][m] for s in seeds),'sample_std':statistics.stdev(by_seed[str(s)]['metrics'][m] for s in seeds)} for m in metrics}
paired={str(s):{m:runs[f'M4_tau_{tau}'][str(s)]['metrics'][m]-runs['M3'][str(s)]['metrics'][m] for m in metrics} for s in seeds}
paired_stats={m:{'mean':statistics.mean(paired[str(s)][m] for s in seeds),'sample_std':statistics.stdev(paired[str(s)][m] for s in seeds)} for m in metrics}
candidates={str(t):pack(read(f'M4_tau_{t}',17)) for t in (0.4,0.5,0.6)}
out={'status':'complete','selection':selection,'candidates_seed17':candidates,'runs':runs,'summary':summary,'paired_m4_minus_m3':paired,'paired_summary':paired_stats,'interpretation':'tau selected on seed17 and same-region development set; seed42/123 are same-region development repeats'}
with (P/'comparison.json').open('x') as f:json.dump(out,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
with (P/'comparison.csv').open('x',newline='') as f:
 w=csv.writer(f);w.writerow(['method','seed',*metrics,'source_loss_mean','target_loss_mean','positive_pixels','negative_pixels','ignored_fraction_including_nodata','training_elapsed_seconds','peak_allocated_bytes','peak_reserved_bytes'])
 for method,by_seed in runs.items():
  for seed,x in by_seed.items():w.writerow([method,seed,*[x['metrics'][m] for m in metrics],x['source_loss_mean'],x['target_loss_mean'],x['target_positive_pixels'],x['target_negative_pixels'],x['ignored_fraction_including_nodata'],x['training_elapsed_seconds'],x['peak_allocated_bytes'],x['peak_reserved_bytes']])
print(json.dumps({'selected_tau':tau,'summary':summary,'paired':paired,'paired_summary':paired_stats},ensure_ascii=False,indent=2))
