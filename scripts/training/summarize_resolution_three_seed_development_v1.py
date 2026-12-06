"""Summarize already saved three-seed development results without inference."""
import csv,json,statistics
from pathlib import Path
R=Path(__file__).resolve().parents[2];O=R/'experiments/resolution_three_seed_development_v1'
def write(p,x):
 if p.exists():raise FileExistsError(p)
 with p.open('x') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def summary(xs):
 pos=all(x>0 for x in xs);neg=all(x<0 for x in xs);zero=all(x==0 for x in xs)
 return {'seed17_42_123':xs,'mean':statistics.mean(xs),'sample_sd':statistics.stdev(xs),'direction':'all_positive' if pos else 'all_negative' if neg else 'all_zero' if zero else 'varies_or_includes_zero'}
def main():
 results=json.loads((O/'summary.json').read_text());start=json.loads((O/'run_started.json').read_text())
 if results['status']!='completed' or (results['seed17_reused_models'],results['seed17_reused_evaluations'],results['new_trainings'],results['new_evaluations'],results['failures'])!=(10,26,20,52,0):raise ValueError('incomplete run')
 merged={};table=[];scales=[.5,1.,2.,4.]
 for name in ['Moxi_UAV_0.2m','Jiuzhai_UAV_0.2m']:
  merged[name]={}
  for seed in [17,42,123]:
   models={}
   for train in [.2]+scales:
    x=start['seed17_reuse'][name+'/'+str(train)] if seed==17 else results['results'][f'{name}/seed{seed}/{train}'];models[train]=x['evaluations']
   merged[name][str(seed)]=models
  for r in scales:
   vals={'original_model_clean':[],'original_model_degraded':[],'degraded_model_matched':[],'degraded_model_original':[],'original_input_degradation_loss':[],'matched_training_difference':[],'degraded_model_original_mismatch':[]}
   for seed in [17,42,123]:
    m=merged[name][str(seed)];iou=lambda t,e:m[t][str(e)]['confusion']['metrics']['iou']*100
    a=iou(.2,.2);b=iou(.2,r);cc=iou(r,r);d=iou(r,.2)
    for k,v in zip(vals,[a,b,cc,d,a-b,cc-b,cc-d]):vals[k].append(v)
   row={'source':name,'scale_m':r,**{k:summary(v) for k,v in vals.items()}};table.append(row)
 output={'status':'completed','scope':'three seeds, development only; seed17 observed before repeat plan','metric':'IoU percent; differences percentage points','comparisons':{'original_input_degradation_loss':'IoU(0.2 train,0.2 input) - IoU(0.2 train,r input)','matched_training_difference':'IoU(r train,r input) - IoU(0.2 train,r input)','degraded_model_original_mismatch':'IoU(r train,r input) - IoU(r train,0.2 input)'},'results':table,'all_model_evaluations':merged,'limitations':results['limitations']}
 write(O/'paired_comparisons.json',output)
 with (O/'paired_comparisons.csv').open('x',newline='') as f:
  columns=['source','scale_m','quantity','seed17','seed42','seed123','mean','sample_sd','direction'];w=csv.DictWriter(f,fieldnames=columns);w.writeheader()
  for row in table:
   for k,v in row.items():
    if k in ('source','scale_m'):continue
    w.writerow({'source':row['source'],'scale_m':row['scale_m'],'quantity':k,'seed17':v['seed17_42_123'][0],'seed42':v['seed17_42_123'][1],'seed123':v['seed17_42_123'][2],'mean':v['mean'],'sample_sd':v['sample_sd'],'direction':v['direction']})
 print('Saved 8 comparisons, complete metrics and CSV.')
if __name__=='__main__':main()
