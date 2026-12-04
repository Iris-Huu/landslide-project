"""Sequential 24-cell DINO matrix; no formal test or automatic parameter changes."""
import json,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];EXP=ROOT/'experiments/dinov3_n237_controlled_800_v1'
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.tmp');q.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n');q.replace(p)
def main():
 first=EXP/'sat493m/A/seed17/summary.json';reuse=EXP/'lvd1689m/A/seed17/reuse_audit.json'
 if not first.exists() or json.loads(first.read_text()).get('status')!='completed':raise ValueError('SAT A seed17 must complete first')
 if json.loads(reuse.read_text()).get('status')!='completed_reused':raise ValueError('LVD A seed17 reuse not verified')
 firstinfo=json.loads(first.read_text());diagnostics=firstinfo['first_three_updates']
 if len(diagnostics)!=3 or any(not x['encoder_eval'] or not x['encoder_gradient_absent'] or not x['finite_logits'] or x['head_gradient_l2']<=0 for x in diagnostics):raise ValueError('SAT first-update invariants failed')
 records={'sat493m/A/17':{'status':'completed','summary':str(first.relative_to(ROOT))},'lvd1689m/A/17':{'status':'completed_reused','summary':str(reuse.relative_to(ROOT))}};started=time.monotonic();write(EXP/'queue_status.json',{'status':'running','runs':records})
 order=[(v,u,s) for v in ('sat493m','lvd1689m') for u in 'ABCD' for s in (17,42,123) if (v,u,s) not in [('sat493m','A',17),('lvd1689m','A',17)]]
 for v,u,seed in order:
  key=f'{v}/{u}/{seed}';path=EXP/v/u/f'seed{seed}';path.mkdir(parents=True,exist_ok=True);print('QUEUE_START',key,flush=True)
  records[key]={'status':'running'};write(EXP/'queue_status.json',{'status':'running','runs':records,'current':key,'wall_seconds':time.monotonic()-started})
  with (path/'run.log').open('a') as log:
   proc=subprocess.run([sys.executable,'-u','-m','scripts.training.run_dinov3_n237_controlled_800_v1','--variant',v,'--unit',u,'--seed',str(seed)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  summary=path/'summary.json';good=proc.returncode==0 and summary.exists() and json.loads(summary.read_text()).get('status')=='completed'
  records[key]={'status':'completed' if good else 'failed','exit_code':proc.returncode,'summary':str(summary.relative_to(ROOT)) if good else None,'log':str((path/'run.log').relative_to(ROOT))}
  print('QUEUE_DONE',key,records[key]['status'],flush=True);write(EXP/'queue_status.json',{'status':'running','runs':records,'wall_seconds':time.monotonic()-started})
 write(EXP/'queue_status.json',{'status':'completed' if all(x['status'].startswith('completed') for x in records.values()) else 'partial','runs':records,'wall_seconds':time.monotonic()-started});print('QUEUE_FINISHED',flush=True)
if __name__=='__main__':
 try:main()
 except Exception as e:write(EXP/'queue_failure.json',{'error':repr(e),'traceback':traceback.format_exc()});raise
