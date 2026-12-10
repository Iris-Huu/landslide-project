"""Detached, locked continuation of the frozen M3/M4 development queue."""
import datetime,fcntl,hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
R=Path(__file__).resolve().parents[2];os.chdir(R)
A=R/'experiments/e3_m3_original_m4_restart_v1';P=R/'experiments/e3_m3_original_m4_400_v1'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def status(d):
 tmp=A/'status.json.tmp';tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,A/'status.json')
def update_readme(d):
 p=R/'README.md';s=p.read_text();old='| M4 / 零样本 | M4匹配开发运行中，零样本待开展 | SAM 3.1接口及训练集成检查；M3原图教师匹配对照与M4方案已冻结 | 开发中 | 固定400步端点与τ选择规则；零样本仍属后续任务 |';new='| M4 / 零样本 | M4三种子匹配开发完成，零样本待开展 | 原图教师EMA与SAM在线精修配对；τ由seed17开发集选择 | 开发完成 | 同一区域开发重复，正式评价待统一安排 |'
 if s.count(old)!=1:raise RuntimeError('README progress row changed; preserve it for manual update')
 s=s.replace(old,new)
 old='- **M4匹配开发（运行中）：**';new='- **M4匹配开发（三种子完成）：**'
 if s.count(old)!=1:raise RuntimeError('README M4 paragraph changed; preserve it for manual update')
 s=s.replace(old,new)
 items=[]
 for seed in ('17','42','123'):
  a=d['runs']['M3'][seed]['metrics']['iou'];b=d['runs']['M4_tau_0.5'][seed]['metrics']['iou'];items.append(f"seed{seed} {a:.4f}→{b:.4f} ({(b-a)*100:+.2f}pp)")
 key='历史增强视图EMA不是这一匹配对照。'
 if s.count(key)!=1:raise RuntimeError('README anchor changed')
 s=s.replace(key,key+' 匹配IoU：'+ '；'.join(items)+'。详细统计及训练审计见[结构化结果](experiments/e3_m3_original_m4_400_v1/comparison.json)。')
 p.write_text(s)
try:
 with (A/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  record=json.loads((A/'restart.json').read_text())
  for path,digest in record['hashes'].items():
   if sha(R/path)!=digest:raise ValueError('Restart evidence changed: '+path)
  if json.loads((P/'tau_selection.json').read_text())['selected_tau']!=0.5:raise ValueError('Selected tau changed')
  status({'status':'running','pid':os.getpid(),'started_utc':now(),'tau':0.5})
  subprocess.run([sys.executable,'-u','scripts/training/run_e3_m4_resume_50_v1.py','run'],check=True)
  subprocess.run([sys.executable,'-u','scripts/training/summarize_e3_m3_m4_400_v1.py'],check=True)
  result=json.loads((P/'comparison.json').read_text());update_readme(result)
  status({'status':'completed','pid':os.getpid(),'finished_utc':now(),'comparison_sha256':sha(P/'comparison.json'),'tau':0.5})
except BaseException as e:
 traceback.print_exc();status({'status':'failed','pid':os.getpid(),'finished_utc':now(),'error':repr(e)});raise
