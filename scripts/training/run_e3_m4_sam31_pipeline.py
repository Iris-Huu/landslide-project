"""Download authenticated pinned SAM3.1 weights then run the fixed 8-image check."""
import hashlib,json,os,subprocess,sys,traceback
from pathlib import Path
from huggingface_hub import get_token,hf_hub_download
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'experiments/e3_m4_sam31_smoke_v1';C=ROOT/'configs/protocols/current/e3_m4_sam31_box_candidate_v1.json';ASSET=Path('/root/autodl-tmp/sam3_m4_assets')
def status(obj):
 p=OUT/'pipeline_status.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(obj,indent=2)+'\n');q.replace(p);print('STATUS',obj['status'],flush=True)
def main():
 c=json.loads(C.read_text());token=get_token()
 if not token:raise RuntimeError('No saved Hugging Face credential')
 if any(os.environ.get(k)!='http://127.0.0.1:18126' for k in ('http_proxy','https_proxy','HTTP_PROXY','HTTPS_PROXY')):raise RuntimeError('Requested proxy missing')
 if any('huggingface.co' in os.environ.get(k,'').lower() or '*' in os.environ.get(k,'') for k in ('NO_PROXY','no_proxy')):raise RuntimeError('Hugging Face proxy bypass configured')
 status({'status':'downloading','repo':c['model_repo'],'revision':c['model_revision']})
 p=Path(hf_hub_download(repo_id=c['model_repo'],filename=c['checkpoint'],revision=c['model_revision'],token=token,local_dir=str(ASSET)))
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
 if p.stat().st_size!=c['checkpoint_size_bytes'] or h.hexdigest()!=c['official_sha256_expected']:raise ValueError('Weight size or SHA256 mismatch')
 status({'status':'weight_verified','bytes':p.stat().st_size,'sha256':h.hexdigest()})
 result=subprocess.run(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
 if any(int(v.strip())>500 for v in result.stdout.splitlines() if v.strip()):raise RuntimeError('GPU memory indicates another workload; not starting check')
 status({'status':'gpu_check_running','images':8})
 env=os.environ.copy();env['PYTHONPATH']=f'{ASSET}/python_deps:{ASSET}/sam3:{ROOT}';env['MPLBACKEND']='Agg'
 result=subprocess.run([str(ROOT/'.venv/torch-gpu/bin/python'),'-u','-B',str(ROOT/'scripts/training/check_e3_m4_sam31.py')],env=env)
 if result.returncode:raise RuntimeError('GPU check exited unsuccessfully; see failure.json')
 result_path=OUT/'summary.json';summary=json.loads(result_path.read_text())
 if summary.get('status')!='completed' or summary.get('images')!=8:raise ValueError('GPU check did not complete all images')
 status({'status':'completed','summary':str(result_path),'sha256':h.hexdigest()})
if __name__=='__main__':
 try:main()
 except Exception as e:
  status({'status':'failed','error_type':type(e).__name__,'http_status':getattr(getattr(e,'response',None),'status_code',None),'message':str(e) if isinstance(e,(RuntimeError,ValueError)) and 'http' not in str(e).lower() else 'See error type; credentials and signed URLs omitted'})
  sys.exit(1)
