"""Independent A train/validation random-split diagnostic; never opens test tiles."""
import argparse,csv,hashlib,io,json,os,random,subprocess,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from torch.utils.data import DataLoader
from src.data.geometric_augmentation import validate_augmentation
from src.data.preprocessing import resolve_preprocessing
from src.data.uav_data import Sample
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate
from src.training import fixed_updates
from src.data_audit.e2_common import sha

FORMAL=ROOT/'configs/protocols/current/e2_n237_deeplab_formal_v1.json'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
OUT=ROOT/'data/interim/splits/a_random_split_diagnostic_v1'
WEIGHT=ROOT/'weights/resnet50/resnet50-0676ba61.pth'

def write(path,obj):
 tmp=path.with_name(path.name+'.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n');tmp.replace(path)

def prepare():
 if OUT.exists():raise FileExistsError(OUT)
 formal=json.loads(FORMAL.read_text())
 if sha(FORMAL)!='0655369039533cdc14da04b2ce1cd51fcb32c9dfb31d835d8f582dfe44b47fb4':raise ValueError('Formal training config changed')
 if sha(SPLIT)!='8788ed446d7c2e9573ce1e9e8b77bff8a26eae4c0763d4eea7698889210c45ba':raise ValueError('Frozen A split changed')
 if sha(WEIGHT)!='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a':raise ValueError('Official pretrained weights changed')
 with SPLIT.open(newline='',encoding='utf-8-sig') as f:allrows=list(csv.DictReader(f));fields=list(allrows[0])
 if Counter(r['split_v1'] for r in allrows)!=Counter({'train':484,'val':71,'test':149,'buffer':57,'excluded':223}):raise ValueError('Unexpected frozen pool')
 pool=sorted((r for r in allrows if r['split_v1'] in ('train','val')),key=lambda x:x['filename'])
 if len(pool)!=555 or len({r['filename'] for r in pool})!=555:raise ValueError('Pool membership issue')
 order=list(range(555));random.Random(17).shuffle(order);val={pool[i]['filename'] for i in order[:71]}
 rows=[{**r,'diagnostic_split':('val' if r['filename'] in val else 'train')} for r in pool]
 OUT.mkdir(parents=True,exist_ok=False);manifest=OUT/'manifest.csv'
 with manifest.open('x',newline='',encoding='utf-8') as f:
  w=csv.DictWriter(f,fieldnames=fields+['diagnostic_split']);w.writeheader();w.writerows(rows)
 cells={}
 for typ in ('train','val'):
  cells[typ]={(int(r['grid_row'])+dr,int(r['grid_col'])+dc) for r in rows if r['diagnostic_split']==typ for dr in (0,1) for dc in (0,1)}
 shared=cells['train']&cells['val'];unit=256*256
 valtiles=[r for r in rows if r['diagnostic_split']=='val']
 overlapping=sum(any((int(r['grid_row'])+dr,int(r['grid_col'])+dc) in cells['train'] for dr in (0,1) for dc in (0,1)) for r in valtiles)
 overlap={'method':'union of 512x512 rectangles on 256-pixel frozen component-2 grid; geometry only, includes any NoData',
          'shared_unique_pixels':len(shared)*unit,'val_unique_footprint_pixels':len(cells['val'])*unit,'train_unique_footprint_pixels':len(cells['train'])*unit,
          'fraction_of_val_unique_footprint':len(shared)/len(cells['val']),'fraction_of_train_unique_footprint':len(shared)/len(cells['train']),
          'val_tiles_with_any_train_overlap':overlapping,'val_tiles':71,'tile_sum_val_denominator_pixels':71*512*512,
          'scope':'random_split_diagnostic; spatial overlap is allowed; not a no-leakage evaluation'}
 metadata={'status':'random_split_diagnostic','scope':'A frozen train + val only; not a formal partition or CAS multi-source replication',
           'original_manifest':str(SPLIT.relative_to(ROOT)),'original_manifest_sha256':sha(SPLIT),'manifest_sha256':sha(manifest),
           'pool_counts':{'original_train':484,'original_val':71},'random_counts':{'train':484,'val':71},
           'split_seed':17,'split_algorithm':'sort by filename, Python random.Random(17).shuffle 555 indices; first 71 validation; no replacement',
           'training_seed':17,'A_prime_status':'deferred_no_reliable_uniform_sigma; resolution explanatory share not set',
           'overlap':overlap}
 write(OUT/'metadata.json',metadata)
 config=dict(formal);config.update(status='random_split_diagnostic',data_mode='random_split_diagnostic',training_seeds=[17],seed=17,
     sampling_seed=17,diagnostic_manifest=str(manifest.relative_to(ROOT)),diagnostic_manifest_sha256=sha(manifest),
     diagnostic_adapter_sha256=sha(Path(__file__)),formal_training_config_sha256=sha(FORMAL),validation='diagnostic validation only after 400 updates',
     A_prime_status='deferred_no_reliable_uniform_sigma',resolution_explanatory_share=None)
 write(OUT/'training_config.json',config)
 print(json.dumps({'manifest':str(manifest),'manifest_sha256':sha(manifest),'overlap':overlap},ensure_ascii=False),flush=True)

class RandomDiagnosticDataset(FormalUAVDataset):
    """Use exactly the existing FormalUAVDataset loading and augmentation methods."""
    def __init__(self, ignored_manifest, data_dir, split, normalization=None, augmentation=None, augmentation_seed=None):
        if split not in ('train','val'):raise ValueError('Only random diagnostic train/val allowed')
        path=OUT/'manifest.csv';metadata=json.loads((OUT/'metadata.json').read_text());digest=sha(path)
        if digest!=metadata['manifest_sha256']:raise ValueError('Diagnostic manifest hash mismatch')
        with path.open(newline='',encoding='utf-8') as f:rows=list(csv.DictReader(f))
        if len(rows)!=555 or Counter(r['diagnostic_split'] for r in rows)!=Counter({'train':484,'val':71}):raise ValueError('Invalid diagnostic split counts')
        if len({r['filename'] for r in rows})!=555 or any(r['split_v1'] not in ('train','val') or r['component']!='2' or r['platform']!='UAV' for r in rows):raise ValueError('Unexpected diagnostic pool')
        self.rows=sorted((r for r in rows if r['diagnostic_split']==split),key=lambda r:r['filename'])
        self.manifest_sha256=digest;self.split=split;self.data_dir=Path(data_dir);self.normalization=normalization
        self.augmentation=validate_augmentation(augmentation)
        if self.augmentation and split!='train':raise ValueError('No evaluation augmentation')
        if self.augmentation and (not isinstance(augmentation_seed,int) or augmentation_seed<0):raise ValueError('Invalid seed')
        self.augmentation_seed=augmentation_seed;self.augmentation_epoch=None
        self.samples=[Sample(r['filename'],'train_candidate' if split=='train' else 'val_candidate','2',str(path),digest) for r in self.rows]

def wait_gpu():
 good=0
 while good<3:
  values=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).strip().splitlines()
  if len(values)!=1:raise RuntimeError('Expected exactly one GPU')
  mem,util=map(int,values[0].split(','));ps=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],text=True).strip()
  good=good+1 if mem<512 and util<10 and not ps else 0
  if good<3:time.sleep(5)

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 state={'status':'preflight','scope':'random_split_diagnostic, Moxitaidi only; not formal spatial validation','created_utc':datetime.now(timezone.utc).isoformat()};write(output/'status.json',state)
 try:
  cfgpath=OUT/'training_config.json';cfg=json.loads(cfgpath.read_text());meta=json.loads((OUT/'metadata.json').read_text())
  if sha(Path(__file__))!=cfg['diagnostic_adapter_sha256'] or sha(OUT/'manifest.csv')!=cfg['diagnostic_manifest_sha256'] or sha(FORMAL)!=cfg['formal_training_config_sha256'] or sha(SPLIT)!=meta['original_manifest_sha256']:raise ValueError('Input or adapter hash mismatch')
  if sha(WEIGHT)!='0676ba61b6795bbe1773cffd859882e5e297624d384b6993f7c9e683e722fb8a':raise ValueError('Weight hash mismatch')
  if (cfg['max_updates'],cfg['micro_batch_size'],cfg['gradient_accumulation_steps'],cfg['amp_enabled'],cfg['learning_rate'],cfg['seed'])!=(400,8,1,False,0.0001,17):raise ValueError('Diagnostic settings mismatch')
  if os.statvfs(output).f_bavail*os.statvfs(output).f_frsize<1500000000:raise ValueError('Insufficient disk space')
  wait_gpu();state.update(status='training',manifest_sha256=sha(OUT/'manifest.csv'),config_sha256=sha(cfgpath),weight_sha256=sha(WEIGHT));write(output/'status.json',state)
  fixed_updates.FormalUAVDataset=RandomDiagnosticDataset
  record=fixed_updates.train_fixed(cfgpath,output/'training',400,checkpoint_every=100,training_seed=17)
  cp=output/'training/last.pt'
  if (record['status'],record['successful_updates'],record['skipped_updates'],record['resume'])!=('completed',400,0,None):raise ValueError('Training did not complete as specified')
  if record['identity']['manifest_sha256']!=sha(OUT/'manifest.csv') or record['weight_provenance']['sha256']!=sha(WEIGHT) or not record['weight_provenance']['all_encoder_values_match'] or sha(cp)!=record['checkpoint_sha256']:raise ValueError('Checkpoint provenance mismatch')
  if list((output/'training').glob('*.pt'))!=[cp]:raise ValueError('Unexpected checkpoint copies')
  state.update(status='evaluating',successful_updates=400,checkpoint=str(cp),checkpoint_sha256=sha(cp));write(output/'status.json',state)
  checkpoint=torch.load(cp,map_location='cpu',weights_only=False);c=checkpoint['config'];pre=resolve_preprocessing(c,require_explicit=True)
  model,_=build_deeplabv3plus('resnet50',None);model.load_state_dict(checkpoint['model'],strict=True);model.cuda()
  results={}
  for split,n in (('train',484),('val',71)):
   dataset=RandomDiagnosticDataset(None,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m',split,pre,None,None)
   if len(dataset)!=n:raise ValueError('Evaluation split count mismatch')
   value=evaluate(model,DataLoader(dataset,batch_size=8,shuffle=False,num_workers=0),'cuda:0',threshold=c['threshold'],loss_kind='dice_bce',dice_smooth=c['dice_smooth'],bce_weight=c['bce_weight'],dice_weight=c['dice_weight'])
   results[split]={'samples':n,'augmentation':'none','loss':value['loss'],**value['confusion']['metrics'],'valid_pixels':value['confusion']['valid_pixels']}
   print('EVALUATED',split,json.dumps(results[split]),flush=True)
  summary={'status':'completed','scope':state['scope'],'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'manifest_sha256':sha(OUT/'manifest.csv'),
           'training_seed':17,'successful_updates':400,'overlap':meta['overlap'],'results':results,
           'limitations':['Only Moxitaidi UAV; not a reproduction of all CAS UAV sources.','Random split contains spatial overlap and differs in sample count/composition from existing spatial experiments.','Scores alone neither establish complete implementation correctness nor imply errors.']}
  write(output/'summary.json',summary);state.update(status='completed',finished_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('COMPLETED',flush=True)
 except BaseException as e:
  state.update(status='failed',error=f'{type(e).__name__}: {e}',failed_utc=datetime.now(timezone.utc).isoformat());write(output/'status.json',state);print('FAILED',state['error'],flush=True);raise

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','run']);p.add_argument('--output-dir',type=Path);a=p.parse_args()
 if a.stage=='prepare':prepare()
 elif not a.output_dir:raise SystemExit('--output-dir required')
 else:main(a.output_dir)
