"""Extract required 0.2m img/mask, reuse grid tools, write unassigned block candidates."""
import csv,hashlib,json,shutil,stat,sys,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src/grid_reconstruction'))
from src.data_audit.extract_key_subsets import selected_entries
from src.data_audit.e2_common import sha,read_csv
import find_source_hv_candidates as hv
import build_source_grid as builder
SOURCES={'moxi_uav_02':('Moxi town（UAV-0.2m）.zip','Moxi_UAV_0.2m'),'jiuzhai_uav_02':('Jiuzhai valley (UAV-0.2m).zip','Jiuzhai_UAV_0.2m')}
def invoke(module,args):
 old=sys.argv
 try:sys.argv=[module.__file__,*map(str,args)];module.main()
 finally:sys.argv=old

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--block-side',type=int,default=4096,help='draft relative pixel blocks, not final split');args=p.parse_args()
 out=ROOT/'data/interim/degradation';out.mkdir(exist_ok=True,parents=True)
 plans=[]
 for key,(archive,source) in SOURCES.items():
  path=ROOT/'data/raw/CAS'/archive
  with zipfile.ZipFile(path) as z:
   entries=selected_entries(z);names=[(kind,name) for _,kind,name in entries]
   if len(set(names))!=len(names):raise ValueError('duplicate ZIP names')
   if {name for kind,name in names if kind=='img'}!={name for kind,name in names if kind=='mask'}:raise ValueError('unpaired ZIP')
   if any(stat.S_ISLNK(i.external_attr>>16) for i,_,_ in entries):raise ValueError('ZIP symlink')
   needed=sum(i.file_size for i,_,_ in entries);plans.append((key,path,source,needed))
 free=shutil.disk_usage(ROOT).free;required=sum(p[3] for p in plans)
 print('required bytes',required,'free bytes',free,flush=True)
 if free < required+2*1024**3:raise OSError('Insufficient disk; no files deleted')
 for key,archive,source,needed in plans:
  mapping=out/f'{key}_members.csv'
  if mapping.exists():raise FileExistsError(mapping)
  with mapping.open('x',newline='') as f,zipfile.ZipFile(archive) as z:
   w=csv.DictWriter(f,fieldnames=['archive','member','path','bytes','sha256','status']);w.writeheader()
   for i,kind,name in selected_entries(z):
    target=ROOT/'data/raw/CAS'/source/kind/name
    if not target.resolve().is_relative_to(ROOT) or any(p.is_symlink() for p in [target,*target.parents] if p.is_relative_to(ROOT)):raise ValueError('unsafe output path')
    target.parent.mkdir(parents=True,exist_ok=True);h=hashlib.sha256()
    # Read each ZIP member completely: CRC verified by zipfile.
    if target.exists():
     with z.open(i) as stream:
      for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
     if sha(target)!=h.hexdigest():raise ValueError(f'content collision {target}')
     status='reused_verified'
    else:
     with z.open(i) as stream,target.open('xb') as dest:
      for b in iter(lambda:stream.read(1024*1024),b''):h.update(b);dest.write(b)
     status='extracted'
    w.writerow(dict(archive=str(archive.relative_to(ROOT)),member=i.filename,path=str(target.relative_to(ROOT)),bytes=i.file_size,sha256=h.hexdigest(),status=status))
  print('extracted',source,flush=True)
  hv.DATASETS={key:source};builder.DATASETS={key:source};grid=ROOT/'data/interim/reconstructed_grids'
  invoke(hv,['--dataset',key,'--output',grid/f'{key}_hv_candidates_v1.csv'])
  invoke(builder,['--dataset',key,'--output-dir',grid])
  rows=read_csv(grid/f'{key}_grid_coordinates_v1.csv')
  fields=['source','filename','parent_id','component','grid_row','grid_col','draft_block_row','draft_block_col','split','approved_for_training']
  with (out/f'{key}_spatial_blocks_draft.csv').open('x',newline='') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
   for r in rows:
    w.writerow(dict(source=source,filename=r['filename'],parent_id=source+'/'+r['filename'],component=r['component'],grid_row=r['grid_row'],grid_col=r['grid_col'],draft_block_row=int(r['grid_row'])*256//args.block_side,draft_block_col=int(r['grid_col'])*256//args.block_side,split='unassigned',approved_for_training=False))
  record={'archive':str(archive.relative_to(ROOT)),'archive_sha256':sha(archive),'required_member_bytes':needed,'initial_total_required_bytes':required,'initial_free_bytes':free,'pairs':len(rows),'members_sha256':sha(mapping),'grid_sha256':sha(grid/f'{key}_grid_coordinates_v1.csv'),'draft_block_side_pixels':args.block_side,'split_status':'unassigned; block size and buffer require design confirmation','split_inheritance':'All degraded versions must inherit original parent_id split; boundary-crossing tiles need buffer exclusion before freezing.'}
  (out/f'{key}_preparation.json').write_text(json.dumps(record,indent=2)+'\n');print('prepared',source,len(rows),flush=True)
if __name__=='__main__':main()
