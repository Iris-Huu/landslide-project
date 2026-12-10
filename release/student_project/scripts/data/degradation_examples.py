"""Generate only a few implementation-check samples, never a formal spatial split."""
import csv,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import rasterio
from PIL import Image,ImageDraw
from src.data.degradation import degrade_to_gsd
from src.data.nodata_v1 import valid_mask_v1
from src.data_audit.e2_common import sha

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-dir',type=Path,required=True);p.add_argument('--per-source',type=int,default=2);a=p.parse_args()
 if not 1<=a.per_source<=3:raise ValueError('This entry is limited to 1-3 implementation examples per source')
 a.output_dir.mkdir(exist_ok=False,parents=True);records=[]
 for source in ['Moxi_UAV_0.2m','Jiuzhai_UAV_0.2m']:
  images=sorted((ROOT/'data/raw/CAS'/source/'img').glob('*.tif'))[:a.per_source]
  for ip in images:
   mp=ip.parent.parent/'mask'/ip.name
   with rasterio.Env(GDAL_PAM_ENABLED='NO'):
    with rasterio.open(ip) as ds:image=ds.read()
    with rasterio.open(mp) as ds:label=ds.read(1)
   valid=valid_mask_v1(image,label);parent=source+'/'+ip.name;panels=[Image.fromarray(np.moveaxis(image,0,-1))];params=[]
   np.savez_compressed(a.output_dir/(source+'_'+ip.stem+'_original.npz'),image=image,label=label,valid=valid)
   for target in [.5,1.,2.,4.]:
    out,y,v,meta=degrade_to_gsd(image,label,valid,.2,target)
    if not np.array_equal(y,label) or not np.array_equal(v,valid):raise ValueError('Alignment changed')
    name=source+'_'+ip.stem+f'_{target:g}m.npz';np.savez_compressed(a.output_dir/name,image=out,label=y,valid=v)
    meta.update(parent_id=parent,output=name,output_sha256=sha(a.output_dir/name));params.append(meta);panels.append(Image.fromarray(np.moveaxis(out,0,-1)))
   canvas=Image.new('RGB',(5*512,540),'white');draw=ImageDraw.Draw(canvas)
   for i,panel in enumerate(panels):canvas.paste(panel,(i*512,28));draw.text((i*512+5,5),['original nominal 0.2m','nominal 0.5m','nominal 1m','nominal 2m','nominal 4m'][i],fill='black')
   preview=source+'_'+ip.stem+'_preview.png';canvas.save(a.output_dir/preview)
   records.append({'parent_id':parent,'split':'unassigned','role':'implementation_check_candidate_only_not_frozen_training','image_sha256':sha(ip),'mask_sha256':sha(mp),'preview':preview,'variants':params})
 (a.output_dir/'parameters.json').write_text(json.dumps({'status':'implementation_examples_only','source_sha256':sha(ROOT/'src/data/degradation.py'),'original_split':'unassigned; replace via frozen original manifest and inherit_variants before experiments','samples':records},indent=2)+'\n');print('implementation example parents',len(records))
if __name__=='__main__':main()
