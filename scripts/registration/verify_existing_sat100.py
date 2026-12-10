"""Check the two prior SAT100 anchor transforms with independent image windows."""
import argparse,json,sys,warnings
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2,numpy as np,rasterio
from scripts.registration.incremental_b_groups import mosaic
from src.data_audit.e2_common import read_csv,sha
from src.registration.spatial_candidates import native_corners,conservative_gap
warnings.filterwarnings('ignore',category=rasterio.errors.NotGeoreferencedWarning)

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2);rows=read_csv(ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv');hold=[r for r in rows if r['split_v1'] in ['val','test']];matrices=[]
 for name,file in [('luding_UAV0519.tif','sat100_uav0519_anchor_check_result.json'),('luding_UAV0533.tif','sat100_uav0533_neighbor_result.json')]:
  r=next(r for r in rows if r['filename']==name);m=np.array(json.loads((ROOT/'data/interim/registration'/file).read_text())['transform_satellite_to_uav']);m[:,2]+=np.array([int(r['grid_col']),int(r['grid_row'])])*256;matrices.append(m)
 source_row={'grid_row':0,'grid_col':0};corners=[native_corners(m,source_row) for m in matrices];maxdiff=float(np.linalg.norm(corners[0]-corners[1],axis=1).max());lo=np.minimum(corners[0].min(axis=0),corners[1].min(axis=0))-256;hi=np.maximum(corners[0].max(axis=0),corners[1].max(axis=0))+256
 selected=[r for r in rows if r['component']=='2' and int(r['grid_col'])*256<hi[0] and int(r['grid_col'])*256+512>lo[0] and int(r['grid_row'])*256<hi[1] and int(r['grid_row'])*256+512>lo[1]]
 target,tm,to=mosaic(selected,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',2)
 with rasterio.open(ROOT/'data/raw/CAS/Moxitaidi_SAT/img/Moxitaidi_Satellite100.tif') as ds:rgb=np.moveaxis(ds.read(),0,-1)
 source=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32);m=matrices[0];work=np.column_stack([m[:,:2]/2,(m[:,2]-np.array([to[1],to[0]]))/2]);warp=cv2.warpAffine(source,work,(target.shape[1],target.shape[0]));mask=cv2.warpAffine(np.ones(source.shape,np.uint8),work,(target.shape[1],target.shape[0]),flags=cv2.INTER_NEAREST)>0;support=mask&tm;windows=[]
 for y in range(64,target.shape[0]-63,128):
  for x in range(64,target.shape[1]-63,128):
   sl=np.s_[y-64:y+64,x-64:x+64];v=support[sl]
   if v.mean()<.8:continue
   aa=warp[sl][v];bb=target[sl][v]
   if min(aa.std(),bb.std())<8:continue
   windows.append({'center_uav_native_xy':[x*2+to[1],y*2+to[0]],'gray_ncc':float(np.corrcoef(aa,bb)[0,1]),'pixels':int(v.sum())})
 good=[w for w in windows if w['gray_ncc']>=.45];span=np.ptp(np.array([w['center_uav_native_xy'] for w in good]),axis=0) if len(good)>1 else np.zeros(2);gaps=[conservative_gap(c,hold) for c in corners];reliable=maxdiff<=32 and len(good)>=3 and min(span)>=256 and min(gaps)>=640
 payload={'component':'100','filename':'Moxitaidi_Satellite100.tif','scope':'Two separately estimated prior neighbor transforms and manual records, supplemented with separate raster windows. Prior manual-point independence is not asserted; these are not external GCPs. No labels used.','native_transforms_from_two_anchors':[m.tolist() for m in matrices],'maximum_native_corner_disagreement':maxdiff,'windows':windows,'good_windows':len(good),'support_span_native_xy':span.tolist(),'min_holdout_gaps_for_two_models':gaps,'reliable_and_robust':bool(reliable),'approved_for_training':False,'uav_native_corners_for_two_models':[c.tolist() for c in corners]}
 a.output.write_text(json.dumps(payload,indent=2)+'\n');print('max corner disagreement',maxdiff,'good windows',len(good),'gaps',gaps,'reliable',reliable)
if __name__=='__main__':main()
