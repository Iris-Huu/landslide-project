"""Bounded group-wise B search against TRAIN-only UAV mosaic, no test imagery."""
import csv,json,sys
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import rasterio
from scipy.signal import correlate
from src.data_audit.e2_common import read_csv,sha

def mosaic(rows,folder,factor):
 top=min(int(r['grid_row']) for r in rows);left=min(int(r['grid_col']) for r in rows)
 h=(max(int(r['grid_row']) for r in rows)-top)*256//factor+512//factor;w=(max(int(r['grid_col']) for r in rows)-left)*256//factor+512//factor
 total=np.zeros((h,w),np.float32);count=np.zeros((h,w),np.uint16)
 for r in rows:
  with rasterio.open(folder/r['filename']) as ds:image=np.moveaxis(ds.read(),0,-1)
  tile=cv2.resize(cv2.cvtColor(image,cv2.COLOR_RGB2GRAY),(512//factor,512//factor),interpolation=cv2.INTER_AREA)
  y=(int(r['grid_row'])-top)*256//factor;x=(int(r['grid_col'])-left)*256//factor
  total[y:y+tile.shape[0],x:x+tile.shape[1]]+=tile;count[y:y+tile.shape[0],x:x+tile.shape[1]]+=1
 return total/np.maximum(count,1),count>0,(top*256,left*256)

def gradient(a,mask):
 a=cv2.GaussianBlur(a,(3,3),.8);g=cv2.magnitude(cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1))
 return g,cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(np.float32)

def ncc(a,ma,b,mb,minimum_overlap=.8):
 corr=lambda x,y:correlate(x,y,mode='full',method='fft').astype(np.float32)
 n=np.maximum(corr(ma,mb),0);safe=np.maximum(n,1);sa=corr(a*ma,mb);sb=corr(ma,b*mb);aa=corr(a*a*ma,mb);bb=corr(ma,b*b*mb);ab=corr(a*ma,b*mb)
 den=np.sqrt(np.maximum(aa-sa*sa/safe,0)*np.maximum(bb-sb*sb/safe,0));score=np.full(n.shape,-np.inf,np.float32)
 np.divide(ab-sa*sb/safe,den,out=score,where=(n>=max(32,minimum_overlap*mb.sum()))&(den>1e-5))
 return np.clip(score,-1,1) if np.isfinite(score).all() else np.where(np.isfinite(score),np.clip(score,-1,1),-np.inf)

def main():
 import argparse
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.output.exists():raise FileExistsError(a.output)
 cv2.setNumThreads(2);satpath=ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv';upath=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv';sat=read_csv(satpath);uav=read_csv(upath)
 # Previous 154/158/148 group searches are not repeated. Remaining large groups first.
 sizes=Counter(r['component'] for r in sat);groups=[k for k,n in sizes.most_common() if k not in {'154','158','148'} and n>=9][:5]
 train=[r for r in uav if r['split_v1']=='train'];ug,um,origin=mosaic(train,ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m/img',16);ug,um=gradient(ug,um)
 holdouts=[r for r in uav if r['split_v1'] in ('val','test')];records=[];candidates=[]
 for group in groups:
  rows=[r for r in sat if r['component']==group];sg,sm,so=mosaic(rows,ROOT/'data/raw/CAS/Moxitaidi_SAT/img',2);trials=[]
  for scale in [.9,1.,1.1,1.8,2.,2.2]:
   size=(max(3,round(sg.shape[1]*scale/8)),max(3,round(sg.shape[0]*scale/8)))
   small=cv2.resize(sg,size,interpolation=cv2.INTER_AREA);mask=cv2.resize(sm.astype(np.float32),size,interpolation=cv2.INTER_AREA)>.999;small,mask=gradient(small,mask)
   if mask.sum()<32:continue
   scores=ncc(ug,um,small,mask)
   if not np.isfinite(scores).any():continue
   y,x=np.unravel_index(np.argmax(scores),scores.shape);peak=float(scores[y,x]);other=scores.copy();other[max(0,y-4):y+5,max(0,x-4):x+5]=-np.inf;second=float(other.max()) if np.isfinite(other).any() else None
   trials.append({'native_scale_hypothesis':scale,'gradient_ncc':peak,'second_peak_outside_4_coarse_pixels':second,'translation_native_xy':[int((x-small.shape[1]+1)*16+origin[1]),int((y-small.shape[0]+1)*16+origin[0])]})
  best=max(trials,key=lambda t:t['gradient_ncc']) if trials else None
  # A coarse peak alone is never a reliable location: high peaks become review items,
  # not admitted samples. No independent coarse-to-local evidence is invented.
  status='no_supported_location' if best is None or best['gradient_ncc']<.6 else 'local_confirmation_needed_not_admitted'
  record={'component':group,'tiles':len(rows),'priority':'remaining size>=9, largest first','trials':trials,'best':best,'status':status,'added_candidates':0}
  records.append(record);print(group,len(rows),status,None if best is None else best['gradient_ncc'],flush=True)
 payload={'scope':'Incremental group search; UAV TRAIN RGB only, holdout coordinate metadata only; no mask or model scores.', 'method':'Existing gradient masked normalized FFT correlation method; native scale hypotheses bracket prior group evidence near 1 and SAT100 near 2, not forced equal.', 'input_sha256':{str(satpath.relative_to(ROOT)):sha(satpath),str(upath.relative_to(ROOT)):sha(upath)},'not_repeated':['154','158','148'],'searched':records,'stop_rule':'No location supported by conservative gradient peak; small groups without independent clues not exhausted. Any strong coarse peak requires local confirmation before geometric admission.','new_candidates':0,'existing_candidate_count':234,'candidate_approval_unchanged':True,'unsearched_remaining_groups':[{'component':k,'tiles':n} for k,n in sizes.most_common() if k not in set(groups)|{'154','158','148'}]}
 a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(payload,indent=2)+'\n')
if __name__=='__main__':main()
