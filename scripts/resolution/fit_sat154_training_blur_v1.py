"""Preselect spatially separated train-only SAT154/UAV windows, then fit spectra."""
import argparse,csv,hashlib,json,sys
from functools import lru_cache
from pathlib import Path
import cv2,numpy as np,rasterio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'src/data_audit'))
from compare_sample_spectra import radial_power
from src.data.nodata_v1 import valid_mask_v1
from src.registration.spatial_candidates import native_affine

A=ROOT/'data/interim/splits/e2_equal234_candidates_v1/a_train_pool_audit.csv'
B=ROOT/'data/interim/splits/e2_equal237_candidates_v1/B_candidates.csv'
SPLIT=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
SATGRID=ROOT/'data/interim/reconstructed_grids/satellite_grid_coordinates_v2.csv'
DIAG=ROOT/'data/interim/registration/mosaic_similarity_diagnostic_v1.json'
PREV=ROOT/'data/interim/provenance/sat154_local_offset_diagnostic_v1.json'
SIGMAS=np.round(np.arange(0.,4.001,.1),1)
OFFSETS=[(0,0),(-2,0),(2,0),(0,-2),(0,2),(-4,0),(4,0),(0,-4),(0,4)]

def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def readcsv(p):
 with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def write(path,data):
 with path.open('x') as f:json.dump(data,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n')
def meta(name):
 with np.load(ROOT/'data/interim/registration/mosaics_v1'/name,allow_pickle=False) as z:return json.loads(str(z['metadata'].item()))
def matrix():
 s=meta('satellite_component_154.npz');u=meta('uav_component_2.npz')
 entry=next(x for x in json.loads(DIAG.read_text())['results'] if x['name']=='satellite_component_154')
 m=native_affine(entry['matrix_sat_working_to_uav_working'],s['downsample_factor'],u['downsample_factor'],np.array([s['grid_origin_col'],s['grid_origin_row']])*256,np.array([u['grid_origin_col'],u['grid_origin_row']])*256)
 return m,entry,s,u
@lru_cache(maxsize=24)
def load(image,mask,imagehash,maskhash):
 i=ROOT/image;m=ROOT/mask
 if sha(i)!=imagehash or sha(m)!=maskhash:raise ValueError('Training image/mask hash mismatch: '+str(i))
 with rasterio.Env(GDAL_PAM_ENABLED='NO'):
  with rasterio.open(i) as ds:rgb=ds.read()
  with rasterio.open(m) as ds:label=ds.read(1)
 if rgb.shape!=(3,512,512) or rgb.dtype!=np.uint8 or label.shape!=(512,512) or not np.isin(label,[0,1]).all():raise ValueError('Invalid training tile')
 valid=valid_mask_v1(rgb,label)
 return np.moveaxis(rgb,0,-1).copy(),valid

def local_transform(m,s,u):
 sat=np.array([int(s['grid_col'])*256,int(s['grid_row'])*256],float)
 uav=np.array([int(u['grid_col'])*256,int(u['grid_row'])*256],float)
 return np.column_stack((m[:,:2],m[:,:2]@sat+m[:,2]-uav))
def warp(sat,svalid,mat,dx=0,dy=0):
 m=mat.copy();m[:,2]+=[dx,dy]
 image=cv2.warpAffine(sat,m,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0))
 validity=cv2.warpAffine(svalid.astype(np.float32),m,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
 return cv2.cvtColor(image,cv2.COLOR_RGB2GRAY).astype(np.float32),validity>=0.99999

def prep():
 split=readcsv(SPLIT);train={r['filename'] for r in split if r['split_v1']=='train'}
 if len(train)!=484:raise ValueError('Unexpected frozen A train pool')
 a=[r for r in readcsv(A) if r['filename'] in train];b=[r for r in readcsv(B) if r['component']=='154']
 if len(a)!=484 or len(b)!=234:raise ValueError('Unexpected training pool size')
 grid={r['filename']:r for r in readcsv(SATGRID)};m,entry,sm,um=matrix();candidates=[]
 for s in b:
  sg=grid[s['filename']];sat_xy=np.array([int(sg['grid_col'])*256,int(sg['grid_row'])*256],float)
  for u in a:
   transform=local_transform(m,sg,u);inv=cv2.invertAffineTransform(transform)
   for top in (32,224):
    for left in (32,224):
     corners=np.array([[left-16,top-16,1],[left+272,top-16,1],[left-16,top+272,1],[left+272,top+272,1]])@inv.T
     if corners.min()>=3 and corners.max()<=508:
      xy=[int(u['grid_col'])*256+left+128,int(u['grid_row'])*256+top+128]
      candidates.append({'sat':s,'sg':sg,'uav':u,'top':top,'left':left,'center':xy,'matrix':transform.tolist()})
 if not candidates:raise ValueError('No valid geometric candidates')
 center=np.median(np.asarray([x['center'] for x in candidates]),axis=0);selected=[];rejected=[]
 while candidates and len(selected)<8:
  if selected:
   distances=np.array([min(np.linalg.norm(np.array(x['center'])-np.array(z['center_uav_global_xy'])) for z in selected) for x in candidates])
   idx=int(np.argmax(distances))
   if distances[idx]<1024:break
  else:idx=int(np.argmin([np.linalg.norm(np.asarray(x['center'])-center) for x in candidates]))
  c=candidates.pop(idx);s=c['sat'];u=c['uav'];sat,sv=load(s['img_path'],s['mask_path'],s['img_sha256'],s['mask_sha256']);uav,uv=load(u['img_path'],u['mask_path'],u['img_sha256'],u['mask_sha256'])
  satg,smask=warp(sat,sv,np.asarray(c['matrix']));uavg=cv2.cvtColor(uav,cv2.COLOR_RGB2GRAY).astype(np.float32)
  t,l=c['top'],c['left'];region=np.s_[t-8:t+264,l-8:l+264];v=smask[region]&uv[region]
  # Full common valid support including an 8px perturbation/filter margin.
  cov=float(v.mean());us=uavg[t:t+256,l:l+256];ss=satg[t:t+256,l:l+256]
  def grad(x):
   x=cv2.GaussianBlur(x,(3,3),0.8)
   return cv2.magnitude(cv2.Sobel(x,cv2.CV_32F,1,0),cv2.Sobel(x,cv2.CV_32F,0,1))
  g1,g2=grad(us),grad(ss);corr=float(np.corrcoef(g1.ravel(),g2.ravel())[0,1])
  std1=float(us.std());std2=float(ss.std())
  if cov<1 or not np.isfinite(corr) or corr<.15 or min(std1,std2)<8:
   if len(rejected)<100:rejected.append({'satellite':s['filename'],'uav':u['filename'],'top':t,'left':l,'valid_fraction_with_margin':cov,'gradient_ncc':corr if np.isfinite(corr) else None,'gray_std':[std1,std2]})
   continue
  selected.append({'satellite':s['filename'],'uav':u['filename'],'satellite_row':c['sg'],'satellite_record':s,'uav_record':u,'window_top_left_uav_tile_yx':[t,l],
   'center_uav_global_xy':c['center'],'satellite_to_uav_tile_matrix':c['matrix'],'common_valid_fraction_with_8px_margin':cov,
   'gradient_correlation_zero_offset':corr,'gray_std_uav_sat':[std1,std2],
   'selection_reason':'frozen A train tile + adopted B154 tile; 256px window and 8px margin fully common valid; gradient correlation >=0.15; both grayscale std >=8; max-min 1024px spatial spacing; no spectral fit used'})
 print('geometric candidates',len(candidates)+len(selected)+len(rejected),'selected',len(selected),'rejected_saved',len(rejected),flush=True)
 return {'status':'windows_fixed_before_sigma_fitting','scope':'SAT154 versus UAV; frozen training tiles only',
 'selection_fixed_in_advance':{'max_windows':8,'window_px':256,'window_top_left_candidates':[32,224],'min_center_separation_uav_px':1024,'common_valid_with_margin_px':8,'min_valid_fraction':1.0,'min_gradient_correlation':0.15,'min_grayscale_std':8,'position_rule':'first nearest median candidate center; next farthest from chosen centers; deterministic candidate-order tie break','no_sigma_used':True},
 'method_fixed_in_advance':{'radial_method':'src/data_audit/compare_sample_spectra.py radial_power: mean subtract, 2D Hann, FFT power, 64 radial bins 0-0.5 cycles/pixel','reference_band':'0.02 <= f < 0.08 cycles/UAV pixel','fit_band':'0.04 <= f < 0.20 cycles/UAV pixel','objective':'mean squared difference of natural log low-frequency-normalized radial power','sigma_uav_original_pixels':{'min':0,'max':4,'step':0.1},'offset_sensitivity_xy_uav_pixels':OFFSETS,'upsampling':'SAT warped once to UAV native pixel grid with bilinear interpolation; validity also bilinear requiring full support; UAV stays native','caveat':'Warp interpolation contributes blur; fitted extra Gaussian cannot be identified as absolute sensor PSF or GSD'},
 'inputs_sha256':{str(x.relative_to(ROOT)):sha(x) for x in (A,B,SPLIT,SATGRID,DIAG,PREV,ROOT/'src/data_audit/fit_gaussian_spectra.py',ROOT/'src/data_audit/compare_sample_spectra.py')},
 'native_sat_to_uav_matrix':m.tolist(),'native_scale':float(np.linalg.norm(m[:,:2],axis=0).mean()),'registration_limitation':entry['limitation'],'selected':selected,'rejected_examples':rejected}

def spectra(sat,uav,t,l):
 region=np.s_[t:t+256,l:l+256];freq,sp=radial_power(sat[region]);low=(freq>=.02)&(freq<.08);band=(freq>=.04)&(freq<.20);sref=float(np.nanmean(sp[low]));sn=sp/sref;scores=[];spectra=[]
 if not np.isfinite(sref) or sref<=0:raise ValueError('Invalid satellite low-frequency power')
 for sigma in SIGMAS:
  blurred=uav if sigma==0 else cv2.GaussianBlur(uav,(0,0),sigmaX=float(sigma),sigmaY=float(sigma))
  _,power=radial_power(blurred[region]);ref=float(np.nanmean(power[low]));un=power/ref
  good=band&np.isfinite(sn)&np.isfinite(un)&(sn>0)&(un>0)
  if not good.all() and good.sum()<10:raise ValueError('Insufficient fit frequencies')
  scores.append(float(np.mean((np.log(sn[good])-np.log(un[good]))**2)));spectra.append(un)
 index=int(np.argmin(scores));valid=band&np.isfinite(sn)&np.isfinite(spectra[index])&(sn>0)&(spectra[index]>0)
 return {'sigma':float(SIGMAS[index]),'score':scores[index],'score_zero':scores[0],'boundary':index in (0,len(SIGMAS)-1),'scores':scores,'frequency':freq[valid].tolist(),'sat_normalized':sn[valid].tolist(),'uav_normalized_best':spectra[index][valid].tolist(),'log_residual':(np.log(sn[valid])-np.log(spectra[index][valid])).tolist()}

def fit(manifest,out):
 selected=manifest['selected'];result=[]
 for n,c in enumerate(selected,1):
  s=c['satellite_record'];u=c['uav_record'];sat,sv=load(s['img_path'],s['mask_path'],s['img_sha256'],s['mask_sha256']);uav,uv=load(u['img_path'],u['mask_path'],u['img_sha256'],u['mask_sha256']);uavg=cv2.cvtColor(uav,cv2.COLOR_RGB2GRAY).astype(np.float32);t,l=c['window_top_left_uav_tile_yx'];offsets=[]
  for dx,dy in OFFSETS:
   sg,sm=warp(sat,sv,np.asarray(c['satellite_to_uav_tile_matrix']),dx,dy)
   if not (sm[t:t+256,l:l+256]&uv[t:t+256,l:l+256]).all():raise ValueError('Offset invalidates common support')
   r=spectra(sg,uavg,t,l);offsets.append({'offset_xy':[dx,dy],**r})
  main=offsets[0];delta=max(abs(r['sigma']-main['sigma']) for r in offsets)
  item={'window':n,'satellite':c['satellite'],'uav':c['uav'],'center_uav_global_xy':c['center_uav_global_xy'],'fit':main,'offset_fits':offsets,
        'max_abs_sigma_change_under_4px':delta,'relative_improvement_vs_zero':(main['score_zero']-main['score'])/main['score_zero'] if main['score_zero'] else 0}
  result.append(item);print('window',n,c['satellite'],c['uav'],'sigma',main['sigma'],'error',round(main['score'],4),'offset_sigma_change',round(delta,2),flush=True)
 sig=np.array([r['fit']['sigma'] for r in result]);stable=[r for r in result if r['max_abs_sigma_change_under_4px']<=.3 and not r['fit']['boundary'] and r['relative_improvement_vs_zero']>=.05]
 summary={'windows':len(result),'median_sigma_uav_pixels':float(np.median(sig)) if len(sig) else None,'q25_sigma':float(np.percentile(sig,25)) if len(sig) else None,'q75_sigma':float(np.percentile(sig,75)) if len(sig) else None,'mad_sigma':float(np.median(abs(sig-np.median(sig)))) if len(sig) else None,'at_lower_boundary':sum(r['fit']['sigma']==0 for r in result),'at_upper_boundary':sum(r['fit']['sigma']==4 for r in result),'stable_nonboundary_5pct_improvement_count':len(stable),'criterion':'stable if max sigma change under +/-4px <=0.3, interior optimum, >=5% objective improvement versus zero; diagnostic, not sensor-PSF certification'}
 write(out/'fit_results.json',{'status':'completed','selection_sha256':sha(out/'windows.json'),'summary':summary,'results':result,'limitations':['Nominal alignment is diagnostic and may vary locally; no registration search performed.','Bilinear warping itself changes spectral power.','Common validity is conservative edge-connected black ignoring labels only where negative; no test/validation/buffer images used.','Window samples may still share scene characteristics; not statistically independent.']})
 if result:
  fig,axes=plt.subplots(len(result),2,figsize=(11,2.4*len(result)),squeeze=False)
  for i,r in enumerate(result):
   f=r['fit'];axes[i,0].plot(f['frequency'],f['sat_normalized'],label='SAT warped');axes[i,0].plot(f['frequency'],f['uav_normalized_best'],label='UAV fitted');axes[i,0].set_yscale('log');axes[i,0].set_title(f"{i+1}: σ={f['sigma']:.1f}, MSE={f['score']:.3f}");axes[i,0].legend(fontsize=7)
   axes[i,1].plot(f['frequency'],f['log_residual']);axes[i,1].axhline(0,color='black',lw=.5);axes[i,1].set_title('log-power residual')
  fig.tight_layout();fig.savefig(out/'spectra_and_residuals.png',dpi=120);plt.close(fig)
  fig,ax=plt.subplots(figsize=(8,4));
  for i,r in enumerate(result):ax.plot(SIGMAS,r['fit']['scores'],label=f"{i+1}")
  ax.set(xlabel='extra Gaussian sigma (UAV pixels)',ylabel='log spectrum MSE');ax.legend(ncol=4,fontsize=8);fig.tight_layout();fig.savefig(out/'objective_curves.png',dpi=120);plt.close(fig)
 print(json.dumps(summary,ensure_ascii=False),flush=True)

def main():
 p=argparse.ArgumentParser();p.add_argument('stage',choices=['select','fit']);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args();out=a.output_dir.resolve()
 if a.stage=='select':
  out.mkdir(parents=True,exist_ok=True)
  if any(out.iterdir()):raise FileExistsError('Selection output directory must be empty')
  write(out/'windows.json',prep())
 else:
  path=out/'windows.json';manifest=json.loads(path.read_text());
  for name,digest in manifest['inputs_sha256'].items():
   if sha(ROOT/name)!=digest:raise ValueError('Input changed: '+name)
  fit(manifest,out)
if __name__=='__main__':main()
