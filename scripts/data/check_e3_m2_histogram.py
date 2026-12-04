"""CPU-only M2 checks and two training-image diagnostics; no training."""
import argparse,json,sys,unittest
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from src.data.e3_training_v1 import E3UnlabeledTargetDataset,E3LabeledSourceDataset,CONFIG as DATA_CONFIG
from src.data.e3_m2_histogram import empirical_cdf_match,select_reference_index,CONFIG as M2_CONFIG
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import read_tile

PROFILE='configs/protocols/current/segformer_mit_b2_imagenet_v1.json'

def main(output):
 output=Path(output).resolve()
 if not output.is_dir() or any(output.iterdir()):raise ValueError('Output directory must exist and be empty')
 torch.set_num_threads(2)
 suite=unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromName(x) for x in ('tests.test_e3_m2_histogram','tests.test_e3_unlabeled_data_v1')])
 check=unittest.TextTestRunner(verbosity=2).run(suite)
 if not check.wasSuccessful():raise RuntimeError('M2 tests failed')
 config=json.loads(M2_CONFIG.read_text());target=E3UnlabeledTargetDataset(PROFILE,None,17);source=E3LabeledSourceDataset(PROFILE,None,17);items=[]
 for index in (0,1):
  row=source.data.rows[index];image,label,valid=read_tile(row,ROOT,512);refindex=select_reference_index(config['reference_seed'],1,index,len(target));ref,refvalid=target.read_raw(refindex,allow_empty=True)
  label_before=label.copy();valid_before=valid.copy();matched,info=empirical_cdf_match(image,valid,ref,refvalid)
  if not np.array_equal(label,label_before) or not np.array_equal(valid,valid_before) or not np.array_equal(matched[:,~valid],image[:,~valid]):raise ValueError('Mask, label, or invalid pixels changed')
  fig,axes=plt.subplots(1,4,figsize=(14,4))
  for ax,img,title in zip(axes[:3],(image,ref,matched),('D source','A train reference','D matched')):
   ax.imshow(np.moveaxis(img,0,-1));ax.set_title(title);ax.axis('off')
  for ch,color in enumerate(('red','green','blue')):
   for data,mask,ls in ((image,valid,':'),(ref,refvalid,'--'),(matched,valid,'-')):
    hist=np.bincount(data[ch][mask],minlength=256).astype(float);total=hist.sum()
    if total:axes[3].plot(np.arange(256),hist/total,color=color,linestyle=ls,alpha=.75,linewidth=.8)
  axes[3].set(title='valid hist: source · ref -- matched —',xlabel='RGB value',ylabel='fraction')
  fig.tight_layout();file=output/f'comparison_{index+1}.png';fig.savefig(file,dpi=100);plt.close(fig)
  items.append({'source_id':row['source']+'/'+row['filename'],'reference_id':'Moxitaidi_UAV_0.6m/'+target.rows[refindex]['filename'],
                'reference_index':refindex,'match':info,'source_valid_pixels':int(valid.sum()),'reference_valid_pixels':int(refvalid.sum()),
                'source_label_and_valid_unchanged':True,'output_dtype':str(matched.dtype),'output_shape':list(matched.shape),'output_min':int(matched.min()),'output_max':int(matched.max()),'figure':str(file)})
 files=[M2_CONFIG,DATA_CONFIG,ROOT/'src/data/e3_m2_histogram.py',ROOT/'src/data/e3_training_v1.py',ROOT/'src/data/inference_validity.py',ROOT/'tests/test_e3_m2_histogram.py',Path(__file__)]
 result={'status':'completed','scope':'CPU-only synthetic tests and two real training-source/reference samples; no adaptation training',
         'completed_utc':datetime.now(timezone.utc).isoformat(),'tests_run':check.testsRun,'tests_passed':True,'enabled_in_formal_training':False,
         'target_labels_read':False,'target_val_test_read':False,'pseudo_labels_generated':False,'input_output':'RGB uint8 CHW [0,255] before normalization',
         'checks':['target label access guarded','disabled delegates exactly','labels and valid mask unchanged before matching and synchronized geometry afterward',
                   'invalid pixels excluded from CDF and unchanged in output','fixed-seed reference selection reproducible','constant/empty inputs yield explicit identity'],
         'samples':items,'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in files},
         'limitation':'Visual appearance is a diagnostic only, not evidence of effective adaptation.'}
 with (output/'run.json').open('x') as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
 print('COMPLETED',json.dumps({'tests':check.testsRun,'samples':len(items),'figures':[x['figure'] for x in items]}),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--output-dir',type=Path,required=True);main(p.parse_args().output_dir)
