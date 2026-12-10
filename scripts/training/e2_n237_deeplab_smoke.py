"""Two independent-init updates per E2 unit; training tiles only."""
import csv
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from src.data.e2_training_v1 import E2TrainingDataset
from src.data.geometric_augmentation import sample_geometry
from src.data.preprocessing import preprocess_rgb_uint8
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import evaluate_checkpoints, read_tile
from src.training.fixed_updates import train_fixed

CONFIG=ROOT/'configs/protocols/current/e2_n237_deeplab_development_v1.json'
REGISTRY=ROOT/'configs/protocols/current/e2_n237_data_manifest_v1.json'
PROFILE=ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json'


def transform(t,h,v,k):
    if h:t=torch.flip(t,(-1,))
    if v:t=torch.flip(t,(-2,))
    return torch.rot90(t,k,(-2,-1))


def main():
    root=Path(tempfile.mkdtemp(prefix='e2_n237_deeplab_smoke_',dir=ROOT/'experiments'))
    summary={'status':'started','scope':'two optimizer updates per unit; train tiles only; not a formal experiment',
             'config':str(CONFIG),'config_sha256':sha(CONFIG),'units':{}}
    try:
        cfg=json.loads(CONFIG.read_text());profile=json.loads(PROFILE.read_text())
        for unit in 'ABCD':
            data=E2TrainingDataset(REGISTRY,unit,profile['preprocessing'],cfg['augmentation'],cfg['seed'])
            known={(r['source'],r['filename'],r['img_path'],r['mask_path']) for r in data.rows}
            actual_reads=[]
            def guarded_read(row,base,side):
                key=(row['source'],row['filename'],row['img_path'],row['mask_path'])
                if key not in known or row['unit']!=unit:raise AssertionError('Read outside unit training manifest')
                actual_reads.append({'source':row['source'],'filename':row['filename']})
                return read_tile(row,base,side)
            with (patch('src.training.fixed_updates.FormalUAVDataset',side_effect=AssertionError('Target dataset access prohibited during smoke')),
                  patch('src.data.e2_training_v1.read_tile',side_effect=guarded_read)):
                run=train_fixed(CONFIG,root/unit/'training',2,unit=unit)
            if run['successful_updates']!=2 or run['attempts']!=2 or run['skipped_updates']!=0:
                raise ValueError(f'{unit}: unexpected optimizer updates')
            if len(actual_reads)!=16 or any(h['output_shape']!=[8,1,512,512] or not h['gradients_finite'] or
                h['gradient_tensor_count']<1 or h['valid_pixels']<=0 for h in run['history']):
                raise ValueError(f'{unit}: invalid batch, output, gradients or validity')
            expected_sources={r['source'] for r in data.rows};used_sources={r['source'] for r in actual_reads}
            if used_sources!=expected_sources:raise ValueError(f'{unit}: source not covered: {expected_sources-used_sources}')
            # Compare transformed normalized pixels, labels, and valid masks to an
            # independent tensor flip/rotation for at least one tile per source.
            checked={}
            for h in run['history']:
                for sample in h['samples']:
                    source=sample['source']
                    if source in checked:continue
                    index=sample['index'];epoch=sample['epoch'];data.set_epoch(epoch)
                    got=data[index]; raw,label,valid=read_tile(data.rows[index],ROOT,512)
                    original=(torch.from_numpy(preprocess_rgb_uint8(raw,profile['preprocessing']).copy()),
                              torch.from_numpy(label.copy()).unsqueeze(0).float(),
                              torch.from_numpy(valid.copy()).unsqueeze(0))
                    geom=sample_geometry(cfg['seed'],epoch,index)
                    if not all(torch.equal(a,transform(b,*geom)) for a,b in zip(got,original)):
                        raise ValueError(f'{unit}: inconsistent augmentation {source}')
                    if int(got[2].sum())!=int(valid.sum()) or int((got[1]*got[2]).sum())!=int(((label==1)&valid).sum()):
                        raise ValueError(f'{unit}: changed valid or positive count {source}')
                    checked[source]={'sample_id':sample['sample_id'],'geometry':list(geom),
                                     'valid_pixels':int(valid.sum()),'alignment_and_counts_match':True}
            if set(checked)!=expected_sources:raise ValueError(f'{unit}: incomplete synchronization checks')
            train_dir=root/unit/'training';cp=train_dir/'last.pt'
            if sorted(p.name for p in train_dir.iterdir())!=['last.pt','run.json']:
                raise ValueError(f'{unit}: unexpected checkpoints')
            first=run['history'][0]['samples'][0]; row=data.rows[first['index']]
            evalrow={'source':row['source'],'component':'smoke_training_only','grid_row':0,'grid_col':0,
                     'img_path':str((ROOT/row['img_path']).resolve()),'mask_path':str((ROOT/row['mask_path']).resolve()),
                     'img_sha256':row['img_sha256'],'mask_sha256':row['mask_sha256']}
            manifest=root/unit/'evaluation_train_tile.csv'
            with manifest.open('x',newline='') as f:
                w=csv.DictWriter(f,fieldnames=evalrow);w.writeheader();w.writerow(evalrow)
            protocol={'schema_version':1,'approved_for_evaluation':True,'scope':'engineering smoke on one unit training tile, not formal E2',
                'manifest':str(manifest),'manifest_sha256':sha(manifest),'tile_size':512,'grid_step':256,
                'valid_policy':'valid_mask_v1','threshold':0.5,'max_mosaic_pixels':512*512,
                'block_side_pixels':512,'boundary_tolerance_pixels':2,'bootstrap_replicates':10,'bootstrap_seed':17,
                'runs':[{'id':'smoke','configuration':'smoke','seed':cfg['seed'],'checkpoint_sha256':sha(cp),
                         'model':{'architecture':'deeplabv3plus','encoder':'resnet50'}}]}
            path=root/unit/'evaluation_protocol.json';path.write_text(json.dumps(protocol,indent=2)+'\n')
            result=evaluate_checkpoints(path,sha(path),{'smoke':cp},root/unit/'evaluation','cuda:0')
            if result['status']!='completed' or result['runs'][0]['preprocessing']!=profile['preprocessing']:
                raise ValueError(f'{unit}: generic evaluation failed')
            summary['units'][unit]={'status':'completed','training_manifest':str(data.manifest_path),
                'manifest_sha256':data.manifest_sha256,'successful_updates':2,'batch_size':8,
                'skipped_updates':0,'losses':[h['loss'] for h in run['history']],
                'gradients_finite':all(h['gradients_finite'] for h in run['history']),
                'output_shapes':[h['output_shape'] for h in run['history']],
                'batch_valid_pixels':[h['valid_pixels'] for h in run['history']],
                'source_counts':dict(Counter(r['source'] for r in actual_reads)),
                'source_synchronization_checks':checked,'target_validation_loader_guard':'passed',
                'all_training_reads_in_manifest':True,'target_test_access':False,
                'checkpoint':str(cp),'checkpoint_sha256':sha(cp),'generic_evaluation':'completed',
                'pretrained_sha256':run['weight_provenance']['sha256'],
                'initial_model_state_sha256':run['weight_provenance']['initial_model_state_sha256']}
            print(unit,'completed',flush=True)
        hashes={v['initial_model_state_sha256'] for v in summary['units'].values()}
        if len(hashes)!=1:raise ValueError('Units did not start from same independently initialized state')
        summary.update(status='completed',independent_initializations_identical=True)
    except BaseException as exc:
        summary.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (root/'summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False,allow_nan=False)+'\n')
        print('smoke record:',root/'summary.json',flush=True)


if __name__=='__main__':main()
