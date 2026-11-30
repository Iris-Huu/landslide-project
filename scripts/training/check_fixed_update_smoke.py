"""Check 2 -> 4 recovery and load last.pt through the generic evaluator."""
import csv
import json
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import torch
from src.data.geometric_augmentation import sample_geometry
from src.data_audit.e2_common import sha
from src.metrics.checkpoint_evaluation import evaluate_checkpoints
from src.training.fixed_updates import next_batch_indices


def main():
    base=ROOT/'experiments/uav_A_fixed_update_smoke_v1'
    cp2=base/'stage_2/last.pt';cp4=base/'stage_4/last.pt'
    output=base/'recovery_check';output.mkdir(exist_ok=False)
    result={'status':'started','scope':'two then four updates; generic evaluation uses one A training tile only'}
    try:
        a=torch.load(cp2,map_location='cpu',weights_only=False)
        b=torch.load(cp4,map_location='cpu',weights_only=False)
        if (a['successful_updates'],b['successful_updates'])!=(2,4):raise ValueError('Wrong successful update count')
        if b['history'][:2]!=a['history']:raise ValueError('History did not continue')
        if a['identity']!=b['identity'] or a['config']!=b['config']:raise ValueError('Resume identity mismatch')
        if any(s['step'].item()!=n for ck,n in ((a,2),(b,4)) for s in ck['optimizer']['state'].values() if 'step' in s):
            raise ValueError('Optimizer step counters not continued')
        lr2=a['optimizer']['param_groups'][0]['lr'];lr4=b['optimizer']['param_groups'][0]['lr']
        if lr2!=0.0001 or lr4!=lr2:raise ValueError('Learning rate mismatch')
        epoch=1;position=0;seed=b['config']['seed']
        for item in b['history']:
            selected,epoch,position=next_batch_indices(484,seed,epoch,position,8)
            if [(s['epoch'],s['index']) for s in item['samples']]!=selected:raise ValueError('Data order mismatch')
            if item['data_cursor_after']!={'epoch':epoch,'position':position}:raise ValueError('Data cursor mismatch')
            for sample in item['samples']:
                if sample['geometry']!=list(sample_geometry(seed,sample['epoch'],sample['index'])):
                    raise ValueError('Augmentation RNG mismatch')
        if a['data_cursor']!=b['history'][1]['data_cursor_after'] or b['data_cursor']!={'epoch':epoch,'position':position}:
            raise ValueError('Stored cursor mismatch')
        if torch.equal(a['model']['encoder.conv1.weight'],b['model']['encoder.conv1.weight']):
            raise ValueError('Encoder did not change after recovery')
        sample=b['history'][0]['samples'][0]['filename']
        root=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m';image=root/'img'/sample;mask=root/'mask'/sample
        row={'source':'Moxitaidi_UAV_0.6m','component':'2','grid_row':0,'grid_col':0,
             'img_path':str(image),'mask_path':str(mask),'img_sha256':sha(image),'mask_sha256':sha(mask)}
        manifest=output/'train_tile.csv'
        with manifest.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=row);writer.writeheader();writer.writerow(row)
        protocol={'schema_version':1,'approved_for_evaluation':True,'scope':'smoke: one A training tile only',
            'manifest':str(manifest),'manifest_sha256':sha(manifest),'tile_size':512,'grid_step':256,
            'valid_policy':'valid_mask_v1','threshold':0.5,'max_mosaic_pixels':512*512,
            'block_side_pixels':512,'boundary_tolerance_pixels':2,'bootstrap_replicates':10,'bootstrap_seed':17,
            'runs':[{'id':'smoke','configuration':'smoke','seed':seed,'checkpoint_sha256':sha(cp4),
                     'model':{'architecture':'deeplabv3plus','encoder':'resnet50'}}]}
        protocol_path=output/'protocol.json';protocol_path.write_text(json.dumps(protocol,indent=2)+'\n')
        torch.set_num_threads(2)
        evaluation=evaluate_checkpoints(protocol_path,sha(protocol_path),{'smoke':cp4},output/'evaluation','cuda:0')
        if evaluation['status']!='completed' or evaluation['runs'][0]['preprocessing']!=b['config']['normalization']:
            raise ValueError('Generic evaluator or preprocessing mismatch')
        result.update(status='completed',checkpoint2=str(cp2),checkpoint2_sha256=sha(cp2),
            checkpoint4=str(cp4),checkpoint4_sha256=sha(cp4),successful_updates=[2,4],
            optimizer_steps=[2,4],learning_rates=[lr2,lr4],data_cursor_after_2=a['data_cursor'],
            data_cursor_after_4=b['data_cursor'],history_continuous=True,augmentation_parameters_match=True,
            encoder_changed_after_resume=True,amp_enabled=b['config']['amp_enabled'],
            skipped_updates=b['skipped_updates'],micro_batch_size=8,gradient_accumulation_steps=1,
            actual_effective_batch_size=8,generic_evaluator='completed',evaluation_sample=sample,
            scheduler=b['scheduler'],amp_scaler=b['amp_scaler'],preprocessing=evaluation['runs'][0]['preprocessing'])
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (output/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['status'],output/'run.json',flush=True)


if __name__=='__main__':main()
