"""Compare training validation and general tile input paths on two A training tiles."""
import argparse
import json
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.preprocessing import resolve_preprocessing
from src.data_audit.e2_common import sha
from src.metrics.binary_segmentation import ConfusionMatrix
from src.metrics.checkpoint_evaluation import read_tile, prepare_tile_input
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate
from scripts.training.uav_a_v1 import load_pretrained_config


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    args=p.parse_args(); out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=False)
    result={'status':'started','scope':'two A train tiles only; untrained pretrained smoke model is not a result', 'checks':[]}
    try:
        torch.set_num_threads(2);torch.manual_seed(17)
        manifest=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
        data=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
        summary=json.loads((ROOT/'experiments/results/uav_A_v1_training_summary.json').read_text())
        old=summary['runs'][0]['checkpoints']['best.pt']; oldpath=ROOT/old['path']
        if sha(oldpath)!=old['sha256']: raise ValueError('Historical checkpoint hash mismatch')
        profile_path=ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_v1.json'
        profile, weights=load_pretrained_config(profile_path)
        # A temporary checkpoint makes both routes use precisely the same model state.
        with tempfile.TemporaryDirectory() as folder:
            model, provenance=build_deeplabv3plus('resnet50',weights)
            smoke_checkpoint=Path(folder)/'smoke.pt'
            torch.save({'model':model.state_dict(), 'config':{'normalization':profile['preprocessing']}},smoke_checkpoint)
            smoke_sha=sha(smoke_checkpoint)
            del model
            for name,path,digest in [('historical_seed17_best',oldpath,old['sha256']),('untrained_pretrained_smoke',smoke_checkpoint,smoke_sha)]:
                ck=torch.load(path,map_location='cpu',weights_only=False)
                prep=resolve_preprocessing(ck['config'],require_explicit=True)
                dataset=FormalUAVDataset(manifest,data,'train',prep)
                # The first two sorted training tiles include real ignored pixels.
                chosen=[dataset[i] for i in (0,1)]
                x,y,v=(torch.stack([item[k] for item in chosen]) for k in range(3))
                rows=[]
                for i in (0,1):
                    filename=dataset.samples[i].filename
                    img=data/'img'/filename; mask=data/'mask'/filename
                    rows.append({'img_path':str(img),'mask_path':str(mask),'img_sha256':sha(img),'mask_sha256':sha(mask)})
                raw=[read_tile(row,ROOT,512) for row in rows]
                x_general=torch.cat([prepare_tile_input(img,prep,'cpu') for img,_,_ in raw])
                y_general=torch.stack([torch.from_numpy(label.copy()).unsqueeze(0).float() for _,label,_ in raw])
                v_general=torch.stack([torch.from_numpy(valid.copy()).unsqueeze(0) for _,_,valid in raw])
                if not torch.equal(x,x_general) or not torch.equal(y,y_general) or not torch.equal(v,v_general):
                    raise ValueError('Training and generic input tensors differ')
                if not (~v).any(): raise ValueError('Check batch has no NoData pixels')
                model,_=build_deeplabv3plus('resnet50',None)
                model.load_state_dict(ck['model'],strict=True);model.to(args.device);model.train()
                before={k:t.detach().cpu().clone() for k,t in model.state_dict().items()}
                captured=[]
                hook=model.register_forward_hook(lambda m,i,o:captured.append(o.detach().cpu().clone()))
                batches=[(x[i:i+1],y[i:i+1],v[i:i+1]) for i in range(len(x))]
                generic_batches=[(x_general[i:i+1],y_general[i:i+1],v_general[i:i+1]) for i in range(len(x))]
                train_result=evaluate(model,batches,args.device,loss_kind='dice_bce')
                generic_result=evaluate(model,generic_batches,args.device,loss_kind='dice_bce')
                hook.remove()
                state_equal=all(torch.equal(before[k],t.detach().cpu()) for k,t in model.state_dict().items())
                logits_equal=all(torch.equal(a,b) for a,b in zip(captured[:2],captured[2:])); metrics_equal=train_result['confusion']==generic_result['confusion']
                pred=torch.sigmoid(torch.cat(captured[:2]))>=.5
                changed=pred.clone();changed[~v]=~changed[~v]
                meter1=ConfusionMatrix();meter2=ConfusionMatrix()
                for a,b,c,d in zip(pred,changed,y,v):
                    meter1.update(a.numpy(),c.numpy(),d.numpy());meter2.update(b.numpy(),c.numpy(),d.numpy())
                mask_invariant=meter1.result()==meter2.result()
                if not all((state_equal,logits_equal,metrics_equal,mask_invariant,model.training)):
                    raise ValueError('Evaluation consistency check failed')
                result['checks'].append({'case':name,'checkpoint_sha256':digest,'preprocessing':prep,
                    'samples':[dataset.samples[i].filename for i in (0,1)],'manifest_sha256':sha(manifest),
                    'input_tensors_equal':True,'logits_and_predictions_equal':logits_equal,
                    'metrics_equal':metrics_equal,'state_and_batchnorm_unchanged':state_equal,
                    'training_mode_restored':model.training,'ignored_pixels':int((~v).sum()),
                    'ignored_prediction_changes_do_not_affect_metrics':mask_invariant,
                    'valid_pixels':train_result['confusion']['valid_pixels']})
        result['pretrained_smoke_weights']=provenance
        result['status']='completed'
    except BaseException as exc:
        result.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (out/'run.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(result['status'],out/'run.json',flush=True)


if __name__=='__main__':main()
