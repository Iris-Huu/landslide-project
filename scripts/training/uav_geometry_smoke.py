"""One forward/backward pass on two augmented A training tiles; no optimizer step."""
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import torch
from src.data.geometric_augmentation import sample_geometry
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.segmentation_steps import masked_dice_bce
from scripts.training.uav_a_v1 import load_pretrained_config, sha


def transform(tensor, horizontal, vertical, turns):
    if horizontal: tensor=torch.flip(tensor,(-1,))
    if vertical: tensor=torch.flip(tensor,(-2,))
    return torch.rot90(tensor,turns,(-2,-1))


def main():
    run=Path(tempfile.mkdtemp(prefix='uav_A_geometry_smoke_',dir=ROOT/'experiments'))
    record={'status':'started','scope':'two A train tiles, one forward/backward, no optimizer update',
            'created_utc':datetime.now(timezone.utc).isoformat()}
    try:
        cfg_path=ROOT/'configs/protocols/current/uav_a_resnet50_imagenet_geometry_v1.json'
        profile, weights=load_pretrained_config(cfg_path)
        manifest=ROOT/'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv'
        data=ROOT/'data/raw/CAS/Moxitaidi_UAV_0.6m'
        seed=17;epoch=1
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.manual_seed(seed);torch.cuda.manual_seed_all(seed);torch.set_num_threads(2)
        aug=FormalUAVDataset(manifest,data,'train',profile['preprocessing'],profile['augmentation'],seed)
        plain=FormalUAVDataset(manifest,data,'train',profile['preprocessing'])
        aug.set_epoch(epoch)
        samples=[];params=[]
        for i in (0,1):
            current=aug[i]; original=plain[i]; geometry=sample_geometry(seed,epoch,i)
            if not all(torch.equal(a,transform(b,*geometry)) for a,b in zip(current,original)):
                raise ValueError('Transformed image, label or validity differs from common transform')
            if int(current[2].sum()) != int(original[2].sum()) or int((current[1]*current[2]).sum()) != int((original[1]*original[2]).sum()):
                raise ValueError('Validity or positive count changed')
            samples.append(current)
            params.append({'filename':aug.samples[i].filename,'horizontal_flip':geometry[0],
                           'vertical_flip':geometry[1],'rotation_degrees_ccw':90*geometry[2]})
        x,y,v=(torch.stack([item[k] for item in samples]).cuda() for k in range(3))
        model,provenance=build_deeplabv3plus('resnet50',weights)
        if not provenance['all_encoder_values_match'] or provenance['sha256']!=profile['weights']['sha256']:
            raise RuntimeError('Pretrained weight verification failed')
        model.cuda().train();model.zero_grad(set_to_none=True)
        logits=model(x)
        if logits.shape != (2,1,512,512) or not torch.isfinite(logits).all():
            raise ValueError('Invalid model output')
        loss=masked_dice_bce(logits,y,v)
        if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
        loss.backward()
        grads=[p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads):
            raise ValueError('Missing or nonfinite gradients')
        if model.encoder.conv1.weight.grad is None or not torch.any(model.encoder.conv1.weight.grad != 0):
            raise ValueError('No encoder gradient')
        record.update(status='completed',config=str(cfg_path),config_sha256=sha(cfg_path),
                      manifest_sha256=sha(manifest),seed=seed,epoch=epoch,augmentation=profile['augmentation'],
                      preprocessing=profile['preprocessing'],samples=params,output_shape=list(logits.shape),
                      image_label_valid_synchronized=True,valid_pixels=int(v.sum()),
                      ignored_pixels=int((~v).sum()),valid_positive_pixels=int((y*v).sum()),
                      valid_and_positive_counts_preserved=True,loss=float(loss.detach().cpu()),
                      gradients_finite=True,encoder_gradient_nonzero=True,optimizer_updates=0,
                      weights_sha256=provenance['sha256'],
                      source_sha256={str(p.relative_to(ROOT)):sha(p) for p in
                                     [Path(__file__), ROOT/'src/data/geometric_augmentation.py',
                                      ROOT/'src/data/uav_formal_v1.py',ROOT/'src/data/preprocessing.py',
                                      ROOT/'src/data/nodata_v1.py', ROOT/'scripts/training/uav_a_v1.py']})
    except BaseException as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (run/'run.json').write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
        print(record['status'],run/'run.json',flush=True)


if __name__=='__main__':main()
