"""One update on a small A training batch; never evaluates or saves a model."""
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import torch
import torchvision
import segmentation_models_pytorch as smp
from src.data.uav_formal_v1 import FormalUAVDataset
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.segmentation_steps import masked_dice_bce
from scripts.training.uav_a_v1 import load_pretrained_config, sha


def main():
    config_path = ROOT / 'configs/protocols/current/uav_a_resnet50_imagenet_v1.json'
    run = Path(tempfile.mkdtemp(prefix='uav_A_pretrained_smoke_', dir=ROOT / 'experiments'))
    record = {'status': 'started', 'scope': 'one optimizer update, A train only; no formal training',
              'created_utc': datetime.now(timezone.utc).isoformat(), 'config_sha256': sha(config_path)}
    try:
        profile, weights = load_pretrained_config(config_path)
        record.update(profile=profile, preprocessing=profile['preprocessing'],
                      decoder_initialization='random', segmentation_head_initialization='random',
                      source_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                                     [Path(__file__), ROOT / 'scripts/training/uav_a_v1.py',
                                      ROOT / 'src/models/deeplabv3plus.py', ROOT / 'src/data/uav_formal_v1.py',
                                      ROOT / 'src/data/uav_data.py', ROOT / 'src/data/nodata_v1.py',
                                      ROOT / 'src/training/segmentation_steps.py']},
                      environment={'torch': torch.__version__, 'torchvision': torchvision.__version__,
                                   'smp': smp.__version__, 'cuda': torch.version.cuda})
        if not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable')
        torch.manual_seed(17); torch.cuda.manual_seed_all(17); torch.set_num_threads(2)
        dataset = FormalUAVDataset(ROOT / 'data/interim/splits/moxitaidi_uav_spatial_split_formal_v1.csv',
                                   ROOT / 'data/raw/CAS/Moxitaidi_UAV_0.6m', 'train', profile['preprocessing'])
        # Find a real sample with ignored pixels to exercise the NoData mask.
        picked = []
        for i in range(len(dataset)):
            sample = dataset[i]
            if not sample[2].all():
                picked.append((i, sample))
                break
        if not picked: raise RuntimeError('No ignored pixels found in training pool')
        second = 0 if picked[0][0] != 0 else 1
        picked.append((second, dataset[second]))
        x, y, valid = (torch.stack([item[1][k] for item in picked]).cuda() for k in range(3))
        model, provenance = build_deeplabv3plus('resnet50', weights)
        if provenance['sha256'] != profile['weights']['sha256'] or not provenance['all_encoder_values_match']:
            raise RuntimeError('Weight verification failed')
        provenance.update(source_url=profile['weights']['source_url'], version=profile['weights']['version'])
        record['weights'] = provenance
        model.cuda().train()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.0001)
        before = model.encoder.conv1.weight.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        if logits.shape != y.shape or logits.shape != (2, 1, 512, 512): raise RuntimeError('Unexpected output shape')
        loss = masked_dice_bce(logits, y, valid)
        changed_logits = logits.detach().clone(); changed_logits[~valid] += 100
        masked_invariance = torch.equal(loss.detach(), masked_dice_bce(changed_logits, y, valid))
        if not masked_invariance or not torch.isfinite(loss): raise RuntimeError('Masked loss check failed')
        loss.backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all().item() for g in grads): raise RuntimeError('Nonfinite or missing gradients')
        enc_grad = model.encoder.conv1.weight.grad
        if enc_grad is None or not torch.any(enc_grad != 0): raise RuntimeError('No encoder gradient')
        head_grads = [p.grad for p in model.segmentation_head.parameters() if p.grad is not None]
        if not head_grads or not any(torch.any(g != 0).item() for g in head_grads):
            raise RuntimeError('No segmentation head gradient')
        optimizer.step()
        updated = not torch.equal(before, model.encoder.conv1.weight.detach())
        if not updated: raise RuntimeError('Encoder did not update')
        record.update(status='completed', samples=[dataset.samples[i].filename for i, _ in picked],
                      manifest_sha256=dataset.manifest_sha256, output_shape=list(logits.shape),
                      loss=float(loss.detach().cpu()), valid_pixels=int(valid.sum()),
                      ignored_pixels=int((~valid).sum()), masked_loss_invariant_to_ignored_logits=masked_invariance,
                      gradients_finite=True, encoder_gradient_nonzero=True, segmentation_head_gradient_nonzero=True,
                      encoder_parameter_updated=updated,
                      optimizer='Adam', learning_rate=0.0001, optimizer_updates=1)
    except BaseException as exc:
        record.update(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        (run / 'run.json').write_text(json.dumps(record, indent=2, allow_nan=False) + '\n', encoding='utf-8')
        print('Smoke record:', run / 'run.json', flush=True)


if __name__ == '__main__':
    main()
