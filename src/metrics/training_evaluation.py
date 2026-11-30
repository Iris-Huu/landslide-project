"""Evaluate an A484 checkpoint on its own frozen training split."""
import torch
from torch.utils.data import DataLoader
from src.data.uav_formal_v1 import FormalUAVDataset
from src.data.preprocessing import resolve_preprocessing
from src.data_audit.e2_common import sha
from src.models.deeplabv3plus import build_deeplabv3plus
from src.training.exploratory import evaluate


def evaluate_training_checkpoint(checkpoint_path, checkpoint_sha256, manifest, data_dir,
                                 device='cpu', explicit_preprocessing=None):
    if not checkpoint_path.is_file(): raise FileNotFoundError(checkpoint_path)
    if sha(checkpoint_path) != checkpoint_sha256: raise ValueError('Checkpoint SHA256 mismatch')
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    cfg = checkpoint['config']
    if cfg.get('model') != 'DeepLabV3Plus' or cfg.get('encoder') != 'resnet50':
        raise ValueError('Expected A484 DeepLabV3Plus/ResNet50 checkpoint')
    if cfg.get('valid_policy') != 'edge_connected_black_4_neighbors_keep_positive_v1':
        raise ValueError('Unknown validity protocol')
    if cfg.get('train_count') != 484 or cfg.get('manifest_sha256') != sha(manifest):
        raise ValueError('Training manifest does not match checkpoint')
    preprocessing = resolve_preprocessing(cfg, explicit_preprocessing, require_explicit=True)
    dataset = FormalUAVDataset(manifest, data_dir, 'train', preprocessing)
    if len(dataset) != cfg['train_count']: raise ValueError('Training count mismatch')
    model, _ = build_deeplabv3plus('resnet50', None)
    model.load_state_dict(checkpoint['model'], strict=True)
    model.to(device)
    batches = DataLoader(dataset, batch_size=cfg['batch_size'], shuffle=False, num_workers=0)
    if cfg.get('loss') != 'BCE + batch-pooled soft Dice': raise ValueError('Unknown loss protocol')
    result = evaluate(model, batches, device, threshold=cfg['threshold'], loss_kind='dice_bce',
                      dice_smooth=cfg['dice_smooth'], bce_weight=cfg['bce_weight'], dice_weight=cfg['dice_weight'])
    return {'checkpoint': str(checkpoint_path.resolve()), 'checkpoint_sha256': checkpoint_sha256,
            'epoch': checkpoint['epoch'], 'seed': cfg['seed'],
            'manifest': str(manifest.resolve()), 'manifest_sha256': dataset.manifest_sha256,
            'split': 'train', 'samples': len(dataset), 'augmentation': 'none',
            'preprocessing': preprocessing, 'valid_policy': cfg['valid_policy'],
            'aggregation': 'tile-pooled valid pixels; overlapping tiles are not deduplicated',
            'evaluation': result}
