"""DACS mechanisms for the project's binary E3 setting; existing engines remain unchanged."""
import torch
from torch import nn
from torch.nn import functional as F
from src.training.e3_ema_self_training import SelfTrainingEngine
from src.training.e3_classmix import classmix
from src.training.segmentation_steps import masked_dice_bce


def weighted_mixed_loss(logits, labels, valid, weights, smooth=1.0):
    """BCE normalized by valid count; weighted Dice multiplied by mean confidence.

    This binary Dice extension is not the official multiclass CE. The multiplier
    ensures uniform confidence scales both loss terms and zero weight has zero loss.
    """
    if logits.shape != labels.shape or logits.shape != valid.shape or logits.shape != weights.shape:
        raise ValueError('mixed tensor shape mismatch')
    if valid.dtype != torch.bool or not torch.isfinite(weights).all() or bool(((weights < 0) | (weights > 1)).any()):
        raise ValueError('invalid mixed validity or confidence')
    if not bool(valid.any()):
        return logits.sum() * 0
    w = weights * valid.to(weights.dtype)
    n = valid.sum().to(logits.dtype)
    if not bool((w > 0).any()):
        return logits.sum() * 0
    bce = (F.binary_cross_entropy_with_logits(logits, labels.float(), reduction='none') * w).sum() / n
    p = logits.sigmoid()
    dice = 1 - (2 * (w * p * labels).sum() + smooth) / ((w * p).sum() + (w * labels).sum() + smooth)
    return bce + dice * (w.sum() / n)


def strong_image(image, rng):
    """Photometric-only augmentation in unnormalized RGB; geometry stays fixed."""
    from torchvision.transforms import functional as TF
    mean = image.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = image.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    x = (image * std + mean).clamp(0, 1)
    if rng.random() < 0.8:
        transforms = [('brightness', rng.uniform(.75, 1.25)), ('contrast', rng.uniform(.75, 1.25)),
                      ('saturation', rng.uniform(.75, 1.25)), ('hue', rng.uniform(-.25, .25))]
        for idx in rng.permutation(4):
            name, factor = transforms[idx]
            x = getattr(TF, 'adjust_' + name)(x, float(factor))
    if rng.random() < 0.5:
        x = TF.gaussian_blur(x, kernel_size=[23, 23], sigma=[float(rng.uniform(.15, 1.15))] * 2)
    return (x - mean) / std


class DACSEngine(SelfTrainingEngine):
    """ClassMix and uniform confidence weights, with early adaptive EMA decay."""
    def __init__(self, student, optimizer, config, rng):
        super().__init__(student, optimizer, config)
        self.mix_rng = rng

    def losses(self, source_batch, target_batch=None):
        if target_batch is None or not {'image', 'valid'}.issubset(target_batch) or set(target_batch) - {'image','valid','sample_id','index','geometry'}:
            raise ValueError('unlabelled target required')
        self.student.train()
        for m in self.student.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm): m.eval()
        sc = self.config
        src = source_batch
        source_logits = self.student(src['image'])
        ls = (masked_dice_bce(source_logits, src['label'], src['valid'], sc['bce_weight'], sc['dice_weight'], sc['dice_smooth'])
              if bool(src['valid'].any()) else source_logits.sum() * 0)
        logits = self.teacher(target_batch['image'])
        valid = target_batch['valid']
        p = logits.sigmoid()
        pseudo = (p >= .5).to(logits.dtype)
        confident = (torch.maximum(p, 1-p) >= sc['confidence_threshold']) & valid
        # Per-image fraction on valid target pixels; exclude NoData from denominator.
        dims = (1, 2, 3)
        count = valid.sum(dim=dims, keepdim=True)
        q = confident.sum(dim=dims, keepdim=True) / count.clamp_min(1)
        q = torch.where(count > 0, q, torch.zeros_like(q)).to(logits.dtype)
        image, label, mixed_valid, mask, detail = classmix(src['image'], src['label'], src['valid'], target_batch['image'], pseudo, valid, self.mix_rng)
        weights = torch.where(mask, torch.ones_like(logits), q.expand_as(logits)) * mixed_valid
        image = strong_image(image, self.mix_rng)
        mixed = weighted_mixed_loss(self.student(image), label, mixed_valid, weights, sc['dice_smooth'])
        n = int(valid.sum()); positive = int((valid & (pseudo > 0)).sum()); conf = int(confident.sum())
        stats = {'valid_pixels': n, 'confident_pixels': conf, 'teacher_predicted_positive': positive,
                 'mean_confidence_weight': float(q.mean()), 'classmix': detail}
        return ls + mixed, ls, mixed, stats, 1.0

    def step(self, source_batch, target_batch=None):
        # Official code uses iteration zero after the first update.
        self.teacher.decay = min(1.0 - 1.0 / (self.successful_updates + 1), self.config['ema_decay'])
        self.optimizer.zero_grad(set_to_none=True)
        total, source, mixed, stats, weight = self.losses(source_batch, target_batch)
        if not bool(source_batch['valid'].any()) and stats['confident_pixels'] == 0:
            return {'source_loss': float(source.detach()), 'target_loss': float(mixed.detach()),
                    'total_loss': float(total.detach()), 'target_weight': weight,
                    'successful_updates': self.successful_updates, 'optimizer_step_executed': False,
                    'pseudo_label_diagnostics': stats}
        if self.scaler is not None:
            raise ValueError('This candidate supports FP32 only')
        if not torch.isfinite(total):
            raise ValueError('Nonfinite DACS loss')
        total.backward()
        grads = [p.grad for p in self.student.parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads):
            raise ValueError('Nonfinite or missing DACS gradients')
        self.optimizer.step()
        self.successful_updates += 1
        self.teacher.update_after_success(self.student)
        return {'source_loss': float(source.detach()), 'target_loss': float(mixed.detach()),
                'total_loss': float(total.detach()), 'target_weight': weight,
                'successful_updates': self.successful_updates, 'optimizer_step_executed': True,
                'pseudo_label_diagnostics': stats}
