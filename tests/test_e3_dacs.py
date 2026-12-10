import copy
import numpy as np
import torch
from src.training.e3_dacs import DACSEngine, weighted_mixed_loss
from src.training.e3_classmix import classmix


def test_weighted_loss_normalization_and_empty():
    z = torch.zeros(1, 1, 2, 2, requires_grad=True)
    y = torch.zeros_like(z)
    valid = torch.ones_like(z, dtype=torch.bool)
    one = weighted_mixed_loss(z, y, valid, torch.ones_like(z))
    half = weighted_mixed_loss(z, y, valid, torch.full_like(z, .5))
    # Smoothed weighted Dice differs in shape but confidence must reduce the loss.
    assert 0 < half < one
    zero = weighted_mixed_loss(z, y, valid, torch.zeros_like(z))
    empty = weighted_mixed_loss(z, y, ~valid, torch.ones_like(z))
    assert zero.item() == 0 and empty.item() == 0
    (one + zero + empty).backward()
    assert torch.isfinite(z.grad).all()


def test_mix_binary_alignment_no_positive_and_invalid():
    y = torch.zeros(1, 1, 4, 4)
    valid = torch.ones_like(y, dtype=torch.bool); valid[..., 0, 0] = False
    x = y.expand(-1, 3, -1, -1).clone() + 2
    t = torch.ones_like(x) * 7; pseudo = torch.ones_like(y)
    out, label, v, mask, _ = classmix(x, y, valid, t, pseudo, ~valid, np.random.default_rng(1))
    assert torch.equal(out[:, :1] == 2, mask)
    assert torch.equal(label == 0, mask)
    assert torch.equal(v, torch.ones_like(v))


def test_step_teacher_and_resume(tmp_path, monkeypatch):
    import src.training.e3_dacs as mod
    monkeypatch.setattr(mod, 'strong_image', lambda image, rng: image)
    torch.manual_seed(2)
    student = torch.nn.Conv2d(3, 1, 1)
    cfg = dict(mode='self_training', pseudo_label_threshold=.5, confidence_threshold=.95,
               target_weight=1., dice_smooth=1., bce_weight=1., dice_weight=1.,
               target_weight_warmup_successful_updates=0, ema_decay=.99)
    eng = DACSEngine(student, torch.optim.Adam(student.parameters(), lr=.01), cfg, np.random.default_rng(5))
    image = torch.randn(2, 3, 5, 5); valid = torch.ones(2, 1, 5, 5, dtype=torch.bool)
    source = {'image': image, 'label': torch.zeros_like(valid).float(), 'valid': valid}
    target = {'image': image, 'valid': valid}
    old = copy.deepcopy(student.state_dict())
    r = eng.step(source, target)
    assert r['successful_updates'] == 1 and any(not torch.equal(old[k],v) for k,v in student.state_dict().items())
    assert all(p.grad is None and not p.requires_grad for p in eng.teacher.parameters())
    assert all(torch.equal(a,b) for a,b in zip(student.parameters(),eng.teacher.model.parameters()))
    path = tmp_path / 'state.pt'; eng.save(path, extra={'mix_rng': eng.mix_rng.bit_generator.state})
    other = torch.nn.Conv2d(3,1,1)
    restored = DACSEngine(other, torch.optim.Adam(other.parameters(), lr=.01), cfg, np.random.default_rng())
    extra = restored.restore(path); restored.mix_rng.bit_generator.state = extra['mix_rng']
    assert restored.successful_updates == 1
    assert all(torch.equal(a,b) for a,b in zip(eng.student.parameters(),restored.student.parameters()))
    assert all(torch.equal(a,b) for a,b in zip(eng.teacher.parameters(),restored.teacher.parameters()))
    assert restored.mix_rng.random() == eng.mix_rng.random()


def test_real_strong_transform_preserves_shape_and_is_finite():
    from src.training.e3_dacs import strong_image
    x = torch.linspace(-1, 1, 3 * 32 * 32).reshape(1, 3, 32, 32)
    y = strong_image(x, np.random.default_rng(42))
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_no_confident_target_and_all_invalid_source(monkeypatch):
    import src.training.e3_dacs as mod
    monkeypatch.setattr(mod, 'strong_image', lambda image, rng: image)
    student = torch.nn.Conv2d(3, 1, 1)
    torch.nn.init.zeros_(student.weight); torch.nn.init.zeros_(student.bias)
    cfg = dict(mode='self_training', pseudo_label_threshold=.5, confidence_threshold=.95,
               target_weight=1., dice_smooth=1., bce_weight=1., dice_weight=1.,
               target_weight_warmup_successful_updates=0, ema_decay=.99)
    eng = DACSEngine(student, torch.optim.Adam(student.parameters()), cfg, np.random.default_rng(1))
    img = torch.zeros(1,3,8,8); valid = torch.zeros(1,1,8,8,dtype=torch.bool)
    src = {'image':img, 'label':valid.float(), 'valid':valid}
    target = {'image':img, 'valid':~valid}
    r = eng.step(src,target)
    assert r['pseudo_label_diagnostics']['confident_pixels'] == 0
    assert r['total_loss'] == 0 and r['successful_updates'] == 0 and not r['optimizer_step_executed']


def test_exact_weighted_bce_dice_and_ignored_pixel():
    import math
    z = torch.zeros(1, 1, 1, 3, requires_grad=True)
    y = torch.zeros_like(z)
    valid = torch.tensor([[[[True, True, False]]]])
    weights = torch.tensor([[[[1.0, .25, 1.0]]]])
    loss = weighted_mixed_loss(z, y, valid, weights)
    mean_weight = 1.25 / 2
    expected = math.log(2) * mean_weight + (1 - 1 / (1 + .5 * 1.25)) * mean_weight
    assert abs(loss.item() - expected) < 1e-6
    loss.backward()
    assert z.grad[0, 0, 0, 2] == 0
