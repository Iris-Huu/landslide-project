"""Synchronized, interpolation-free transforms for full square tiles."""
import numpy as np

BASIC_GEOMETRY = {
    'enabled': True,
    'horizontal_flip_probability': 0.5,
    'vertical_flip_probability': 0.5,
    'rotation_degrees': [0, 90, 180, 270],
    'rotation_sampling': 'uniform',
}


def validate_augmentation(config):
    if config is None or config == {'enabled': False} or config == {**BASIC_GEOMETRY, 'enabled': False}:
        return None
    if config != BASIC_GEOMETRY:
        raise ValueError('Unsupported geometry augmentation configuration')
    return dict(BASIC_GEOMETRY)


def sample_geometry(seed, epoch, sample_index):
    if any(not isinstance(v, int) or v < 0 for v in (seed, epoch, sample_index)):
        raise ValueError('seed, epoch and sample index must be nonnegative integers')
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, sample_index]))
    return bool(rng.random() < 0.5), bool(rng.random() < 0.5), int(rng.integers(0, 4))


def apply_geometry(image, label, valid, horizontal, vertical, quarter_turns):
    if image.ndim != 3 or label.ndim != 2 or valid.ndim != 2:
        raise ValueError('Expected CHW image and HW label/valid')
    if image.shape[1:] != label.shape or label.shape != valid.shape or label.shape[0] != label.shape[1]:
        raise ValueError('Image, label and validity must share a square grid')
    if not isinstance(quarter_turns, int) or quarter_turns not in range(4):
        raise ValueError('quarter_turns must be 0, 1, 2 or 3')
    values = (image, label, valid)
    if horizontal: values = tuple(np.flip(v, axis=-1) for v in values)
    if vertical: values = tuple(np.flip(v, axis=-2) for v in values)
    if quarter_turns: values = tuple(np.rot90(v, quarter_turns, axes=(-2, -1)) for v in values)
    return values
