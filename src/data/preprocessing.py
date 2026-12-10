"""Explicit RGB preprocessing shared by training and checkpoint evaluation."""
import numpy as np

RGB_255 = {'input_space': 'RGB', 'input_range_before_normalization': [0, 1],
           'mean': None, 'std': None}
IMAGENET = {'input_space': 'RGB', 'input_range_before_normalization': [0, 1],
            'mean': [0.485, 0.456, 0.406], 'std': [0.229, 0.224, 0.225]}


def canonical_preprocessing(value):
    if value == 'RGB uint8 / 255':
        return dict(RGB_255)
    if value == RGB_255 or value == IMAGENET:
        return dict(value)
    raise ValueError(f'Unknown or missing preprocessing: {value!r}')


def normalize_rgb01(image, preprocessing):
    spec = canonical_preprocessing(preprocessing)
    image = np.asarray(image)
    if image.dtype != np.float32 or image.ndim != 3 or image.shape[0] != 3:
        raise ValueError('Expected RGB float32 CHW already scaled to [0,1]')
    if not np.isfinite(image).all() or image.min() < 0 or image.max() > 1:
        raise ValueError('RGB input outside [0,1] or already normalized')
    if spec['mean'] is None:
        return image
    mean = np.asarray(spec['mean'], dtype=np.float32).reshape(3, 1, 1)
    std = np.asarray(spec['std'], dtype=np.float32).reshape(3, 1, 1)
    return (image - mean) / std


def preprocess_rgb_uint8(image, preprocessing):
    image = np.asarray(image)
    if image.dtype != np.uint8:
        raise ValueError('Expected RGB uint8')
    return normalize_rgb01(image.astype(np.float32) / np.float32(255), preprocessing)


def resolve_preprocessing(checkpoint_config, explicit=None, *, require_explicit=False):
    recorded = checkpoint_config.get('normalization')
    if recorded is None:
        recorded = checkpoint_config.get('preprocessing')
    if recorded is None and explicit is None:
        if require_explicit:
            raise ValueError('Checkpoint preprocessing missing; explicitly specify its verified protocol')
        return canonical_preprocessing('RGB uint8 / 255')
    found = canonical_preprocessing(recorded if recorded is not None else explicit)
    if explicit is not None and canonical_preprocessing(explicit) != found:
        raise ValueError('Checkpoint and evaluation preprocessing disagree')
    return found
