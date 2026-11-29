"""Label-free inference validity; offline label-assisted scoring remains nodata_v1."""
import numpy as np
from src.data.nodata_v1 import valid_mask_v1

def inference_valid_mask(image):
    """Ignore edge-connected pure black only. No ground truth is accepted/required.

    Unlike offline scoring, positive labels cannot protect true black foreground
    when labels are unavailable. White remains valid in both modes.
    """
    image=np.asarray(image)
    if image.ndim!=3 or image.shape[0]!=3:raise ValueError('RGB CHW required')
    return valid_mask_v1(image,np.zeros(image.shape[1:],dtype=np.uint8))
