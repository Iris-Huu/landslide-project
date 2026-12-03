"""Label-free inference validity; offline label-assisted scoring remains nodata_v1."""
import numpy as np
from scipy import ndimage

def inference_valid_mask(image):
    """Ignore edge-connected pure black only. No ground truth is accepted/required.

    Unlike offline scoring, positive labels cannot protect true black foreground
    when labels are unavailable. White remains valid in both modes.
    """
    image=np.asarray(image)
    if image.ndim!=3 or image.shape[0]!=3 or image.dtype!=np.uint8 or not image.shape[1] or not image.shape[2]:
        raise ValueError('Nonempty RGB uint8 CHW required')
    black=np.all(image==0,axis=0)
    seed=np.zeros(black.shape,dtype=bool)
    seed[0,:]=black[0,:];seed[-1,:]=black[-1,:];seed[:,0]=black[:,0];seed[:,-1]=black[:,-1]
    return ~ndimage.binary_propagation(seed,structure=ndimage.generate_binary_structure(2,1),mask=black)
