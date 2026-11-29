"""Controlled image degradation and immutable original-space split inheritance."""
import numpy as np
from scipy.ndimage import gaussian_filter

def _weighted_reduce_restore(image,valid,factor,sigma):
    import torch
    from torch.nn import functional as F
    if image.ndim!=3 or image.shape[0]!=3 or image.dtype!=np.uint8:raise ValueError('RGB uint8 CHW required')
    if valid.shape!=image.shape[1:] or valid.dtype!=np.bool_:raise ValueError('Aligned boolean validity required')
    if not np.isfinite(factor) or factor<1 or not np.isfinite(sigma) or sigma<0:raise ValueError('Invalid factor/sigma')
    h,w=valid.shape;small=(round(h/factor),round(w/factor))
    if min(small)<1:raise ValueError('Factor exceeds dimensions')
    weight=valid.astype(np.float32);numerator=image.astype(np.float32)*weight[None]
    if sigma:
        numerator=gaussian_filter(numerator,sigma=(0,sigma,sigma),mode='constant',cval=0)
        weight=gaussian_filter(weight,sigma=sigma,mode='constant',cval=0)
    stack=torch.from_numpy(np.concatenate([numerator,weight[None]],axis=0)).unsqueeze(0)
    if factor!=1:
        stack=F.interpolate(stack,size=small,mode='area')
        stack=F.interpolate(stack,size=(h,w),mode='bilinear',align_corners=False)
    a=stack[0].numpy();result=np.zeros_like(image,dtype=np.float32)
    np.divide(a[:3],a[3][None],out=result,where=a[3][None]>1e-8)
    result[:,~valid]=0
    return np.clip(np.rint(result),0,255).astype(np.uint8),small

def degrade_rgb(image,factor,sigma):
    """Compatibility explicit-factor transform; RGB returns to original grid."""
    image=np.asarray(image)
    return _weighted_reduce_restore(image,np.ones(image.shape[1:],dtype=bool),factor,sigma)[0]

def degrade_to_gsd(image,label,valid,source_nominal_gsd,target_nominal_gsd,extra_blur_sigma=0.):
    """Artificial detail reduction, not a measured sensor GSD or a new label grid.

    Normalized masked Gaussian antialias -> weighted area downsample -> weighted
    bilinear restore -> normalize support -> restore original validity/labels.
    """
    if not np.isfinite(source_nominal_gsd) or source_nominal_gsd<=0 or not np.isfinite(target_nominal_gsd):raise ValueError('Invalid nominal GSD')
    factor=target_nominal_gsd/source_nominal_gsd
    if factor<1 or not np.isfinite(extra_blur_sigma) or extra_blur_sigma<0:raise ValueError('Only degradation with nonnegative extra blur supported')
    if label.shape!=valid.shape or not np.isin(label,[0,1]).all():raise ValueError('Aligned binary labels required')
    antialias_sigma=.5*np.sqrt(factor*factor-1)
    total_sigma=float(np.hypot(antialias_sigma,extra_blur_sigma))
    output,small=_weighted_reduce_restore(image,valid,factor,total_sigma)
    metadata={'source_nominal_gsd_m':source_nominal_gsd,'target_nominal_gsd_m':target_nominal_gsd,
              'requested_factor':factor,'reduced_shape_hw':list(small),
              'actual_factor_yx':[image.shape[1]/small[0],image.shape[2]/small[1]],
              'antialias_sigma_original_pixels':float(antialias_sigma),'extra_blur_sigma':extra_blur_sigma,
              'combined_sigma_original_pixels':total_sigma,
              'operation':'masked_gaussian_area_downsample_bilinear_restore_original_grid',
              'label_and_validity':'unchanged original grid; no class interpolation',
              'interpretation':'artificial nominal detail reduction, not measured sensor effective resolution'}
    return output,label.copy(),valid.copy(),metadata

def inherit_variants(original_rows,variants):
    """Version identity never changes the original parent's frozen split."""
    seen=set();output=[]
    if len(set(variants))!=len(variants):raise ValueError('Duplicate degradation variants')
    for row in original_rows:
        parent=row['parent_id']
        if parent in seen:raise ValueError('Original parent appears in multiple rows/splits')
        seen.add(parent)
        if row['split'] not in {'train','val','test','buffer','excluded'}:raise ValueError('Freeze original spatial split before generating degraded versions')
        for variant in variants:output.append(dict(row,variant=variant))
    return output
