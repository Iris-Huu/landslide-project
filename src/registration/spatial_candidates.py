"""Explicit native-pixel transform and conservative holdout footprint separation."""
import numpy as np

def native_affine(matrix,source_factor,target_factor,source_origin_xy,target_origin_xy):
    m=np.asarray(matrix,float)
    if m.shape!=(2,3) or not np.isfinite(m).all() or min(source_factor,target_factor)<=0:raise ValueError('Invalid affine/factors')
    linear=m[:,:2]*target_factor/source_factor
    return np.column_stack([linear,m[:,2]*target_factor+np.asarray(target_origin_xy)-linear@np.asarray(source_origin_xy)])

def native_corners(matrix,row,tile_size=512,grid_step=256):
    x=int(row['grid_col'])*grid_step;y=int(row['grid_row'])*grid_step
    return np.array([[x,y,1],[x+tile_size,y,1],[x+tile_size,y+tile_size,1],[x,y+tile_size,1]],float)@np.asarray(matrix).T

def conservative_gap(corners,holdouts,tile_size=512,grid_step=256):
    if not holdouts:raise ValueError('No holdout coordinate reference')
    a=np.asarray(corners,float)
    if a.shape!=(4,2) or not np.isfinite(a).all():raise ValueError('Invalid footprint')
    lo=a.min(axis=0);hi=a.max(axis=0)
    return float(min(max(int(h['grid_col'])*grid_step-hi[0],lo[0]-(int(h['grid_col'])*grid_step+tile_size),int(h['grid_row'])*grid_step-hi[1],lo[1]-(int(h['grid_row'])*grid_step+tile_size),0) for h in holdouts))
