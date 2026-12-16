"""Obstacle height map from calibrated depth, with no object IDs/shape labels."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage


@dataclass
class DepthObstacleMap:
    height:np.ndarray
    observed:np.ndarray
    origin:np.ndarray
    resolution:float
    envelope:dict
    diagnostics:dict

    def query_foot_bounds(self,bounds):
        b=np.asarray(bounds);result=[]
        for foot in b.reshape(-1,2,3):
            lo=np.floor((foot[0,:2]-self.origin)/self.resolution).astype(int)
            hi=np.floor((foot[1,:2]-self.origin)/self.resolution).astype(int)+1
            lo=np.maximum(lo,0);hi=np.minimum(hi,self.height.shape)
            result.append(float(np.max(self.height[lo[0]:hi[0],lo[1]:hi[1]])) if (hi>lo).all() else 0.)
        return np.asarray(result).reshape(b.shape[:-2])


def deproject(depth,intrinsics,world_from_cv):
    d=np.asarray(depth,dtype=float);k=np.asarray(intrinsics);transform=np.asarray(world_from_cv)
    if d.ndim!=2 or k.shape!=(3,3) or transform.shape!=(4,4):raise ValueError('Invalid depth calibration')
    v,u=np.indices(d.shape)
    points=np.stack([(u+.5-k[0,2])*d/k[0,0],(v+.5-k[1,2])*d/k[1,1],d],axis=-1)
    return points@transform[:3,:3].T+transform[:3,3]


def from_depth(depth,intrinsics,world_from_cv,resolution=.005,depth_noise_std=.0005,seed=0,
               self_masker=None,observed_proprio=None):
    d=np.asarray(depth,dtype=float).copy()
    if depth_noise_std:
        d+=np.random.default_rng(seed).normal(0,depth_noise_std,d.shape)
    points=deproject(d,intrinsics,world_from_cv).reshape(-1,3)
    valid=np.isfinite(points).all(1)&(d.ravel()>.05)&(d.ravel()<5)
    points=points[valid];self_removed=0
    if self_masker is not None:
        body=self_masker.mask(points,observed_proprio);self_removed=int(body.sum());points=points[~body]
    # Bounds are fixed workspace/robot dimensions, not obstacle location input.
    roi=(points[:,0]>=.06)&(points[:,0]<=.5)&(abs(points[:,1])<=.31)
    floor=points[(points[:,2]>-.02)&(points[:,2]<.01)&((points[:,0]>.25)|(abs(points[:,1])>.27)),2]
    floor_z=float(np.median(floor)) if len(floor)>100 else 0.
    p=points[roi].copy();p[:,2]-=floor_z
    origin=np.array([.06,-.31]);shape=np.ceil((np.array([.5,.31])-origin)/resolution).astype(int)
    ij=np.floor((p[:,:2]-origin)/resolution).astype(int)
    good=(ij>=0).all(1)&(ij<shape).all(1)&(p[:,2]>=-.005)&(p[:,2]<=.14)
    p=p[good];ij=ij[good]
    observed=np.zeros(shape,dtype=bool);maximum=np.zeros(shape);count=np.zeros(shape,dtype=int)
    np.maximum.at(maximum,(ij[:,0],ij[:,1]),p[:,2]);np.add.at(count,(ij[:,0],ij[:,1]),1)
    observed[count>0]=True
    raised=(maximum>.008)&(count>=1)
    labels,n=ndimage.label(raised,structure=np.ones((3,3)))
    kept=[]
    for label in range(1,n+1):
        cells=np.argwhere(labels==label)
        if len(cells)>=8 and np.ptp(cells[:,1])*resolution>=.07:kept.append(label)
    occupied=np.isin(labels,kept)
    if not occupied.any():raise ValueError('No supported obstacle component in depth map')
    cells=np.argwhere(occupied);lo=origin+cells.min(0)*resolution;hi=origin+(cells.max(0)+1)*resolution
    height=float(np.quantile(maximum[occupied],.995)+2*depth_noise_std)
    # Account for rasterization and blind faces locally. Unknown cells inside
    # the object envelope are occupied at the measured upper bound; visible
    # free floor cells remain free, preserving an observed gap between bars.
    mapped=np.where(occupied,maximum+2*depth_noise_std,0.)
    rectangle=np.zeros(shape,dtype=bool)
    imin=cells.min(0);imax=cells.max(0)+1
    rectangle[imin[0]:imax[0],imin[1]:imax[1]]=True
    mapped[rectangle&~observed]=height
    mapped=ndimage.maximum_filter(mapped,size=3)
    near=float(max(.02,lo[0]-resolution));far=float(hi[0]+resolution)
    return DepthObstacleMap(mapped,observed,origin,resolution,
        dict(near=near,far=far,depth=far-near,height=height,width=float(hi[1]-lo[1]),
             y_min=float(lo[1]-resolution),y_max=float(hi[1]+resolution),center_y=float((hi[1]+lo[1])/2)),
        dict(input='calibrated depth only',uses_segmentation=False,uses_shape_parameters=False,
             floor_z_m=floor_z,depth_noise_std_m=depth_noise_std,component_count=len(kept),
             self_mask_uses_estimated_urdf=self_masker is not None,self_points_removed=self_removed,
             observed_cells=int(observed.sum()),occupied_cells=int(occupied.sum()),
             unknown_cells_filled=int((rectangle&~observed).sum())))
