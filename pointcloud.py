"""Derived RGB-aligned metric pointmaps. Source: aligned uint16 depth, not colourised depth."""
import numpy as np

def pointmap(depth_mm, k):
    z = np.asarray(depth_mm, dtype=np.float32) * 0.001
    v, u = np.indices(z.shape, dtype=np.float32)
    xyz = np.stack(((u-k['cx'])*z/k['fx'], (v-k['cy'])*z/k['fy'], z), axis=-1)
    valid = (depth_mm > 0) & np.isfinite(z)
    xyz[~valid] = np.nan
    return xyz, valid

def cloud_buffer(depth_mm, rgb, k, T_world_color, stride=8):
    if stride < 1: raise ValueError('stride must be positive')
    # Preserve original pixel coordinates when subsampling.
    d = depth_mm[::stride, ::stride]
    ks = dict(k, fx=k['fx']/stride, fy=k['fy']/stride, cx=k['cx']/stride, cy=k['cy']/stride)
    xyz, valid = pointmap(d, ks)
    xyz = xyz[valid]
    T = np.asarray(T_world_color)
    xyz = xyz @ T[:3,:3].T + T[:3,3]
    c = rgb[::stride, ::stride][valid].astype(np.uint32)
    out = np.empty(len(xyz), dtype=[('x','<f4'),('y','<f4'),('z','<f4'),('rgb','<u4')])
    for j, name in enumerate(('x','y','z')): out[name] = xyz[:,j]
    out['rgb'] = (c[:,0] << 16) | (c[:,1] << 8) | c[:,2]
    return out
