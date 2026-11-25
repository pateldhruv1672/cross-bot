"""Privileged EVALUATION capture geometry, never a deployed perception/actuation API."""
import numpy as np


def optical_look_at(target, ray, distance):
    t = np.asarray(target, float); r = np.asarray(ray, float); r /= np.linalg.norm(r)
    z = -r
    up = np.array([0., 0., 1.]) if abs(z[2]) < .95 else np.array([0., 1., 0.])
    x = np.cross(z, up); x /= np.linalg.norm(x); y = np.cross(z, x)
    T = np.eye(4); T[:3, :3] = np.stack([x, y, z], axis=1); T[:3, 3] = t + r * distance
    return T


def target_list(scene, geo):
    f = geo['machine']['features']; theta = np.radians(geo['machine']['facing'])
    ray = [np.cos(theta), np.sin(theta), .12]
    o = scene['objects'][0]; cp = list(o['pos']); cp[2] += o['dims'].get('h', .09) * .6
    tray = list(scene['fixtures']['tray']['pos']); tray[2] += .008
    hs = list(scene['fixtures']['handover_spot']['pos']); hs[2] += .002
    return [
        {'concept':'cup','arm':'left','point':cp,'ray':[0., .2, 1.]},
        {'concept':'button_panel','arm':'left','point':np.mean(list(f['buttons'].values()),axis=0).tolist(),'ray':ray},
        {'concept':'spout','arm':'left','point':f['spout'],'ray':ray},
        {'concept':'handover_spot','arm':'right','point':hs,'ray':[0., .2, 1.]},
        {'concept':'tray','arm':'right','point':tray,'ray':[0., .2, 1.]},
    ]
