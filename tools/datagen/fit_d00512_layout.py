"""Grid search used to fit held_spheres.LAYOUT_D00512_30 to the D00512 measured profile (run with PYTHONPATH=repo)."""

import itertools, json, numpy as np
from crossbot.datagen import held_spheres as HS, objects as OBJ
c=OBJ.asset_config("D00512"); best=[]
base=dict(HS.LAYOUT_32)
for n_axis, n_ring, nb in [(4,16,10),(6,16,10),(5,17,10),(6,14,12),(4,18,10),(6,18,8)]:
    if n_axis+n_ring+nb>32: continue
    for z_lo in (0.026,0.030,0.034,0.038):
        for z_hi in (0.062,0.066,0.070,0.074):
            for rho in (0.010,0.012,0.014):
                for inset in (0.002,0.003,0.004):
                    for drop in (0.008,0.009,0.010,0.011):
                        for rb in (0.010,0.012,0.014):
                            for bz in (0.006,0.008,0.010):
                                L=dict(base, n_axis=n_axis, n_ring=n_ring, n_ring_bottom=nb, z_lo=z_lo, z_hi=z_hi, rho=rho, ring_inset=inset, ring_drop=drop, rho_bottom=rb, ring_bottom_z=bz)
                                S=HS.cup_spheres(c,L)
                                # cheap pre-filter on overshoot top/bottom
                                top=max(s[2]+s[3] for s in S)-c["cup"]["h"]; bot=-(min(s[2]-s[3] for s in S))
                                if top>0.0030+1e-9 or bot>0.0040+1e-9: continue
                                best.append((L,))
print(len(best))
res=[]
for (L,) in best[:6000]:
    m=HS.cover_metrics(c,HS.cup_spheres(c,L))
    if m["over_top_m"]<=0.0030+1e-9 and m["over_bottom_m"]<=0.0040+1e-9:
        res.append((m["uncovered_max_m"], m["over_radial_m"], L, m))
res.sort(key=lambda t:(t[0], t[1]))
for u,rad,L,m in res[:5]: print(round(u*1000,2), round(rad*1000,2), json.dumps(L))
json.dump({"best": res[0][2], "metrics": res[0][3]}, open("/tmp/d00512_layout.json","w"))
