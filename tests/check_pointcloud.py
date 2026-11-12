import ast, numpy as np
from pointcloud import pointmap, cloud_buffer
for f in ('pointcloud.py','sim_node.py'): ast.parse(open(f).read())
k=dict(fx=2.,fy=4.,cx=1.,cy=1.)
d=np.full((3,3),1000,np.uint16); d[0,0]=0
p,v=pointmap(d,k); assert not v[0,0] and np.isnan(p[0,0]).all()
np.testing.assert_allclose(p[1,1],[0,0,1]); np.testing.assert_allclose(p[2,2],[.5,.25,1])
rgb=np.full((3,3,3),[10,20,30],np.uint8); T=np.eye(4); T[:3,3]=[1,2,3]
c=cloud_buffer(d,rgb,k,T,2); assert len(c)==3 and c.dtype.itemsize==16
assert int(c['rgb'][0])==0x0a141e
np.testing.assert_allclose([c['x'][0],c['y'][0],c['z'][0]],[1.5,1.75,4])
print('PASS: metric unprojection, invalid mask, stride, world transform, RGB packing, syntax')
