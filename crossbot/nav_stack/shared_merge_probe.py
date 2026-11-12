import rclpy, math, time, subprocess, os, json
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy
from nav_msgs.msg import OccupancyGrid
import numpy as np

def main():
    rclpy.init(); n=rclpy.create_node('crossbot_merge_probe')
    q=QoSProfile(depth=1,durability=DurabilityPolicy.TRANSIENT_LOCAL,reliability=ReliabilityPolicy.RELIABLE)
    pubs=[n.create_publisher(OccupancyGrid,'/go2/map',q), n.create_publisher(OccupancyGrid,'/g1/map',q)]
    msgs=[]
    for ns,w,h,ox,oy,ix,iy in [('go2',8,6,-1.,-1.,3,3),('g1',12,7,-.5,-1.,1,2)]:
     m=OccupancyGrid(); m.header.frame_id=ns+'/map'; m.info.resolution=.5; m.info.width=w; m.info.height=h
     m.info.origin.position.x=ox; m.info.origin.position.y=oy; m.info.origin.orientation.w=1.
     m.data=[-1]*(w*h); m.data[iy*w+ix]=100; msgs.append(m)
    received=[]; n.create_subscription(OccupancyGrid,'/map',lambda m: received.append(m),q)
    args=['ros2','run','multirobot_map_merge','map_merge','--ros-args','-p','known_init_poses:=true','-p','world_frame:=world','-p','discovery_rate:=2.0','-p','merging_rate:=2.0']
    for ns,x,y,yaw in [('go2',2.,3.,0.),('g1',8.,2.,math.pi/2)]:
     for key,v in [('x',x),('y',y),('z',0.),('yaw',yaw)]:args+=['-p',f'/{ns}/map_merge/init_pose_{key}:={v}']
    log=open('/tmp/merge_probe_node.log','w'); proc=subprocess.Popen(args,stdout=log,stderr=log,start_new_session=True)
    try:
     end=time.monotonic()+16
     while time.monotonic()<end:
      for p,m in zip(pubs,msgs):p.publish(m)
      rclpy.spin_once(n,timeout_sec=.1)
     if not received:raise RuntimeError('no merged map')
     m=received[-1]; grid=np.array(m.data).reshape(m.info.height,m.info.width); iy,ix=np.where(grid==100)
     pts=np.c_[m.info.origin.position.x+(ix+.5)*m.info.resolution,m.info.origin.position.y+(iy+.5)*m.info.resolution]
     expected=np.array([[2.75,3.75],[7.75,2.25]])
     errs=[float(np.min(np.linalg.norm(pts-e,axis=1))) for e in expected] if len(pts) else []
     out={'frame':m.header.frame_id,'occupied_world_xy':pts.tolist(),'expected_xy':expected.tolist(),'nearest_errors_m':errs,'origin':[m.info.origin.position.x,m.info.origin.position.y],'shape':list(grid.shape),'received':len(received)}
     print(json.dumps(out)); json.dump(out,open('/tmp/merge_probe_result.json','w'))
     assert m.header.frame_id=='world' and len(errs)==2 and max(errs)<.01,out
    finally:
     import signal
     os.killpg(proc.pid,signal.SIGINT)
     try:proc.wait(timeout=5)
     except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGTERM)
     n.destroy_node();rclpy.shutdown();log.close()

if __name__ == "__main__":
    main()
