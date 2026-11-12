import sys, json, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import numpy as np

def main():
    from curobo import runtime
    runtime.torch_compile = False
    from crossbot.datagen.curobo_service import PlannerService
    from crossbot.fallback.curobo_depth import make_service
    t=time.time(); svc=make_service(dict(center=(0.0,0.0,1.3), extent=(2.0,1.5,1.0))); dw=svc.depth; print("planner_ready",time.time()-t,flush=True)
    print("depth_installed",flush=True)
    w,h=160,120; K=np.array([[120.,0,w/2],[0,120.,h/2],[0,0,1.]])
    T=np.diag([1.,-1.,-1.,1.]); T[:3,3]=[0,0,2.0]
    v,u=np.mgrid[:h,:w]; d=np.full((h,w),1.1,np.float32)
    d[(abs(u-w/2)<12)&(abs(v-h/2)<12)]=0.85
    frames=[dict(sensor="synthetic_rgbd",stamp=1.0,depth_m=d,K=K,T_world_optical=T)]
    q=[0.,-0.6,0.,1.,0.,1.6,0.]
    out=svc.depth_update(frames,{"left":q,"right":q});print("world",out,flush=True)
    print("grid",dw.grid.dims,dw.grid.pose,tuple(dw.grid.feature_tensor.shape),flush=True)
    goal=svc.fk("right",q)
    goal["pos"][0] -= 0.025
    r=svc.depth_plan_pose(side="right",q_start=q,goal=goal,other_q=q,max_attempts=2)
    print("plan",{k:v for k,v in r.items() if k!="traj"},flush=True)
    print("dry",svc.depth_check("right",r["traj"]["q"] if r.get("traj") else [q],other_q=q),flush=True)
    from curobo._src.geom.collision.buffer_collision import CollisionBuffer
    from curobo.types import DeviceCfg
    import torch
    # Two world-frame spheres: one penetrating the observed top surface, one well above it.
    points=np.array([[0.0,0.0,1.15,1.],[0.4,0.0,1.50,1.]])
    local=(svc.base_inv["right"] @ points.T).T[:,:3]
    ss=torch.tensor(np.c_[local,[0.05,0.05]],device="cuda",dtype=torch.float32).reshape(1,1,2,4).contiguous()
    buf=CollisionBuffer.from_shape(ss.shape,DeviceCfg(device=ss.device,dtype=torch.float32))
    cost=svc.mp.scene_collision_checker.get_sphere_distance_raw(ss,buf,torch.ones(1,device="cuda"),torch.zeros(1,device="cuda"))
    vals=cost.reshape(-1).tolist(); print("known_sphere_costs",vals,flush=True)
    assert r["success"] and vals[0] > 0 and vals[1] == 0, "native collision discrimination failed"
    Path("runs/fallback").mkdir(parents=True, exist_ok=True)
    with open("runs/fallback/depth_smoke.json","w") as f:json.dump({"synthetic":True,"motion_executed":False,"world":out,"plan":{k:v for k,v in r.items() if k!="traj"},"native_sphere_cost_m":vals,"n_waypoints":len(r["traj"]["q"]),"wall_s":time.time()-t},f,indent=2)

if __name__=="__main__":
    try:main()
    except Exception:
        traceback.print_exc();sys.exit(1)
