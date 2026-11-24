
import os, json, sys
from pxr import Usd, UsdGeom, UsdPhysics, Sdf
sys.path.insert(0, ".")
_SR = "envs/coffee_lab/assets/simready"
paths = {"mug": os.path.join(_SR, "mug_red", "dishware_mug_coffee_a01", "simready_usd", "sm_dishware_mug_coffee_a01_01.usd"),
         "espresso_cup": os.path.join(_SR, "mug_white", "D00160", "simready_usd", "D00160.usd")}
out = {}
for name, p in paths.items():
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/W")
    vx = UsdGeom.Xform.Define(st, "/W/visual"); vp = vx.GetPrim(); vp.GetReferences().AddReference(os.path.abspath(p)); vp.SetInstanceable(False)
    def scan(pred):
        res = []
        for q in Usd.PrimRange(vp, pred):
            schemas = [s for s in q.GetAppliedSchemas() if "Physics" in s or "Physx" in s]
            if schemas or q.IsA(UsdPhysics.Joint):
                res.append((str(q.GetPath()), q.GetTypeName(), schemas, q.IsInstance(), q.IsInstanceProxy()))
        return res
    before_default = scan(Usd.PrimDefaultPredicate)
    before_all = scan(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
    # harness strip (default PrimRange)
    for q in Usd.PrimRange(vp):
        for api in (UsdPhysics.RigidBodyAPI, UsdPhysics.CollisionAPI, UsdPhysics.MeshCollisionAPI, UsdPhysics.MassAPI):
            if q.HasAPI(api):
                q.RemoveAPI(api)
        if q.IsA(UsdPhysics.Joint):
            q.SetActive(False)
    after_all = scan(Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate))
    instances = [str(q.GetPath()) for q in Usd.PrimRange(vp, Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)) if q.IsInstance()]
    out[name] = {"physics_prims_default_traversal": before_default, "physics_prims_incl_instance_proxies": before_all,
                 "remaining_after_harness_strip": after_all, "instance_prims": instances}
    # also bounds of meshes (visual) in asset frame
    bb = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    r = bb.ComputeWorldBound(vp).ComputeAlignedRange()
    out[name]["bounds"] = [list(r.GetMin()), list(r.GetMax())]
print(json.dumps(out, indent=1, default=str)[:6000])
json.dump(out, open("/tmp/g1_cup_physics_probe.json", "w"), indent=1, default=str)
