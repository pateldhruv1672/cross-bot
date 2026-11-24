"""Scene asset helpers that need only pxr (unit-testable without Isaac).

dev32-prep finding: the SimReady red mug (dishware_mug_coffee_a01) keeps its mesh collider inside an INSTANCED prim
(Geometry/body_01_obj_00 is instanceable). Usd.PrimRange with the default predicate does not visit instance proxies,
so the old visual strip in tray_sim left PhysicsCollisionAPI + PhysicsMeshCollisionAPI (approximation 'sdf') + MassAPI
on body_01_mesh_00: the 'visual' mug, handle included, was an active collider of the cup body. strip_visual_physics()
de-instances first, strips everything, and remaining_physics() reports what is left (callers fail closed on any)."""
from pxr import Usd, UsdPhysics

STRIP_APIS = ("PhysicsRigidBodyAPI", "PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysicsMassAPI",
              "PhysxRigidBodyAPI", "PhysxCollisionAPI", "PhysxConvexHullCollisionAPI", "PhysxConvexDecompositionCollisionAPI",
              "PhysxSDFMeshCollisionAPI", "PhysxTriangleMeshCollisionAPI", "PhysxTriangleMeshSimplificationCollisionAPI",
              "PhysxContactReportAPI")
_ALL = Usd.TraverseInstanceProxies(Usd.PrimDefaultPredicate)


def deinstance(prim, max_rounds: int = 16) -> int:
    """Make every instance under (and including) prim editable. Returns the number of prims de-instanced."""
    n = 0
    for _ in range(max_rounds):
        inst = [q for q in Usd.PrimRange(prim, _ALL) if q.IsInstance() and not q.IsInstanceProxy()]
        if not inst:
            return n
        for q in inst:
            q.SetInstanceable(False); n += 1
    raise RuntimeError("instances remain after de-instancing rounds")


def remaining_physics(prim) -> list:
    """(path, schemas) of every prim under prim, INCLUDING instance proxies, that still carries a body/collision/mass
    schema or is an active joint. PhysicsMaterialAPI is allowed (materials do not collide)."""
    out = []
    for q in Usd.PrimRange(prim, _ALL):
        bad = [s for s in q.GetAppliedSchemas() if s in STRIP_APIS or s.startswith("PhysxSDF")]
        if bad or (q.IsA(UsdPhysics.Joint) and q.IsActive()):
            out.append((str(q.GetPath()), bad or ["Joint"]))
    return out


def strip_visual_physics(prim) -> dict:
    """Remove every rigid-body / collider / mass schema and deactivate joints under a referenced VISUAL asset, so the
    physics of the owning body is only what the caller authors. Returns {'deinstanced': n, 'removed': m}."""
    n_inst = deinstance(prim)
    removed = 0
    for q in Usd.PrimRange(prim):
        for s in list(q.GetAppliedSchemas()):
            if s in STRIP_APIS or s.startswith("PhysxSDF"):
                q.RemoveAppliedSchema(s); removed += 1
        if q.IsA(UsdPhysics.Joint):
            q.SetActive(False)
    left = remaining_physics(prim)
    if left:
        raise RuntimeError(f"visual asset still has physics after strip: {left[:3]}")
    return {"deinstanced": n_inst, "removed": removed}
