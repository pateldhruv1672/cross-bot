"""Derived D00864 USDs: the PhysX API schemas are applied wherever physx* attributes are authored (round-3 finding:
maxDepenetrationVelocity etc. were authored on prims without PhysxRigidBodyAPI and ignored). Skips without the asset cache."""
from pathlib import Path
import pytest
pytest.importorskip("pxr")
from pxr import Usd
from crossbot.datagen.objects import asset_config

CFG = asset_config("D00864"); D = Path(CFG["cache_dir"])
pytestmark = pytest.mark.skipif(not (D / CFG["derived"]["lid"]).exists(), reason="pinned D00864 asset cache not present")
NEED = {"physxRigidBody:": "PhysxRigidBodyAPI", "physxCollision:": "PhysxCollisionAPI", "physxMaterial:": "PhysxMaterialAPI"}


def authored_apis(prim):
    """Authored apiSchemas tokens. GetAppliedSchemas() hides schemas not registered in this USD build (no PhysxSchema
    outside Isaac), but Isaac's PhysX parser reads the authored tokens."""
    lo = prim.GetMetadata("apiSchemas")
    if lo is None:
        return set()
    items = set()
    for k in ("explicitItems", "prependedItems", "appendedItems", "addedItems"):
        items |= set(getattr(lo, k, []) or [])
    return {str(i) for i in items} | set(prim.GetAppliedSchemas())


@pytest.mark.parametrize("part", ["cup", "lid"])
def test_every_physx_attribute_has_its_api_applied(part):
    st = Usd.Stage.Open(str(D / CFG["derived"][part])); bad = []; n = 0
    for p in st.Traverse():
        for a in p.GetAttributes():
            for pre, api in NEED.items():
                if a.GetName().startswith(pre) and a.HasAuthoredValue():
                    n += 1
                    if api not in authored_apis(p):
                        bad.append((str(p.GetPath()), a.GetName()))
    assert not bad, bad[:5]


def test_lid_has_no_unvalidated_physx_overrides():
    """Round-4 fixtures: the depenetration cap / iteration / offset overrides degraded the fit, so none are authored."""
    st = Usd.Stage.Open(str(D / CFG["derived"]["lid"])); lid = st.GetPrimAtPath("/Lid")
    assert not lid.GetAttribute("physxRigidBody:maxDepenetrationVelocity").HasAuthoredValue()
    assert "PhysxRigidBodyAPI" not in authored_apis(lid)
