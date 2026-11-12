
import sys
from pxr import Usd, UsdPhysics, UsdGeom
for path in sys.argv[1:]:
    st=Usd.Stage.Open(path); print("=====",path,"default:",st.GetDefaultPrim().GetPath(), "mpu",UsdGeom.GetStageMetersPerUnit(st), "up",UsdGeom.GetStageUpAxis(st))
    dp=st.GetDefaultPrim(); vs=dp.GetVariantSets()
    for n in vs.GetNames(): print(" variantset",n,vs.GetVariantSet(n).GetVariantNames(),"sel=",vs.GetVariantSet(n).GetVariantSelection())
    for p in st.Traverse():
        t=p.GetTypeName(); apis=[a for a in p.GetAppliedSchemas() if 'Articulation' in a or 'Drive' in a]
        if 'Joint' in t or apis or t=='Xform' and p.GetPath().pathElementCount<=3:
            extra=''
            if 'Joint' in t:
                j=UsdPhysics.Joint(p); b0=j.GetBody0Rel().GetTargets(); b1=j.GetBody1Rel().GetTargets()
                lo=p.GetAttribute('physics:lowerLimit').Get(); hi=p.GetAttribute('physics:upperLimit').Get()
                extra=f" {b0}->{b1} lim=({lo},{hi}) drives={[a for a in p.GetAppliedSchemas() if 'Drive' in a or 'Mimic' in a]}"
            print(" ",p.GetPath(),t,apis,extra)
