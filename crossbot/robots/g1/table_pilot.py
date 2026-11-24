"""Pilot-only station composition, no hardware or policy execution.
Reuses exact existing station builders/assets; runners are new approved simulation fixtures.
"""
import dataclasses, hashlib, importlib.util, json, math, os, sys
from pathlib import Path
import numpy as np

def random_payload(TR, seed):
    rng=np.random.default_rng(730000+int(seed))
    count=int(rng.integers(1,5)); slots=rng.permutation(4)[:count]
    centres=[(-0.075,-0.095),(-0.075,0.095),(0.075,-0.095),(0.075,0.095)]
    cups=[]; info=[]
    for slot in slots:
        original=TR.MUG if int(rng.integers(0,2)) else TR.ESPRESSO
        f=float(rng.uniform(0.1,1.0))
        bottom=0.006; usable=original.height-bottom-original.freeboard
        level=bottom+f*usable; liquid_ml=f*original.liquid_ml
        empty_com=original.height*0.45; liquid_com=bottom+0.5*f*usable
        com=(original.mass_cup*empty_com+liquid_ml*0.001*liquid_com)/(original.mass_cup+liquid_ml*0.001)
        spec=dataclasses.replace(original,liquid_ml=liquid_ml,freeboard=original.height-level,com_height=com)
        xy=np.array(centres[int(slot)])+rng.uniform(-0.008,0.008,2)
        cups.append((spec,tuple(float(v) for v in xy)))
        info.append({'name':spec.name,'fill_fraction':f,'liquid_ml':liquid_ml,'mass_kg':spec.mass,'com_height_m':com,'freeboard_m':spec.freeboard,'xy_m':list(xy),'liquid_model':'quasi-static rigid payload, cylinder-proxy collision, no sloshing'})
    return cups,info

def station_setup(root):
    root=Path(root).expanduser().resolve()
    raw=(root/'setup.json').read_bytes()
    return root,json.loads(raw),hashlib.sha256(raw).hexdigest()

def build_station(stage, root):
    from pxr import Gf, UsdGeom
    import yaml
    root,setup,digest=station_setup(root)
    # Resolve imports from the pinned existing station, not a guessed proxy scene.
    sys.path.insert(0,str(root));sys.path.insert(0,str(root/'tools/envs'))
    spec=importlib.util.spec_from_file_location('g1_pilot_station_scene',root/'scene.py')
    sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    import coffee_station as cs
    import build_coffee_lab as bcl
    arms=sc.build(stage);sc.add_wrist_hardware(stage)
    lay=yaml.safe_load((root/'envs/coffee_lab/layout.yaml').read_text())
    m=dict(next(i for i in lay['xarm_station']['items'] if i.get('semantic')=='coffee_machine'))
    mats={k:bcl._material(stage,k,c,0.4) for k,c in [('silver',(0.74,0.75,0.77)),('black',(0.03,0.03,0.035)),('darkgrey',(0.16,0.16,0.17)),('stand',(0.05,0.05,0.055))]}
    holder=UsdGeom.Xform.Define(stage,'/World/Magnifica')
    bcl._xf(holder,(m['pos'][0],m['pos'][1],float(setup['table']['top_height'])),float(m['facing'])+90.0)
    cs.build_magnifica(stage,'/World/Magnifica/asset',mats,articulated=True)
    cs.build_stand(stage,'/World/BirdEyeStand',setup,mats)
    # A rigid world-frame change, not a station-layout change: canonical station +y becomes world +x.
    # This keeps the G1 evaluation controller on its previously exercised world-x approach direction.
    from pxr import Usd
    for path in ['/World/Table','/World/left','/World/right','/World/Magnifica','/World/BirdEyeStand']:
        pr=stage.GetPrimAtPath(path)
        if not pr:raise RuntimeError('missing station geometry '+path)
        if not pr.IsA(UsdGeom.Xform):UsdGeom.Xform.Define(stage,path)
        xf=UsdGeom.Xformable(stage.GetPrimAtPath(path));ops=list(xf.GetOrderedXformOps())
        op=xf.AddTransformOp(UsdGeom.XformOp.PrecisionDouble,'stationFrame')
        op.Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),-90)))
        xf.SetXformOpOrder([op]+ops)
    return {'source_root':str(root),'setup_sha256':digest,'setup':setup,'arms':arms,'machine':m,
            'world_from_station_yaw_deg':-90,'provenance':'Existing simulation placeholder table, not measured hardware. Source relative table/arm/machine layout retained, rigid world-frame yaw -90deg; arm homes actively held.'}

def coffee_surface(stage,path,spec,fill_info):
    from pxr import Gf,UsdGeom
    c=UsdGeom.Cylinder.Define(stage,path+'/CoffeeSurface')
    c.CreateRadiusAttr(max(0.005,spec.radius-0.004));c.CreateHeightAttr(0.001);c.CreateAxisAttr('Z')
    UsdGeom.XformCommonAPI(c).SetTranslate(Gf.Vec3d(0,0,spec.height-spec.freeboard-spec.height/2))
    c.CreateDisplayColorAttr([(0.12,0.045,0.015)])
    # Visual only. Mass/CoM belong to existing cup rigid body; never a separate floating payload.

def scene_pose(seed,setup,rail_height,yaw_limit):
    rng=np.random.default_rng(740000+int(seed));delta=float(rng.uniform(-yaw_limit,yaw_limit))
    # G1 faces station +y, opposite bases at +y; tray independently rotated about its vertical axis.
    centre=np.array([0.28+float(rng.uniform(-0.035,0.035)),-0.308+float(rng.uniform(-0.004,0.004)),float(setup['table']['top_height'])+rail_height])
    centre=np.array([centre[1],-centre[0],centre[2]])
    return centre,0.0,delta
