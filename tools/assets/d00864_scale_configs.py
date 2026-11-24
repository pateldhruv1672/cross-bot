"""Write configs/assets/d00864_s<100s>.json for the scaled D00864 variants from their derived_report.json.

Same structure and field rules as configs/assets/d00864.json (the 1.00x config), every number taken from the scaled
derivation (tools/assets/d00864_derive.py --scale s), nothing copied from 1.00x except provenance/licence fields.
Field rules (checked against the 1.00x config by --check-ref, which regenerates it from the 1.00x report):
  cup.bottom_d = 2 x base-ring max radius, cup.top_d = 2 x rim-bead outer radius, cup.h = brim z, cone_d_at_z0 = 2 x cone_b
  lid.outer_d = 2 x max flange outer radius, lid.top_z = scanned lid top; lid.dome_d_mid = 2 x median dome radius (documentation
  field, read by no code; the hand-written 1.00x value 0.0691 is 0.23 mm above this rule's 0.06887, so it is not checked)
  interior.axis_xy = cup axis (liquid COM x/y), fill variants / cup_shell / interior from the report
  lid_grip (crossbot.datagen.lid.LID keys) = the 1.00x lid grip dims x s (the scaled surface is an exact uniform scale;
  the measured flange/dome radii are reported beside them as a check)

    python tools/assets/d00864_scale_configs.py [--cache ~/Dhruv/asset_cache/palatial] [--check-ref]
"""
import argparse, hashlib, json, os, statistics, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
SCALES = (0.75, 0.80, 0.85, 0.90)
LID_GRIP_1X = {"flange_outer_bottom_d": 0.0812, "flange_outer_top_d": 0.0786, "flange_top_z": 0.0071,
               "dome_d_bottom": 0.0712, "dome_d_top": 0.0672, "dome_top_z": 0.0181, "dome_bottom_z": 0.0077}


def tag(s):
    return f"s{int(round(s * 100)):03d}"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def make(rep, base, s, dirname):
    G = rep["geometry"]; I = rep["interior"]; P = rep["parts"]; F = rep["fill_variants"]
    axis = F["full"]["liquid"]["com_m"][:2]
    fills = {}
    for k, f in F.items():
        liq = f["liquid"]
        fills[k] = {"fillFraction": f["fillFraction"], "volume_ml": liq["volume_ml"] if liq else 0.0, "level_z_m": liq["level_z_m"] if liq else None,
                    "headspace_below_brim_m": liq["headspace_below_brim_m"] if liq else None, "payload_mass_kg": f["payload_mass_kg"],
                    "payload_com_m": f["payload_com_m"], "principal_inertia": f["principal_inertia"]}
    cfg = {k: base[k] for k in ("id", "name", "repo", "revision", "source_url", "license", "attribution", "source_usd_sha256", "manifest", "cache_env", "cache_default")}
    cfg.update({
        "scale": s, "scale_tag": tag(s), "reference_config": "configs/assets/d00864.json (1.00x, frozen reference)",
        "derived": {"cup": f"{dirname}/D00864_cup_open.usd", "lid": f"{dirname}/D00864_lid.usd", "report": f"{dirname}/derived_report.json",
                    "tool": "tools/assets/d00864_derive.py --scale %.2f" % s, "outputs_sha256": rep["outputs"],
                    "generated_with": "Spark Isaac Sim python (pxr), tools/assets/d00864_scale_configs.py"},
        "frame": base["frame"], "scale_rules": rep.get("scale", {"factor": 1.0}),
        "cup": {"bottom_d": 2 * G["base_ring_r_m"][1], "cone_d_at_z0": 2 * G["cone_b"], "top_d": 2 * G["bead_outer_r_m"], "h": G["brim_z_m"],
                "sleeve_z_m": G["sleeve_z_m"], "sleeve_thickness_m": G["sleeve_thickness_m"], "cone_k": G["cone_k"], "cone_b": G["cone_b"],
                "mass_kg": P["cup"]["mass_kg"]},
        "geometry_outer": {"wall_top_z_m": G["wall_top_z_m"], "bead_outer_r_m": G["bead_outer_r_m"], "base_ring_r_m": G["base_ring_r_m"]},
        "lid": {"flange_bottom_z_m": G["lid_flange_bottom_z_m"], "top_z_m": G["lid_top_z_m"], "ceiling_z_m": G["lid_ceiling_z_m"],
                "outer_d": 2 * max(G["lid_flange_outer_r_m"].values()), "dome_d_mid": 2 * statistics.median(G["lid_dome_r_m"].values()),
                "mass_kg": P["lid"]["mass_kg"], "radial_clearance_flange_to_bead_m": P["lid"]["radial_clearance_flange_to_bead_m"],
                "flange_lead_in_inner_r_m": P["lid"]["flange_lead_in_inner_r_m"]},
        "lid_grip": {k: v * s for k, v in LID_GRIP_1X.items()},
        "fill_variants": fills, "liquid_model": base["liquid_model"], "liquid_density_kg_m3": base["liquid_density_kg_m3"],
        "assumptions": rep["assumptions"],
        "cup_shell": {"mass_kg": P["cup"]["mass_kg"], "com_m": P["cup"]["com_m"], "inertia_about_com": P["cup"]["inertia_about_com"],
                      "note": base["cup_shell"]["note"]},
        "interior": {"floor_z_m": I["floor_z_m"], "brim_z_m": I["brim_z_m"], "full_level_z_m": I["full_level_z_m"], "half_level_z_m": I["half_level_z_m"],
                     "wall_thickness_m": rep["assumptions"]["wall_thickness_m"], "cone_k": G["cone_k"], "cone_b": G["cone_b"], "axis_xy_m": axis,
                     "usable_full_volume_ml": I["usable_full_volume_ml"], "brim_full_volume_ml": I["brim_full_volume_ml"]},
        "brew": base["brew"]})
    return cfg


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", default=os.path.expanduser("~/Dhruv/asset_cache/palatial")); ap.add_argument("--check-ref", action="store_true")
    a = ap.parse_args(); cache = Path(a.cache); base = json.loads((ROOT / "configs/assets/d00864.json").read_text())
    if a.check_ref:          # regenerate the 1.00x numbers with the same rules and compare to the hand-built 1.00x config
        rep = json.loads((cache / "D00864_derived/derived_report.json").read_text()); c1 = make(rep, base, 1.0, "D00864_derived"); bad = []
        for sec, keys in (("cup", ("bottom_d", "top_d", "h", "cone_k", "cone_b", "mass_kg")), ("lid", ("flange_bottom_z_m", "top_z_m", "outer_d", "mass_kg"))):
            for k in keys:
                if abs(c1[sec][k] - base[sec][k]) > 1e-4:
                    bad.append((sec, k, c1[sec][k], base[sec][k]))
        for f in ("empty", "half", "full"):
            if abs(c1["fill_variants"][f]["payload_mass_kg"] - base["fill_variants"][f]["payload_mass_kg"]) > 1e-9:
                bad.append(("fill", f))
        if abs(c1["interior"]["usable_full_volume_ml"] - base["interior"]["usable_full_volume_ml"]) > 1e-6:
            bad.append(("interior", "usable_full_volume_ml"))
        print("CHECK_REF", "OK" if not bad else bad)
        if bad:
            sys.exit(1)
    for s in SCALES:
        d = f"D00864_derived_{tag(s)}"; rep = json.loads((cache / d / "derived_report.json").read_text())
        for fn, h in rep["outputs"].items():
            assert sha(cache / d / fn) == h, f"{d}/{fn} sha mismatch"
        cfg = make(rep, base, s, d)
        p = ROOT / "configs" / "assets" / f"d00864_{tag(s)}.json"; p.write_text(json.dumps(cfg, indent=1)); print("wrote", p.name)


if __name__ == "__main__":
    main()
