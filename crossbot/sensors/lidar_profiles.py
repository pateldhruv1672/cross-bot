"""RTX lidar profiles for the Livox MID-360 (Unitree G1) and the Unitree 4D LiDAR L1 (Unitree Go2).

Isaac Sim 6 ships no profile for either sensor. A profile is written twice, from one Python description:

* ``<name>.json``: the lidar JSON schema NVIDIA ships in ``omni.sensors.nv.common/data/lidar/*.json``
  (``class/type/name/driveWorksId/profile{...}``), i.e. the source format the shipped USD assets are generated from
  (their USD layer docs say "Generated from <name>.json").
* ``<name>.usda``: an ``OmniLidar`` prim with ``OmniSensorGenericLidarCoreAPI`` attributes
  (``omni:sensor:Core:*`` and one ``emitterState:s001`` instance), the format Isaac Sim 6
  ``isaacsim.sensors.experimental.rtx.Lidar.create(path, usd_path=...)`` loads. Attribute names and types mirror the
  shipped ``/Isaac/Sensors/NVIDIA/Example_Rotary.usda`` (Isaac 6.0 asset root).

Scan model (both sensors are modelled as ROTARY scanners; the vendors' internal optics are not public):

* MID-360: 40 emitters spread over the published -7..+52 deg vertical FOV, fired 5000 times per second
  (40 x 5000 = 200,000 points/s, the published first-return point rate) on a 10 Hz rotor (20,000 points per scan).
  Emitters fire at evenly spaced offsets inside the 200 us firing period and the elevation rows are assigned to
  firing slots in golden-ratio order, so the rows are staggered in azimuth instead of forming a regular grid. The real Livox pattern is
  non-repetitive (it fills in over time); this profile repeats every scan. That is a documented approximation.
* L1: one vertical sweep of 120 samples over 0..90 deg elevation, fired 180 times per second (the published
  180 Hz vertical scanning frequency): 120 x 180 = 21,600 points/s, the published effective rate. Each sample of a
  sweep is offset in azimuth by the rotor motion during the sweep, so the sweeps are slanted like the real mirror
  scan and together cover all 360 deg. Deviation: the rotor runs at 10 Hz instead of the published 11 Hz. Measured
  on the DGX Spark (Isaac Sim 6.0.1): an 11 Hz lidar crashes the RTX sensor plugin as soon as any 10 Hz lidar
  (the G1's MID-360, or NVIDIA's own Example_Rotary) is in the same stage, and on its own it lost about 40 % of
  its points with accumulated outputs on the 60 Hz render loop; at 10 Hz both problems disappear. Go2 software
  republishes the cloud at about 15 Hz anyway (crossbot.sensors.ros_contract.ScanRechunker reproduces that).
  Isaac repeats the same pattern every revolution; the real L1 is non-repetitive.

rangeOffsetM + nearRangeM equal the blind zone (MID-360 0.05 + 0.05 m, L1 0.025 + 0.025 m): rays start rangeOffsetM
out, so a robot shell around the sensor neither returns nor blocks. Measured with a cube in front of the sensor: the
MID-360 sees no near face closer than 0.1 m (0.07 m: none, 0.12 m: returned), matching its spec; the L1 sees none
closer than about 0.1 m (0.07 m: none, 0.12 m: returned), worse than its 0.05 m spec. Behind a too-close object the
far face or the scene behind it can return (seen through instead of shadowed). Without it the closed G1 head mesh around the MID-360 (the real head has an optical
window) blocked every ray above ~7 deg elevation (measured on the Spark: 2,751 instead of 19,897 points per scan,
elevation -7.4..6.8 deg, matching the laptop pilot's 2,690). Trade-off: an object inside the blind zone is seen
through instead of shadowing what is behind it.

minDistBetweenEchosM is set to 0.01 m: the OmniSensorGenericLidarCoreAPI default (0.4 m) silently drops every
return closer than ~0.4 m (measured on the Spark: a surface at 0.15 / 0.30 m gave no returns, at 0.5 m it did);
with 0.01 m both lidars return at 0.15 m. The key is not in NVIDIA's shipped JSON files.

Sources are listed in SOURCES and in configs/robots/*_sensors.yaml.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List

SOURCES = {
    "mid360": "https://www.livoxtech.com/mid-360/specs",
    "l1": "https://oss-global-cdn.unitree.com/static/f5ca3e9038d44ca29f711f90005a2185.pdf (Unitree 4D LiDAR-L1 user manual v1.0) and https://www.unitree.com/LiDAR/",
    "isaac_json_schema": "Isaac Sim 6.0.1 extscache/omni.sensors.nv.common-3.0.0/data/lidar/Example_Rotary.json",
    "isaac_usd_schema": "Isaac Sim 6.0 asset /Isaac/Sensors/NVIDIA/Example_Rotary.usda; omni.usd.schema.omni_sensors generatedSchema.usda (OmniSensorGenericLidarCoreAPI)",
}

GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def _golden_order(n: int) -> List[int]:
    """Firing slot of each emitter: emitters sorted by frac(i * golden ratio). Deterministic and well spread."""
    keys = sorted(range(n), key=lambda i: (i * GOLDEN) % 1.0)
    slot = [0] * n
    for s, i in enumerate(keys):
        slot[i] = s
    return slot


def _emitter_state(az: List[float], el: List[float], fire_ns: List[int]) -> Dict:
    n = len(el)
    return {
        "azimuthDeg": [round(float(a), 6) for a in az],
        "elevationDeg": [round(float(e), 6) for e in el],
        "fireTimeNs": [int(t) for t in fire_ns],
        "channelId": list(range(1, n + 1)),
        "rangeId": [0] * n,
    }


def mid360_profile() -> Dict:
    """Livox MID-360: 360 x (-7..52) deg, 200k pts/s first return, 10 Hz, 0.1 m blind zone, 40 m @10% / 70 m @80%."""
    n, fire_hz, scan_hz = 40, 5000, 10
    period_ns = 1e9 / fire_hz
    rows = [-7.0 + 59.0 * i / (n - 1) for i in range(n)]
    # Isaac requires non-decreasing fire times in emitter order, so emitters are listed in firing order and the
    # elevation rows are assigned to firing slots in golden-ratio order (staggers the rows in azimuth).
    slot = _golden_order(n)
    el = [0.0] * n
    for row, s in enumerate(slot):
        el[s] = rows[row]
    fire_ns = [int(round(s * period_ns / n)) for s in range(n)]
    return {
        "class": "sensor",
        "type": "lidar",
        "name": "Livox MID-360 (Cross-Bot approximation)",
        "driveWorksId": "GENERIC",
        "profile": {
            "scanType": "rotary",
            "intensityProcessing": "normalization",
            "rotationDirection": "CCW",
            "rayType": "IDEALIZED",
            "nearRangeM": 0.05,
            "rangeOffsetM": 0.05,
            "farRangeM": 70.0,
            "startAzimuthOffsetDeg": 0.0,
            "rangeResolutionM": 0.002,
            "rangeAccuracyM": 0.02,
            "peakPowerW": 10.0,
            "minReflectance": 0.1,
            "minReflectanceRange": 40.0,
            "wavelengthNm": 905.0,
            "pulseTimeNs": 6,
            "azimuthErrorMean": 0.0,
            "azimuthErrorStd": 0.15,
            "elevationErrorMean": 0.0,
            "elevationErrorStd": 0.15,
            "maxReturns": 1,
            "minDistBetweenEchosM": 0.01,
            "scanRateBaseHz": scan_hz,
            "patternFiringRateHz": fire_hz,
            "numberOfEmitters": n,
            "numberOfChannels": n,
            "rangeCount": 1,
            "ranges": [{"min": 0.05, "max": 70.0}],
            "stateResolutionStep": 1,
            "emitterStateCount": 1,
            "emitterStates": [_emitter_state([0.0] * n, el, fire_ns)],
            "intensityMappingType": "LINEAR",
        },
        "crossbot": {
            "points_per_second": n * fire_hz,
            "frame_rate_hz": scan_hz,
            "vertical_fov_deg": [-7.0, 52.0],
            "horizontal_fov_deg": 360.0,
            "source": SOURCES["mid360"],
            "approximation": "repeating staggered 40-row pattern; the real Livox scan is non-repetitive",
        },
    }


def l1_profile(n: int = 60, fire_hz: int = 360) -> Dict:
    """Unitree L1: 360 x 90 deg hemisphere, 21,600 effective pts/s, 11 Hz rotor, 0.05-30 m (see module doc for the sweep model)."""
    scan_hz = 10
    period_ns = 1e9 / fire_hz
    sweep_deg = 360.0 * scan_hz / fire_hz  # rotor advance during one vertical sweep (20 deg)
    el = [90.0 * (i + 0.5) / n for i in range(n)]
    az = [sweep_deg * i / n for i in range(n)]
    fire_ns = [int(round(i * period_ns / n)) for i in range(n)]
    return {
        "class": "sensor",
        "type": "lidar",
        "name": "Unitree 4D LiDAR L1 (Cross-Bot approximation)",
        "driveWorksId": "GENERIC",
        "profile": {
            "scanType": "rotary",
            "intensityProcessing": "normalization",
            "rotationDirection": "CW",
            "rayType": "IDEALIZED",
            "nearRangeM": 0.025,
            "rangeOffsetM": 0.025,
            "farRangeM": 30.0,
            "startAzimuthOffsetDeg": 0.0,
            "rangeResolutionM": 0.008,
            "rangeAccuracyM": 0.02,
            "peakPowerW": 10.0,
            "minReflectance": 0.1,
            "minReflectanceRange": 30.0,
            "wavelengthNm": 905.0,
            "pulseTimeNs": 6,
            "azimuthErrorMean": 0.0,
            "azimuthErrorStd": 0.0,
            "elevationErrorMean": 0.0,
            "elevationErrorStd": 0.0,
            "maxReturns": 1,
            "minDistBetweenEchosM": 0.01,
            "scanRateBaseHz": scan_hz,
            "patternFiringRateHz": fire_hz,
            "numberOfEmitters": n,
            "numberOfChannels": n,
            "rangeCount": 1,
            "ranges": [{"min": 0.025, "max": 30.0}],
            "stateResolutionStep": 1,
            "emitterStateCount": 1,
            "emitterStates": [_emitter_state(az, el, fire_ns)],
            "intensityMappingType": "LINEAR",
        },
        "crossbot": {
            "points_per_second": n * fire_hz,
            "frame_rate_hz": scan_hz,
            "vertical_fov_deg": [0.0, 90.0],
            "horizontal_fov_deg": 360.0,
            "source": SOURCES["l1"],
            "approximation": f"{fire_hz // scan_hz} slanted {n}-sample vertical sweeps per revolution at {fire_hz} Hz on a 10 Hz "
                             "rotor (real L1: 120-sample sweeps at 180 Hz, 11 Hz rotor, non-repetitive). 120 x 180 Hz loses "
                             "most of each scan whenever the physics step aliases with the 5.6 ms firing period (measured: "
                             "physics 180 / 200 Hz return 1-2 of 18 sweeps); 60 x 360 Hz is complete at 60-1000 Hz physics. "
                             "Mirror optics, intensity and 43,200 pts/s raw sampling not modelled",
            "published_rotor_hz": 11,
        },
    }


PROFILES = {"Livox_MID360": mid360_profile, "Unitree_L1": l1_profile}


def expected_points_per_scan(profile: Dict) -> float:
    p = profile["profile"]
    return p["numberOfEmitters"] * p["patternFiringRateHz"] / p["scanRateBaseHz"]


# ---------------------------------------------------------------- USD (OmniLidar) writer
_TOKEN = {"rotary": "ROTARY", "solidState": "SOLID_STATE", "normalization": "NORMALIZATION"}


def _fmt(v) -> str:
    if isinstance(v, bool):
        return "1" if v else "0"
    if isinstance(v, float):
        return repr(round(v, 6)).rstrip("0").rstrip(".") if not v.is_integer() else str(int(v))
    return str(v)


def _arr(vals) -> str:
    return "[" + ", ".join(_fmt(v) for v in vals) + "]"


def profile_to_usda(profile: Dict, prim_name: str) -> str:
    """OmniLidar prim with OmniSensorGenericLidarCoreAPI attributes, same names/types as Isaac 6 Example_Rotary.usda."""
    p = profile["profile"]
    st = p["emitterStates"][0]
    n = p["numberOfEmitters"]
    zeros = [0.0] * n
    scalars = [
        ("bool", "accumulateOutputs", True),
        ("float", "azimuthErrorMean", float(p["azimuthErrorMean"])),
        ("float", "azimuthErrorStd", float(p["azimuthErrorStd"])),
        ("float", "elevationErrorMean", float(p["elevationErrorMean"])),
        ("float", "elevationErrorStd", float(p["elevationErrorStd"])),
        ("float", "farRangeM", float(p["farRangeM"])),
        ("token", "intensityMappingType", '"%s"' % p["intensityMappingType"]),
        ("token", "intensityProcessing", '"%s"' % _TOKEN[p["intensityProcessing"]]),
        ("uint", "maxReturns", int(p["maxReturns"])),
        ("float", "minDistBetweenEchosM", float(p.get("minDistBetweenEchosM", 0.4))),
        ("float", "rangeOffsetM", float(p.get("rangeOffsetM", 0.0))),
        ("float", "minReflectance", float(p["minReflectance"])),
        ("float", "minReflectionRangeM", float(p["minReflectanceRange"])),
        ("float", "nearRangeM", float(p["nearRangeM"])),
        ("uint", "numberOfChannels", int(p["numberOfChannels"])),
        ("uint", "numberOfEmitters", n),
        ("uint", "patternFiringRateHz", int(p["patternFiringRateHz"])),
        ("float", "peakPowerW", float(p["peakPowerW"])),
        ("uint", "pulseTimeNs", int(p["pulseTimeNs"])),
        ("float", "rangeAccuracyM", float(p["rangeAccuracyM"])),
        ("uint", "rangeCount", int(p["rangeCount"])),
        ("float", "rangeResolutionM", float(p["rangeResolutionM"])),
        ("token", "rayType", '"%s"' % p["rayType"]),
        ("uint", "reportRateBaseHz", int(p["patternFiringRateHz"])),
        ("token", "rotationDirection", '"%s"' % p["rotationDirection"]),
        ("uint", "scanRateBaseHz", int(p["scanRateBaseHz"])),
        ("token", "scanType", '"%s"' % _TOKEN[p["scanType"]]),
        ("bool", "skipDroppingInvalidPoints", False),
        ("float", "startAzimuthOffsetDeg", float(p["startAzimuthOffsetDeg"])),
        ("uint", "stateResolutionStep", int(p["stateResolutionStep"])),
        ("float", "waveLengthNm", float(p["wavelengthNm"])),
    ]
    arrays = [
        ("float[]", "rangesMinM", [float(r["min"]) for r in p["ranges"]]),
        ("float[]", "rangesMaxM", [float(r["max"]) for r in p["ranges"]]),
    ]
    es = [
        ("float[]", "azimuthDeg", st["azimuthDeg"]),
        ("uint[]", "channelId", st["channelId"]),
        ("float[]", "distanceCorrectionM", zeros),
        ("float[]", "elevationDeg", st["elevationDeg"]),
        ("float[]", "emitterPeakPowerW", zeros),
        ("uint[]", "fireTimeNs", st["fireTimeNs"]),
        ("float[]", "focalDistM", zeros),
        ("float[]", "focalSlope", zeros),
        ("float[]", "horOffsetM", zeros),
        ("uint[]", "rangeId", st["rangeId"]),
        ("float[]", "vertOffsetM", zeros),
    ]
    lines = [
        "#usda 1.0",
        "(",
        '    defaultPrim = "%s"' % prim_name,
        '    doc = "Generated by crossbot.sensors.lidar_profiles from %s.json (Cross-Bot). %s"' % (
            prim_name, profile.get("crossbot", {}).get("approximation", "")),
        "    metersPerUnit = 1",
        '    upAxis = "Z"',
        ")",
        "",
        'def OmniLidar "%s" (' % prim_name,
        '    prepend apiSchemas = ["OmniSensorGenericLidarCoreAPI"]',
        ")",
        "{",
    ]
    for typ, name, val in scalars:
        lines.append("    %s omni:sensor:Core:%s = %s" % (typ, name, _fmt(val)))
    for typ, name, val in arrays:
        lines.append("    %s omni:sensor:Core:%s = %s" % (typ, name, _arr(val)))
    for typ, name, val in es:
        lines.append("    %s omni:sensor:Core:emitterState:s001:%s = %s" % (typ, name, _arr(val)))
    lines += [
        '    string omni:sensor:modelName = "%s"' % prim_name,
        "    float omni:sensor:tickRate = %s" % _fmt(float(p["scanRateBaseHz"])),
        "}",
        "",
    ]
    return "\n".join(lines)


def write_assets(out_dir: str | Path) -> Dict[str, Path]:
    """Write <vendor>/<name>.json and .usda for every profile. Returns {name: usda_path}."""
    out = Path(out_dir)
    written = {}
    for name, fn in PROFILES.items():
        prof = fn()
        vendor = name.split("_")[0]
        d = out / vendor
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{name}.json").write_text(json.dumps(prof, indent=2) + "\n")
        (d / f"{name}.usda").write_text(profile_to_usda(prof, name))
        written[name] = d / f"{name}.usda"
    return written


if __name__ == "__main__":
    import sys
    root = Path(__file__).resolve().parents[2] / "assets" / "lidar_configs"
    for k, v in write_assets(sys.argv[1] if len(sys.argv) > 1 else root).items():
        print(k, v)
