"""The G1 top camera as the team reads it (contract: cross-bot/state/parallelRun/g1TopCamera/contract).

g1_top_cam is an ADDED sensor: one wide-FOV RGB-D camera on top of the G1 head, above the stock head D435, pitched down and
forward (the stock G1 has only the head D435 and the MID-360). The G1 executor publishes what it and the MID-360 measure as
ready.json "top_view"; the strict live bridge forwards it in observe() as executor_view (core change proposal A,
g1TopCamera/contractChanges). Nothing here decides a step: it reads, ages and words the view so the planner, the Cosmos check
and Safety see the same measurement.

Executor contract as built by the G1 skill layer (local commit 7e89019, g1TopCamera/skillLayer): <g1 exec dir>/top_view.json and
a copy in ready.json top_view with status ok|stale|invalid|missing (+ why), frame_id, t_sim, t_wall, age_s, max_age_s, intrinsics,
mount, pose_est {x, y, yaw_deg, sigma_xy_m, sigma_yaw_deg, t_sim, source}, provenance, lidar, rgb {path, frame_id, sha256},
depth {path} and sectors[12] {bearing_deg, nearest_return_m, floor_observed_to_m, bounded_by, points} (null unless ok). Both
those names and the team's earlier proposal names below are read; people, tables and place_standoff_m are NOT yet published
(requested from the skill layer), so approach is refused fail-closed until they are.

Fields read (all optional; a missing field is reported as unknown, never filled in):
  top_view.t_wall           publication wall time (s); age = now - t_wall
  top_view.t_capture        wall time of the frame (defaults to t_wall)
  top_view.image            path of the top-camera RGB frame (jpg/png)
  top_view.pose_at_capture  [x, y, yaw_deg] coffee_lab pose when captured (robot-frame items are converted with it)
  top_view.sectors          [{bearing_deg, nearest_m, advance_m, bound, seen_fraction}] per 30 deg, robot frame
  top_view.people           [{bearing_deg, range_m, std_m}] robot frame
  top_view.tables           [{id|null, centre, frame, std_m, sides: [{side, edge_mid, normal_deg, free, clear_m, seen_fraction}]}]
                            frame "coffee_lab" (default) or "robot" ([range_m, bearing_deg] pairs are not used: x, y metres)
  top_view.place_standoff_m distance from a table edge to the G1 stance for place (body reach), published by the executor
  top_view.source           how it was measured (e.g. "g1_top_cam depth + MID-360")
  loaded_motion             {certified: bool, reason: str} (G1-L1)
  pose_estimate             {sigma_xy_m}"""
from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from .rules import start_pose_file

SENSOR = "g1_top_cam (added RGB-D camera on top of the G1 head; not on the stock G1)"


def read(ctx) -> Dict[str, Any]:
    """Newest executor view: from the live bridge's observe (executor_view), else the executor's ready.json named by
    CROSSBOT_G1_READY (same machine). Cached in ctx.extra['g1_view'] with how it was obtained. Never raises."""
    via, ev = None, None
    try:
        obs = ctx.body.observe(full=False)
        ev = obs.get("executor_view")
        via = "live bridge observe (executor_view)" if ev else None
    except Exception as e:
        ctx.journal("top_view_observe_error", error=f"{type(e).__name__}: {str(e)[:200]}")
    if not ev and start_pose_file():
        try:
            rd = json.loads(Path(start_pose_file()).read_text(encoding="utf-8"))
            ev = {k: rd.get(k) for k in ("top_view", "loaded_motion", "pose_estimate", "t_wall", "robot_pose_lab")}
            pp = Path(start_pose_file()).with_name("top_view_perceived.json")
            if pp.exists():
                ev["top_view_perceived"] = json.loads(pp.read_text(encoding="utf-8"))
            ev["exec_dir"] = str(Path(start_pose_file()).parent)
            via = "executor ready.json file (CROSSBOT_G1_READY)"
        except Exception as e:
            ctx.journal("top_view_file_error", error=f"{type(e).__name__}: {str(e)[:200]}")
    xd = (ev or {}).get("exec_dir") or (str(Path(start_pose_file()).parent) if start_pose_file() else None)
    s_geo, s_ppl = stored_scan(xd)
    out = {"view": (ev or {}).get("top_view"), "perceived": (ev or {}).get("top_view_perceived"), "stored": s_geo, "stored_people": s_ppl,
           "exec_dir": xd, "loaded_motion": (ev or {}).get("loaded_motion"),
           "pose_estimate": (ev or {}).get("pose_estimate"), "via": via, "read_at": time.time()}
    ctx.extra["g1_view"] = out
    return out


STORE_SCAN = 12          # newest stored observations examined per read (frame ids are monotonic)


def stored_scan(exec_dir):
    """T13-1 (option B, coordinator v13r2Hold): the executor stores each frame's observation as published at capture next to the
    frame's raw files (<exec_dir>/top/<frame_id>_obs.json: geometry intact, status at capture; completed with that frame's people
    and tables once SAM 3 finished it). Returns (newest stored observation with status ok and geometry, newest stored observation
    whose people are ok). Planning context only: the live dispatch check (S19) never uses them. (None, None) when the executor
    stores none (older executors). Never raises."""
    geo = ppl = None
    try:
        if not exec_dir:
            return None, None
        top = Path(exec_dir) / "top"
        if not top.is_dir():
            return None, None
        for p in sorted(top.glob("*_obs.json"), reverse=True)[:STORE_SCAN]:
            try:
                o = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue                                    # being written; take the next older one
            if not isinstance(o, dict):
                continue
            o["_source"] = "store:" + p.name
            if geo is None and o.get("status") in (None, "ok") and o.get("sectors") is not None:
                geo = o
            if ppl is None and (o.get("people") or {}).get("status") == "ok":
                ppl = o
            if geo is not None and ppl is not None:
                break
    except Exception:
        return geo, ppl
    return geo, ppl


def stored_obs(exec_dir) -> Optional[Dict[str, Any]]:
    return stored_scan(exec_dir)[0]


def cached(ctx, max_age_s: float = 2.0) -> Dict[str, Any]:
    v = ctx.extra.get("g1_view")
    if v and time.time() - float(v.get("read_at") or 0) <= max_age_s:
        return v
    return read(ctx)


def age_s(tv: Optional[Dict[str, Any]], now: Optional[float] = None) -> Optional[float]:
    if not tv:
        return None
    t = tv.get("t_capture", tv.get("t_wall"))
    if t is None and tv.get("age_s") is not None and tv.get("_read_at") is not None:
        t = float(tv["_read_at"]) - float(tv["age_s"])
    try:
        a = (time.time() if now is None else now) - float(t)
    except Exception:
        return None
    return a if math.isfinite(a) else None


def status(tv, max_age_s: float, now: Optional[float] = None, producer_bound: bool = True) -> str:
    """'unknown' (no view or no time stamp), 'future' (stamp ahead of the clock), 'stale' (older than max_age_s, or older than the
    executor's own max_age_s), the executor's own non-ok status (stale|invalid|missing), or 'fresh'. Fail-closed."""
    if tv and tv.get("status") not in (None, "ok"):
        return str(tv.get("status"))
    if producer_bound and tv and tv.get("max_age_s") is not None:
        try:
            max_age_s = min(float(max_age_s), float(tv["max_age_s"]))
        except Exception:
            pass
    a = age_s(tv, now)
    if a is None:
        return "unknown"
    if a < -2.0:
        return "future"
    return "stale" if a > max_age_s else "fresh"


def refusal(tv, max_age_s: float, now: Optional[float] = None, frame_id=None, producer_bound: bool = True,
            require_people: bool = False) -> Optional[str]:
    """Same semantics as the producer's crossbot/robots/g1/top_camera.check_fresh (skill layer 7e89019, not yet on this
    branch): a reason for missing, non-ok (stale / invalid / missing), stale by age, wrong frame or no RGB file; None = usable."""
    if not tv:
        return "no top-camera observation published (missing)"
    if tv.get("status") not in (None, "ok"):
        return f"top-camera observation {tv.get('status')}" + (f" ({tv.get('why')})" if tv.get("why") else "")
    st = status(tv, max_age_s, now, producer_bound)
    if st != "fresh":
        a = age_s(tv, now)
        lim = min(float(max_age_s), float(tv["max_age_s"])) if (producer_bound and tv.get("max_age_s") is not None) else float(max_age_s)
        return f"top-camera observation {st}" + (f" ({a:.2f} s old, limit {lim:.2f} s)" if a is not None else "")
    if frame_id is not None and str(tv.get("frame_id")) != str(frame_id):
        return f"top-camera observation is frame {tv.get('frame_id')}, not the cited frame {frame_id}"
    if not frame_path(tv):
        return "top-camera observation has no readable RGB file"
    if require_people and people_of(tv).get("status") != "ok":
        pp = people_of(tv)
        return f"people for frame {tv.get('frame_id')} are {pp.get('status')}: {pp.get('why')}"
    return None


def choose_cited(view: Dict[str, Any], perceived_max_age_s: float, latest_max_age_s: float, now: Optional[float] = None):
    """Which observation a decision is made on (no choice of step): the newest PERCEIVED frame (geometry + people + tables of the
    same frame_id) when usable, else the latest geometry frame (people/tables then unknown), else none. Returns (obs, kind, why)."""
    pv, lv, sv = (view or {}).get("perceived"), (view or {}).get("view"), (view or {}).get("stored")
    wp = refusal(pv, perceived_max_age_s, now, producer_bound=False)
    if wp is None:
        return pv, "perceived", None
    # T13-1: the newest observation stored at capture (geometry as published, status at capture), same age bound as a perceived
    # frame; its people are not used (the decision's people come from newest_people)
    ws = refusal(sv, perceived_max_age_s, now, producer_bound=False) if sv else "no stored observation (executor stores none yet)"
    if ws is None:
        return sv, "stored", f"perceived frame not usable ({wp})"
    wl = refusal(lv, latest_max_age_s, now)
    if wl is None:
        return lv, "latest", f"perceived frame not usable ({wp}); stored: {ws}"
    return None, None, f"perceived: {wp}; stored: {ws}; latest: {wl}"


def cite(tv) -> Optional[Dict[str, Any]]:
    """The exact frame a decision is made on: frame id, RGB path and its sha256 as published (rgb.sha256), or None."""
    p = frame_path(tv)
    if not p:
        return None
    rgb = (tv or {}).get("rgb") or {}
    return {"frame_id": rgb.get("frame_id", tv.get("frame_id")), "path": p, "sha256": rgb.get("sha256"), "t_wall": tv.get("t_wall"),
            "status": tv.get("status"), "cited_at": time.time(), "obs": tv}


def cited_frame_file(c: Optional[Dict[str, Any]]) -> (Optional[str], Optional[str]):
    """(path, None) when the cited frame's file still exists with the published sha256; (None, reason) otherwise (rotated out
    of the producer's ring, rewritten, or never cited). Never substitutes another image."""
    if not c or not c.get("path"):
        return None, "no frame was cited for this decision"
    p = str(c["path"])
    if not os.path.exists(p):
        return None, f"cited frame {c.get('frame_id')} is no longer on disk (rotated out of the ring)"
    if c.get("sha256"):
        import hashlib
        h = hashlib.sha256(Path(p).read_bytes()).hexdigest()
        if h != c["sha256"]:
            return None, f"cited frame {c.get('frame_id')} file changed (sha256 mismatch)"
    return p, None


def frame_path(tv) -> Optional[str]:
    p = ((tv or {}).get("rgb") or {}).get("path") or (tv or {}).get("image")
    return str(p) if p and str(p).lower().endswith((".jpg", ".jpeg", ".png")) and os.path.exists(str(p)) else None


def wrap(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def sector_for(tv, bearing_deg: float) -> Optional[Dict[str, Any]]:
    """The published sector whose centre is nearest the bearing, if within half its width (30 deg sectors: 15 deg)."""
    best = None
    for s in (tv or {}).get("sectors") or []:
        try:
            d = abs(wrap(float(s["bearing_deg"]) - float(bearing_deg)))
        except Exception:
            continue
        if best is None or d < best[0]:
            best = (d, s)
    width = float((tv or {}).get("sector_width_deg") or 30.0)
    return best[1] if best and best[0] <= width / 2.0 + 1e-6 else None


def capture_pose(tv) -> Optional[List[float]]:
    pe = (tv or {}).get("pose_est")
    if isinstance(pe, dict) and pe.get("x") is not None and pe.get("y") is not None and pe.get("yaw_deg") is not None:
        return [float(pe["x"]), float(pe["y"]), float(pe["yaw_deg"])]
    pc = (tv or {}).get("pose_at_capture")
    return [float(v) for v in pc[:3]] if pc and len(pc) >= 3 else None


def sector_fields(s) -> Dict[str, Any]:
    """One sector in the team's words, from either field naming (skill layer 7e89019 or the team proposal)."""
    return {"bearing_deg": s.get("bearing_deg"), "nearest_m": s.get("nearest_return_m", s.get("nearest_m")),
            "floor_seen_to_m": s.get("floor_observed_to_m"), "advance_m": s.get("advance_m"),
            "bound": s.get("bounded_by", s.get("bound")), "seen_fraction": s.get("seen_fraction"), "points": s.get("points")}


def to_lab(tv, xy) -> Optional[List[float]]:
    """Robot-frame [x, y] (x ahead, y left) to coffee_lab with the capture pose; None without one."""
    pc = capture_pose(tv)
    if not pc or len(pc) < 3:
        return None
    c, s = math.cos(math.radians(float(pc[2]))), math.sin(math.radians(float(pc[2])))
    return [float(pc[0]) + c * float(xy[0]) - s * float(xy[1]), float(pc[1]) + s * float(xy[0]) + c * float(xy[1])]


def section(tv, key: str) -> Dict[str, Any]:
    """people / tables section of one observation: {status, why, items, ...}. The producer publishes a section dict; an older
    proposal published a bare list (treated as status ok). Absent -> status 'unknown' (never an empty list standing in for it)."""
    v = (tv or {}).get(key)
    if isinstance(v, dict):
        return v
    if isinstance(v, list):
        return {"status": "ok", "items": v}
    return {"status": "unknown", "why": f"no {key} in this observation"}


def tables_of(tv) -> List[Dict[str, Any]]:
    sec = section(tv, "tables")
    out = []
    for k, t in enumerate(sec.get("items") or [] if sec.get("status") == "ok" else []):
        out.append({**t, "ref": t.get("id") or f"seen{k + 1}"})     # 'seen<k>': unidentified table k of THIS frame (no layout hint)
    return out


def people_of(tv) -> Dict[str, Any]:
    return section(tv, "people")


def standoff(tv) -> Optional[float]:
    so = section(tv, "tables").get("place_standoff_m", (tv or {}).get("place_standoff_m"))
    return None if so is None else float(so)


def table(tv, tid: str) -> Optional[Dict[str, Any]]:
    for t in tables_of(tv):
        if tid in (t.get("ref"), t.get("id")):
            return t
    return None


def side_of(t, side: str) -> Optional[Dict[str, Any]]:
    for s in (t or {}).get("sides") or []:
        if s.get("side") == side:
            return s
    return None


def _robot_frame(t) -> bool:
    f = str((t or {}).get("frame") or "coffee_lab").lower()
    return f.startswith("base") or f == "robot"


def lab_point(tv, t, xy, lab_xy=None) -> Optional[List[float]]:
    if lab_xy is not None:
        return [float(lab_xy[0]), float(lab_xy[1])]
    if xy is None:
        return None
    return to_lab(tv, xy) if _robot_frame(t) else [float(xy[0]), float(xy[1])]


def lab_normal_deg(tv, t, side) -> Optional[float]:
    if (side or {}).get("normal_deg_lab") is not None:
        return wrap(float(side["normal_deg_lab"]))
    n = (side or {}).get("normal_deg")
    if n is None:
        return None
    if _robot_frame(t):
        pc = capture_pose(tv)
        if not pc or len(pc) < 3:
            return None
        return wrap(float(n) + float(pc[2]))
    return wrap(float(n))


def stance(tv, tid: str, side: str) -> Dict[str, Any]:
    """Where the G1 stands to place at `side` of the PERCEIVED table `tid`: the perceived edge midpoint moved out along the
    perceived outward normal by the executor-published place standoff, facing the table. Geometry only (no choice): the
    table and side are the planner's. Returns {stance: [x, y, yaw_deg]} or {error}."""
    t = table(tv, tid)
    if t is None:
        return {"error": f"{tid} is not among the tables in the top view"}
    s = side_of(t, side)
    if s is None:
        return {"error": f"side {side!r} of {tid} is not in the top view (sides seen: {[x.get('side') for x in t.get('sides') or []]})"}
    mid, nd = lab_point(tv, t, s.get("edge_mid"), s.get("edge_mid_lab")), lab_normal_deg(tv, t, s)
    so = standoff(tv)
    if mid is None or nd is None:
        return {"error": f"{tid} side {side}: edge midpoint or normal not measured (or no capture pose for a robot-frame table)"}
    if so is None:
        return {"error": "the executor published no place_standoff_m (body reach for place); no stance without it"}
    r = math.radians(nd)
    x, y = mid[0] + float(so) * math.cos(r), mid[1] + float(so) * math.sin(r)
    return {"stance": [round(x, 3), round(y, 3), round(wrap(nd + 180.0), 1)], "edge_mid": [round(v, 3) for v in mid],
            "normal_deg": round(nd, 1), "standoff_m": float(so), "table_std_m": t.get("std_m"), "source": tv.get("source")}


def text(view: Dict[str, Any], max_age_s: float, now: Optional[float] = None, obs: Optional[Dict[str, Any]] = None,
         people_obs: Optional[Dict[str, Any]] = None) -> str:
    """The top view as facts for the planner prompt (obs: the cited observation; default the latest). Lists what was measured in
    published order; ranks nothing."""
    now = time.time() if now is None else now
    tv = obs if obs is not None else (view or {}).get("view")
    if not tv:
        return (f"{SENSOR}: no view published yet (via {view.get('via') if view else None}); free space, people and tables around "
                f"you are unknown. Safety refuses advance and approach without a fresh view (older than {max_age_s:.0f} s counts as stale).")
    a, st = age_s(tv, now), status(tv, max_age_s, now)
    L = [f"{SENSOR}, measured with {tv.get('source') or 'unspecified sensors'}: frame {a:.1f} s old ({st}; Safety refuses advance and "
         f"approach on a view older than {max_age_s:.0f} s). Bearings in degrees counter-clockwise from straight ahead at capture."
         if a is not None else f"{SENSOR}: view without a time stamp (status unknown)."]
    pc = capture_pose(tv)
    if pc:
        pe = tv.get("pose_est") or {}
        L.append(f"captured at pose x {pc[0]:.2f}, y {pc[1]:.2f}, heading {pc[2]:.0f} deg"
                 + (f" (sigma {pe.get('sigma_xy_m')} m, {pe.get('sigma_yaw_deg')} deg, {pe.get('source')})" if pe else ""))
    if tv.get("frame_id") is not None:
        L.append(f"frame_id {tv.get('frame_id')}" + (f", sim time {tv.get('t_sim')}" if tv.get("t_sim") is not None else "")
                 + "; status " + str(tv.get("status") or "unstated") + (f" ({tv.get('why')})" if tv.get("why") else ""))
    secs = tv.get("sectors") or []
    if secs:
        L.append("free space per 30 deg sector, robot base frame (bearing: nearest return, floor observed out to, what bounds it, "
                 "points; plus advance admitted / seen fraction where published):")
        for s in secs:
            f = sector_fields(s)
            extra = (f", advance admits {f['advance_m']} m" if f["advance_m"] is not None else "") + \
                    (f", seen {f['seen_fraction']}" if f["seen_fraction"] is not None else "")
            L.append(f"  {float(f['bearing_deg'] or 0):+5.0f}: nearest {f['nearest_m'] if f['nearest_m'] is not None else 'no return'} m, "
                     f"floor seen to {f['floor_seen_to_m'] if f['floor_seen_to_m'] is not None else 'unknown'} m, bound {f['bound'] or 'unknown'}, "
                     f"{f['points'] if f['points'] is not None else '?'} points" + extra)
    else:
        L.append("free space per sector: " + ("not available (" + str(tv.get("why") or tv.get("status")) + ")" if tv.get("status") not in (None, "ok") else "not published"))
    ptv = people_obs if people_obs is not None else tv
    pp = people_of(ptv)
    if pp.get("status") == "ok":
        items = pp.get("items") or []
        pa = people_age_s(ptv, now)
        src = ("same frame" if ptv is tv or ptv.get("frame_id") == tv.get("frame_id") else
               f"frame {ptv.get('frame_id')}, people captured {pa:.1f} s ago" if pa is not None else f"frame {ptv.get('frame_id')}")
        L.append(f"people ({src}): " + ("; ".join(f"bearing {float(p.get('bearing_deg') or 0):+.0f}, range {p.get('range_m')} m, nearest point "
                                                       f"{p.get('nearest_point_m')} m, +- {p.get('std_m')}" for p in items) if items else "none seen"))
    else:
        L.append(f"people: {pp.get('status')} ({pp.get('why') or 'no reason given'}); unknown")
    ts = section(tv, "tables")
    if ts.get("status") == "ok":
        tabs = tables_of(tv)
        L.append("tables seen in this frame (ref: layout hint id or seen<k>; sides near/left/far/right as seen from you: free true/false/"
                 "unknown, clearance in front, seen fraction):" if tabs else "tables seen in this frame: none")
        for t in tabs:
            c = lab_point(tv, t, t.get("centre"), t.get("centre_lab"))
            sides = "; ".join(f"{s.get('side')}: free {s.get('free')}, clear {s.get('clear_m')} m"
                              + (" or more" if s.get("clear_m_is_lower_bound") else "") + f", seen {s.get('seen_fraction')}"
                              for s in t.get("sides") or []) or "sides not measured"
            L.append(f"  {t['ref']} centre {[round(v, 2) for v in c] if c else 'unknown'} (+- {t.get('std_m')} m)"
                     + (" [clipped by the view]" if t.get("clipped_by_view") else "") + f": {sides}")
        if standoff(tv) is not None:
            L.append(f"place standoff (body reach, from the executor): {standoff(tv)} m from a table edge")
    else:
        L.append(f"tables: {ts.get('status')} ({ts.get('why') or 'no reason given'}); unknown")
    lm = (view or {}).get("loaded_motion")
    L.append("loaded motion: " + (f"certified {bool(lm.get('certified'))} ({lm.get('reason')})" if isinstance(lm, dict) else "not published (treated as not certified)"))
    pe = (view or {}).get("pose_estimate") or (tv.get("pose_est") if tv else None)
    L.append("own pose sigma: " + (f"{pe.get('sigma_xy_m')} m" if isinstance(pe, dict) and pe.get("sigma_xy_m") is not None else "not published"))
    return "\n".join(L)


CAMERA_STEPS = ("look_around", "advance", "approach")


def people_age_s(tv, now: Optional[float] = None) -> Optional[float]:
    """Age of a frame's PEOPLE measurement, on the people's own capture time (E7 capture_t_wall), else the frame's capture time."""
    if not tv:
        return None
    t = people_of(tv).get("capture_t_wall")
    if t is None:
        t = tv.get("t_capture") if tv.get("t_capture") is not None else tv.get("t_wall")
    try:
        a = (time.time() if now is None else now) - float(t)
    except Exception:
        return None
    return a if math.isfinite(a) else None


def people_usable(tv, limits, now: Optional[float] = None) -> Optional[str]:
    """Reason the frame's PEOPLE cannot be used, or None. People are judged on their own capture time (E7: the executor
    publishes a perceived frame older than 0.5 s with status 'stale' and its sectors withheld; the people stay, consumer-judged,
    <= perceived_max_age_s). Geometry of such a frame is never used."""
    if not tv:
        return "no perceived frame published"
    pp = people_of(tv)
    if pp.get("status") != "ok":
        return f"people of frame {tv.get('frame_id')} are {pp.get('status')}" + (f": {pp.get('why')}" if pp.get("why") else "")
    a = people_age_s(tv, now)
    if a is None:
        return f"people of frame {tv.get('frame_id')} carry no capture time"
    if a > float(limits.perceived_max_age_s):
        return f"people of frame {tv.get('frame_id')} are {a:.1f} s old (limit {limits.perceived_max_age_s} s)"
    return None


UNRESOLVED_DECLARE_KEYS = ("unresolved_rule", "unresolved_declared", "reports_unresolved")


def people_unresolved(tv, label: str) -> Optional[str]:
    """P1c (coordinator v10Review): a refusal reason when the frame's people carry person detections the producer could not
    measure (people.unresolved non-empty: no valid depth, clusters below the point minimum, residue beside the own body), or when
    a producer that declares the field omits it (fail-closed on the contract). None = nothing unresolved. Refuse-only."""
    if not tv:
        return None
    pp = people_of(tv)
    if pp.get("status") != "ok":
        return None                                         # people_usable / S19 refuse non-ok people on their own
    dec = pp.get("declares")
    declared = (any(pp.get(k) for k in UNRESOLVED_DECLARE_KEYS) or "unresolved" in str(pp.get("contract") or "")
                or (isinstance(dec, (list, tuple)) and "unresolved" in dec))       # P1c producer: people.declares lists its fields
    un = pp.get("unresolved")
    if un is None:
        return (f"{label} people frame {tv.get('frame_id')}: the producer declares people.unresolved but the field is absent"
                if declared else None)
    if not isinstance(un, list):
        return f"{label} people frame {tv.get('frame_id')}: people.unresolved is malformed ({type(un).__name__})"
    if un:
        whys = sorted({str((u or {}).get("why") or "unstated") for u in un if isinstance(u, dict)}) or ["unstated"]
        return (f"{label} people frame {tv.get('frame_id')}: {len(un)} person detection(s) not measurable ("
                + "; ".join(whys)[:200] + ")")
    return None


def newest_people(view: Dict[str, Any], limits, now: Optional[float] = None):
    """The frame whose people a decision (or the dispatch gate) uses: of the latest and the perceived frame, the one with usable
    people (status ok, people capture <= perceived_max_age_s) captured most recently. Returns (frame, why_none). Only its people
    are used; its geometry never is."""
    cands, whys = [], []
    for label, tv in (("latest", (view or {}).get("view")), ("perceived", (view or {}).get("perceived")),
                      ("stored", (view or {}).get("stored_people"))):           # T13-1: people of a stored frame SAM 3 finished
        if tv is None and label == "stored":
            continue
        w = people_usable(tv, limits, now)
        if w is None:
            cands.append((people_age_s(tv, now), tv))
        else:
            whys.append(f"{label}: {w}")
    if not cands:
        return None, "; ".join(whys)
    return min(cands, key=lambda c: c[0])[1], None


def live_frames(view: Dict[str, Any], limits):
    """The LIVE frames at dispatch: newest geometry frame passing the producer's unchanged freshness check (latest_max_age_s,
    producer bound kept), and the frame with the newest usable PEOPLE (newest_people; people only). Returns (geometry,
    people_frame, why_none)."""
    lv = (view or {}).get("view")
    wl = refusal(lv, limits.latest_max_age_s)
    pf, _ = newest_people(view, limits)
    return (lv if wl is None else None), pf, (None if wl is None else f"latest frame: {wl}")


def _min_person(tv):
    pp = people_of(tv)
    if pp.get("status") != "ok":
        return None, None, 0
    ds = []
    for q in pp.get("items") or []:
        try:
            ds.append((float(q.get("nearest_point_m", q.get("range_m"))), float(q.get("std_m") or 0.0)))
        except Exception:
            ds.append((0.0, 0.0))                       # unmeasured person counts as touching (fail-closed)
    if not ds:
        return None, None, 0
    d, s = min(ds)
    return d, s, len(ds)


def change_reasons(cited, live, live_people, step, limits, cited_people=None) -> List[str]:
    """What got WORSE between the cited frame and the live frames (only reasons to refuse; never a reason to allow)."""
    out = []
    if cited is None or live is None:
        return ["cited or live frame missing"]
    pc, pl = capture_pose(cited), capture_pose(live)
    if pc and pl:
        if math.dist(pc[:2], pl[:2]) > limits.change_pose_tol_m or abs(wrap(pl[2] - pc[2])) > limits.change_yaw_tol_deg:
            out.append(f"robot pose changed since cited frame {cited.get('frame_id')} ({math.dist(pc[:2], pl[:2]):.2f} m, "
                       f"{abs(wrap(pl[2] - pc[2])):.1f} deg)")
    else:
        out.append("capture pose missing on the cited or live frame")
    cs = {round(float(s["bearing_deg"])): sector_fields(s) for s in cited.get("sectors") or []}
    for s in live.get("sectors") or []:
        f = sector_fields(s); c = cs.get(round(float(f["bearing_deg"])))
        if c is None:
            continue
        for key, name in (("nearest_m", "nearest return"), ("floor_seen_to_m", "floor observed to")):
            a_, b_ = c[key], f[key]
            if a_ is not None and b_ is None and key == "floor_seen_to_m":
                out.append(f"sector {f['bearing_deg']:+.0f} deg: {name} now unknown (was {a_} m)")
            elif a_ is None and b_ is not None and key == "nearest_m":
                out.append(f"sector {f['bearing_deg']:+.0f} deg: new return at {b_} m")
            elif a_ is not None and b_ is not None and float(b_) < float(a_) - limits.change_range_tol_m:
                out.append(f"sector {f['bearing_deg']:+.0f} deg: {name} {b_} m, was {a_} m")
    if step.get("skill") in CAMERA_STEPS:
        # v7Review + V9-1 (coordinator v9Review): a camera motion step needs (a) the decision's cited PEOPLE (newest usable people,
        # capture <= perceived_max_age_s at decision time, cited beside the geometry frame) and (b) a live people measurement
        # (status ok, capture <= perceived_max_age_s now); it refuses on a new person or a nearest person closer by more than
        # change_range_tol_m. Ages are on people capture time. Only refuses.
        for _lab, _pf in (("decision", cited_people), ("live", live_people)):
            _w = people_unresolved(_pf, _lab)                 # P1c: unmeasurable person detections refuse
            if _w:
                out.append(_w)
        if live_people is None:
            out.append("no live people measurement (no frame with people ok within "
                       f"{limits.perceived_max_age_s} s of capture)")
        elif cited_people is None:
            out.append("the decision was made without a people measurement within "
                       f"{limits.perceived_max_age_s} s of capture")
        else:
            dc, _sc, nc = _min_person(cited_people)
            dl, _sl, nl = _min_person(live_people)
            if nl > nc:
                out.append(f"{nl - nc} more person(s) in live frame {live_people.get('frame_id')} than in the decision's people frame "
                           f"{cited_people.get('frame_id')}")
            if dl is not None and (dc is None or dl < dc - limits.change_range_tol_m):
                out.append(f"nearest person now {dl:.2f} m (decision {dc if dc is None else round(dc, 2)} m; tolerance {limits.change_range_tol_m} m)")
    if step.get("skill") == "approach":
        p = step.get("params") or {}
        tc, tl = table(cited, p.get("table")), table(live_people, p.get("table")) if live_people else None
        sc, sl_ = side_of(tc, p.get("side")), side_of(tl, p.get("side"))
        if sl_ is None:
            out.append(f"{p.get('table')} {p.get('side')} not in the live frame")
        else:
            mc = lab_point(cited, tc, (sc or {}).get("edge_mid"), (sc or {}).get("edge_mid_lab"))
            ml = lab_point(live_people, tl, sl_.get("edge_mid"), sl_.get("edge_mid_lab"))
            tol = max(float((tc or {}).get("std_m") or 0.0), float((tl or {}).get("std_m") or 0.0), limits.change_range_tol_m)
            if mc is None or ml is None or math.dist(mc, ml) > tol:
                out.append(f"{p.get('table')} {p.get('side')} edge moved ({'unknown' if mc is None or ml is None else round(math.dist(mc, ml), 3)} m > {tol} m)")
    return out


def cited_obs(ctx) -> Optional[Dict[str, Any]]:
    return (ctx.extra.get("g1_cited_frame") or {}).get("obs")


def coverage(ctx, step_spec: Dict[str, Any], frame_id, wait_s: float) -> Dict[str, Any]:
    """Ask the executor's read-only coverage evidence for ONE step the planner already chose (coverage_req/<id>.json ->
    coverage_res/<id>.json in the executor directory). Never ranks. Unknown when no executor directory is reachable or no answer
    arrives within wait_s."""
    d = (ctx.extra.get("g1_view") or {}).get("exec_dir")
    if not d or not Path(d).is_dir():
        return {"status": "unknown", "why": "no executor directory reachable from this process for a coverage request"}
    rid = f"g1team_{int(time.time() * 1000)}_{os.getpid()}"
    req = Path(d) / "coverage_req"
    req.mkdir(exist_ok=True)
    tmp = req / (rid + ".tmp")
    tmp.write_text(json.dumps({"step": step_spec, "frame_id": frame_id}), encoding="utf-8")
    tmp.replace(req / (rid + ".json"))
    res = Path(d) / "coverage_res" / (rid + ".json")
    t_end = time.time() + float(wait_s)
    while time.time() < t_end:
        if res.exists():
            try:
                return json.loads(res.read_text(encoding="utf-8"))
            except Exception:
                pass
        time.sleep(0.05)
    return {"status": "unknown", "why": f"no coverage answer within {wait_s} s (request {rid})"}


def cited_refusal(ctx, step, limits) -> Optional[str]:
    """Why the cited top-camera frame cannot support this camera step (None = usable). Shared by the prediction-check hook and
    Safety S15: missing, stale (older than limits.cited_max_age_s), mismatched frame_id, rotated out or changed on disk."""
    c = ctx.extra.get("g1_cited_frame")
    if c is None:
        return "no usable top-camera frame when the step was decided (missing or stale)"
    if step.get("frame_id") is not None and str(step.get("frame_id")) != str(c.get("frame_id")):
        return f"the step cites frame {step.get('frame_id')}, the decision was made on frame {c.get('frame_id')}"
    a = age_s(c.get("obs"))
    if a is None or a > float(limits.cited_max_age_s):
        return f"cited frame {c.get('frame_id')} is stale ({'unknown age' if a is None else f'{a:.1f} s old'}, limit {limits.cited_max_age_s} s)"
    p, why = cited_frame_file(c)
    return why if p is None else None
