"""Robot resume: a versioned, validated, declarative description of one robot (schema crossbot.robot_resume/v1).

A new robot joins Cross-Bot by adding configs/robots/resumes/<id>.yaml. Nothing else is written: capability checks,
allocation, the planner prompts (crossbot/robots/manifests.py is generated from resumes) and the body graphs read it.
Validation has two layers:
  1. structure (pydantic): types, units, required sections, enums, ids;
  2. semantics against the skill catalog (validate_resume): every offered skill exists and the body has the hardware
     the skill requires (an arm-less robot cannot offer pick).
Errors are collected into ResumeError with one line per problem, so a rejected resume says exactly what to fix.
"""
from __future__ import annotations
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

REPO = Path(__file__).resolve().parents[2]
RESUME_DIR = REPO / "configs" / "robots" / "resumes"
SCHEMA = "crossbot.robot_resume/v1"
ID_RE = r"^[a-z][a-z0-9_]{1,40}$"
Status = Literal["official", "datasheet", "measured_sim", "measured_hw", "estimate", "unknown"]
SENSOR_KINDS = ("lidar", "lidar_imu", "rgb_camera", "rgbd_camera", "imu", "foot_force", "force_torque", "joint_state", "microphone")
_KIND_ALIAS = {"camera": "rgb_camera"}


class ResumeError(ValueError):
    def __init__(self, source: str, errors: List[str]):
        self.source, self.errors = source, errors
        super().__init__(f"invalid robot resume {source}:\n" + "\n".join("  - " + e for e in errors))


class _M(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Identity(_M):
    id: str = Field(pattern=ID_RE)
    name: str
    manufacturer: str
    model: str
    resume_version: str = Field(pattern=r"^\d+\.\d+(\.\d+)?$")
    description: str                         # one line, used verbatim in planner prompts ("a <maker> <model> quadruped")


class Kinematics(_M):
    format: Literal["urdf", "usd", "mjcf"]
    path: str                                # repo-relative or absolute path / package URI
    url: Optional[str] = None
    root_link: Optional[str] = None
    notes: str = ""


class Base(_M):
    type: Literal["legged", "wheeled", "tracked", "fixed"]
    footprint_m: Optional[Tuple[float, float]] = None
    mass_kg: Optional[float] = Field(default=None, gt=0)
    height_m: Optional[float] = Field(default=None, gt=0)


class Locomotion(_M):
    max_speed_mps: float = Field(gt=0, le=10)          # datasheet maximum
    nav_speed_mps: float = Field(gt=0, le=10)          # speed the navigation stack is configured for (used for cost)
    max_yaw_rate_rps: float = Field(gt=0, le=20)
    max_step_height_m: float = Field(ge=0, le=1)
    stairs: bool = False
    controller: str                                    # policy registry key of the locomotion/navigation stack
    status: Status = "estimate"


class Topic(_M):
    name: str
    type: str
    frame_id: Optional[str] = None
    rate_hz: Optional[float] = None


class Sensor(_M):
    id: str
    kind: str
    model: str
    parent_frame: Optional[str] = None
    frame: Optional[str] = None
    topics: List[Topic] = Field(default_factory=list)
    rate_hz: Optional[float] = None
    fov_deg: Optional[Tuple[float, float]] = None
    perception_range_m: Optional[float] = Field(default=None, gt=0)   # range at which it can READ status/identify objects
    status: Status = "unknown"

    @field_validator("kind")
    @classmethod
    def _kind(cls, v):
        v = _KIND_ALIAS.get(v, v)
        if v not in SENSOR_KINDS:
            raise ValueError(f"unknown sensor kind {v!r}; allowed {SENSOR_KINDS}")
        return v


class SensorsInclude(_M):
    include: str                                       # configs/robots/<robot>_sensors.yaml (sensors workstream file)
    perception_range_m: Dict[str, float] = Field(default_factory=dict)


class EndEffector(_M):
    type: Literal["parallel_gripper", "dexterous_hand", "suction", "none"]
    model: str = "none"
    dof: int = Field(default=0, ge=0)
    max_open_m: float = Field(default=0.0, ge=0, le=1)
    interface: Optional[str] = None                    # python class driving the hand/gripper


class Arm(_M):
    id: str
    dof: int = Field(ge=1, le=12)
    reach_m: float = Field(gt=0, le=3)
    payload_kg: float = Field(ge=0, le=100)
    mount_xyz: Tuple[float, float, float] = (0.0, 0.0, 0.0)   # arm base in the robot root frame (m)
    z_range_m: Optional[Tuple[float, float]] = None           # world heights the hand can work at (mobile bases)
    end_effector: EndEffector
    status: Status = "estimate"


class Manipulation(_M):
    arms: List[Arm]
    bimanual_payload_kg: Optional[float] = Field(default=None, ge=0)
    fine_manipulation: bool = False                    # sub-cm insertion / latch handling demonstrated or expected
    door_force_n: Dict[Literal["push", "pull"], float] = Field(default_factory=dict)
    status: Status = "estimate"


class SkillOffer(_M):
    name: str
    policy: Optional[str] = None                       # policy registry key; None = must be bound by the env registry
    notes: str = ""


class Safety(_M):
    max_tcp_speed_mps: Optional[float] = Field(default=None, gt=0)
    max_base_speed_mps: Optional[float] = Field(default=None, gt=0)
    human_stop_distance_m: float = Field(ge=0)
    force_limit_n: Optional[float] = Field(default=None, gt=0)
    estop: str
    notes: str = ""


class Interfaces(_M):
    hal_backend: str                                   # sim / real backends (crossbot.hal, robot body modules)
    body_module: Optional[str] = None
    ros: Dict[str, Any] = Field(default_factory=dict)
    sdk: Optional[str] = None


class Compute(_M):
    onboard: str = "unknown"
    endpoints: Dict[str, str] = Field(default_factory=dict)
    network: str = "unknown"


class Provenance(_M):
    sources: List[str] = Field(default_factory=list)
    verified: bool = False
    notes: str = ""


class RobotResume(_M):
    schema_: Literal["crossbot.robot_resume/v1"] = Field(alias="schema")
    identity: Identity
    embodiment_class: Literal["quadruped", "humanoid", "fixed_manipulator", "mobile_manipulator", "wheeled_base", "aerial"]
    kinematics: Kinematics
    base: Base
    locomotion: Optional[Locomotion] = None
    sensors: List[Sensor]
    manipulation: Optional[Manipulation] = None
    skills: List[SkillOffer]
    safety: Safety
    interfaces: Interfaces
    compute: Compute = Field(default_factory=Compute)
    provenance: Provenance = Field(default_factory=Provenance)
    source: Optional[str] = None

    @model_validator(mode="after")
    def _consistent(self):
        errs = []
        if self.base.type == "fixed" and self.locomotion is not None:
            errs.append("a fixed base must not declare locomotion")
        if self.base.type != "fixed" and self.locomotion is None:
            errs.append(f"base type {self.base.type} needs a locomotion section")
        if self.embodiment_class in ("fixed_manipulator", "mobile_manipulator") and not (self.manipulation and self.manipulation.arms):
            errs.append(f"embodiment_class {self.embodiment_class} needs at least one arm")
        ids = [s.id for s in self.sensors]
        if len(ids) != len(set(ids)):
            errs.append(f"duplicate sensor ids {sorted({i for i in ids if ids.count(i) > 1})}")
        names = [s.name for s in self.skills]
        if len(names) != len(set(names)):
            errs.append(f"duplicate skills {sorted({n for n in names if names.count(n) > 1})}")
        if not self.sensors:
            errs.append("a resume needs at least one sensor")
        if errs:
            raise ValueError("; ".join(errs))
        return self

    # ---- convenience used by capability checks, allocation and manifests ----
    @property
    def id(self) -> str:
        return self.identity.id

    @property
    def mobile(self) -> bool:
        return self.base.type != "fixed"

    @property
    def arms(self) -> List[Arm]:
        return list(self.manipulation.arms) if self.manipulation else []

    def hands(self) -> List[Arm]:
        return [a for a in self.arms if a.end_effector.type != "none"]

    def skill(self, name: str) -> Optional[SkillOffer]:
        return next((s for s in self.skills if s.name == name), None)

    def payload(self, grippers: int = 1) -> float:
        hands = self.hands()
        if not hands:
            return 0.0
        if grippers >= 2:
            if len(hands) < 2:
                return 0.0
            return float(self.manipulation.bimanual_payload_kg if self.manipulation.bimanual_payload_kg is not None
                         else sum(sorted(a.payload_kg for a in hands)[-2:]))
        return max(a.payload_kg for a in hands)

    def sensor_kinds(self) -> List[str]:
        return sorted({s.kind for s in self.sensors})

    def perception_range(self) -> float:
        r = [s.perception_range_m for s in self.sensors if s.kind in ("rgb_camera", "rgbd_camera") and s.perception_range_m]
        return max(r) if r else (3.0 if any(s.kind in ("rgb_camera", "rgbd_camera") for s in self.sensors) else 0.0)


def _expand_sensors(raw: Dict[str, Any], base_dir: Path) -> None:
    """sensors: {include: configs/robots/<robot>_sensors.yaml} -> list of Sensor dicts (reuses the sensors workstream)."""
    s = raw.get("sensors")
    if not isinstance(s, dict):
        return
    inc = SensorsInclude.model_validate(s)
    p = Path(inc.include)
    p = p if p.is_absolute() else REPO / p
    spec = yaml.safe_load(open(p))
    out = []
    for sid, d in (spec.get("sensors") or {}).items():
        mount = d.get("mount") or {}
        sp = d.get("spec") or {}
        fov = sp.get("color_fov_deg") or sp.get("depth_fov_deg")
        if fov is None and sp.get("horizontal_fov_deg") is not None:
            v = sp.get("vertical_fov_deg")
            fov = [sp["horizontal_fov_deg"], (v[1] - v[0]) if isinstance(v, list) else (v or 0)]
        topics = [{"name": t["name"], "type": t["type"], "frame_id": t.get("frame_id"), "rate_hz": t.get("rate_hz")} for t in d.get("topics", [])]
        rate = next((t["rate_hz"] for t in topics if t.get("rate_hz")), None) or sp.get("frame_rate_hz") or sp.get("rate_hz")
        status = mount.get("status", "unknown")
        out.append({"id": sid, "kind": d["kind"], "model": d.get("model", sid), "parent_frame": mount.get("parent_link"),
                    "frame": mount.get("child_link"), "topics": topics, "rate_hz": rate, "fov_deg": fov,
                    "perception_range_m": inc.perception_range_m.get(sid),
                    "status": {"official": "official", "official_example": "official", "estimate": "estimate"}.get(status, "unknown")})
    raw["sensors"] = out
    raw.setdefault("provenance", {}).setdefault("sources", []).append(str(p.relative_to(REPO)) if str(p).startswith(str(REPO)) else str(p))


def _fmt(e: ValidationError) -> List[str]:
    return [f"{'.'.join(str(x) for x in err['loc']) or '(root)'}: {err['msg']}" for err in e.errors()]


def parse_resume(raw: Dict[str, Any], source: str = "<dict>", catalog=None) -> RobotResume:
    """Structure + semantic validation. Raises ResumeError listing every problem."""
    raw = dict(raw or {})
    if raw.get("schema") != SCHEMA:
        raise ResumeError(source, [f"schema: expected {SCHEMA!r}, got {raw.get('schema')!r}"])
    try:
        _expand_sensors(raw, REPO)
    except (OSError, ValidationError, KeyError, TypeError) as e:
        raise ResumeError(source, [f"sensors.include: {e}"])
    raw["source"] = source
    try:
        r = RobotResume.model_validate(raw)
    except ValidationError as e:
        raise ResumeError(source, _fmt(e))
    errs = validate_resume(r, catalog)
    if errs:
        raise ResumeError(source, errs)
    return r


def validate_resume(r: RobotResume, catalog=None) -> List[str]:
    """Semantic checks against the skill catalog: offered skills exist and the hardware supports them."""
    from ..skills.catalog import load_catalog
    from .capability import hardware_gaps
    cat = catalog or load_catalog()
    errs = []
    for s in r.skills:
        canon = cat.canonical(s.name)
        if canon is None:
            errs.append(f"skills.{s.name}: unknown skill (not in the skill catalog configs/skills/catalog.yaml)")
            continue
        if canon != s.name:
            errs.append(f"skills.{s.name}: use the canonical name {canon!r} (aliases are for planner compatibility only)")
        gaps = hardware_gaps(r, cat.skills[canon])
        if gaps:
            errs.append(f"skills.{s.name}: offered but the body cannot do it: " + "; ".join(gaps))
    if r.locomotion is not None and not r.locomotion.controller:
        errs.append("locomotion.controller: policy registry key required")
    return errs


def load_resume(path: str, catalog=None) -> RobotResume:
    p = Path(path)
    p = p if p.is_absolute() else REPO / p
    try:
        raw = yaml.safe_load(open(p))
    except yaml.YAMLError as e:
        raise ResumeError(str(p), [f"YAML: {e}"])
    src = str(p.relative_to(REPO)) if str(p).startswith(str(REPO)) else str(p)
    r = parse_resume(raw, src, catalog)
    if p.stem != r.identity.id:
        raise ResumeError(src, [f"identity.id {r.identity.id!r} must match the file name {p.stem!r}"])
    return r


@lru_cache(maxsize=4)
def _all(d: str) -> Dict[str, RobotResume]:
    return {p.stem: load_resume(str(p)) for p in sorted(Path(d).glob("*.yaml"))}


def load_resumes(directory: Optional[str] = None, extra: Optional[List[str]] = None) -> Dict[str, RobotResume]:
    out = dict(_all(str(directory or RESUME_DIR)))
    for e in extra or []:
        r = load_resume(e)
        out[r.id] = r
    return out
