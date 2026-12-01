"""Host-side bindings for cafe controllers that exist as modules but need a body object from their owner.

g1: G1CafeController (g1/cafe-controller 338a831, crossbot/robots/g1/cafe_controller.py) drives a G1Body protocol object.
The body (GR00T lower policy, arm IK, Revo2 hands, pick/place phase machines, cameras) is not extracted from tray_sim.py yet
(owner g1Executor, blocker G1-B1). This binding refuses to construct without a real body class: there is no stand-in."""
from __future__ import annotations
from .cafe_host_core import BindingError, load_factory


def g1(host, body: str = "", layout: str = None, tables=None, route_fallback: str = "off", body_kwargs: dict = None):
    if not body:
        raise BindingError("g1: no G1Body class given (?{\"body\": \"module:Class\"}); owner g1Executor (G1-B1), no stand-in allowed")
    try:
        from crossbot.robots.g1.cafe_controller import from_layout_file
    except Exception as e:
        raise BindingError(f"g1: crossbot.robots.g1.cafe_controller not importable (overlay g1/cafe-controller 338a831): {e}") from e
    body_obj = load_factory(body)(host, **(body_kwargs or {}))
    return from_layout_file(body_obj, layout, tables=tables, route_fallback=route_fallback)


def _g1_preflight(body: str = "", usd: str = None, body_kwargs: dict = None, **_):
    """Without Kit: the body must be a factory taking the host (it builds the G1 into the shared stage), the controller module
    must import, the controller or the body must declare entities() so the host can check the same tray/cup prims, and the
    body module's preflight_stage(usd) (pxr only) must accept the built cafe stage."""
    import importlib, inspect
    if not body:
        return "g1: no G1Body class named; owner g1Executor (G1-B1)"
    probs = []
    if (body_kwargs or {}).get("top_camera"):
        # SAM 3 is required for every robot team (Dhruv 2026-12-01, perceptionPolicy): with the top camera on, the G1's
        # people/table perception segments through the SAM 3 server, which refuses without its key. Checked here, value never read out.
        from crossbot.perception.sam3_client import key_available, KEY_FILE
        if not key_available():
            probs.append(f"g1 top camera on but no SAM 3 key: set SAM3_SERVER_KEY or create {KEY_FILE} (SAM 3 is required)")
    try:
        mod = importlib.import_module("crossbot.robots.g1.cafe_controller")
        f = load_factory(body)
    except Exception as e:
        return "; ".join(probs + [f"g1: {type(e).__name__}: {e}"])
    try:
        inspect.signature(f).bind(object(), **(body_kwargs or {}))
    except TypeError:
        probs.append(f"body {body} is not a host factory (signature {inspect.signature(f)}); it needs the scene its own script builds, "
                     "not the shared cafe stage (G1-B1, owner g1Executor)")
    ctl = getattr(mod, "G1CafeController", None)
    if not callable(getattr(ctl, "entities", None)) and not callable(getattr(f, "entities", None)):
        probs.append("neither G1CafeController nor the body declares entities() (same tray/cup identity cannot be checked; owner g1Executor)")
    stage_check = getattr(importlib.import_module(f.__module__), "preflight_stage", None)
    if not callable(stage_check):
        probs.append(f"body module {f.__module__} has no preflight_stage(usd); the cafe stage cannot be checked before Kit")
    elif not usd:
        probs.append("no cafe USD given to the G1 stage check")
    else:
        try:
            why = stage_check(usd)
        except Exception as e:
            why = f"{type(e).__name__}: {e}"
        if why:
            probs.append(f"cafe stage: {why} (owner g1Executor / coffee_env layout)")
    return "; ".join(probs) or None


g1.preflight = _g1_preflight
