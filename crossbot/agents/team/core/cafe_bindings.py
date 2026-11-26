"""Host-side bindings for cafe controllers that exist as modules but need a body object from their owner.

g1: G1CafeController (g1/cafe-controller 338a831, crossbot/robots/g1/cafe_controller.py) drives a G1Body protocol object.
The body (GR00T lower policy, arm IK, Revo2 hands, pick/place phase machines, cameras) is not extracted from tray_sim.py yet
(owner g1Executor, blocker G1-B1). This binding refuses to construct without a real body class: there is no stand-in."""
from __future__ import annotations
from .cafe_host_core import BindingError, load_factory


def g1(host, body: str = "", layout: str = None, tables=None, route_fallback: str = "off"):
    if not body:
        raise BindingError("g1: no G1Body class given (?{\"body\": \"module:Class\"}); owner g1Executor (G1-B1), no stand-in allowed")
    try:
        from crossbot.robots.g1.cafe_controller import from_layout_file
    except Exception as e:
        raise BindingError(f"g1: crossbot.robots.g1.cafe_controller not importable (overlay g1/cafe-controller 338a831): {e}") from e
    body_obj = load_factory(body)(host)
    return from_layout_file(body_obj, layout, tables=tables, route_fallback=route_fallback)


def _g1_preflight(body: str = "", **_):
    """Without Kit: the body class must be named and importable, and the controller module must be on the path."""
    if not body:
        return "g1: no G1Body class named; owner g1Executor (G1-B1)"
    try:
        import importlib
        importlib.import_module("crossbot.robots.g1.cafe_controller")
        load_factory(body)
    except Exception as e:
        return f"g1: {type(e).__name__}: {e}"
    return None


g1.preflight = _g1_preflight
