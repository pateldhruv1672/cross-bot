"""Compare multitable --stage probe outputs (multitable_probe.py).

invariance: python compare_probes.py invariance --reset R.json --control C1.json --repeat C2.json --out X.json
  For every table except 0: max |delta| of the per-tick state vector (arm q, arm qd, machine q, object poses) between
  the table0-reset run and a no-reset control, before and after the reset tick, next to the floor between two
  no-reset runs. PASS (untouched tables unaffected) = post-reset deltas of every untouched table <= the floor
  (both 0.0 if CPU PhysX is deterministic run to run).
render: python compare_probes.py render --a A1.json A2.json --b B1.json B2.json --out X.json
  Per (frame, rig, stream) sha256 equality across configs, next to the same-config repeat floor."""
import argparse, json
from pathlib import Path
import numpy as np


def load(js):
    info = json.loads(Path(js).read_text()); arr = np.load(str(js)[: -len(".json")] + ".npz"); return info, arr


def quat_fix(d, a_, c_, n_obj):
    """Orientation deltas sign-invariant (q and -q are the same rotation): the last 7*n_obj columns are object blocks
    [x y z qx qy qz qw]; replace |q - q'| by min(|q - q'|, |q + q'|) per component set."""
    d = d.copy(); n = a_.shape[1]
    for k in range(n_obj):
        s = n - 7 * (n_obj - k) + 3; qa, qc = a_[:, s:s + 4], c_[:, s:s + 4]
        alt = np.abs(qa + qc); use = alt.max(axis=1) < np.abs(qa - qc).max(axis=1)
        d[use, s:s + 4] = alt[use]
    return d


def inv(x):
    ir, ar = load(x.reset); ic, ac = load(x.control); ip, ap_ = load(x.repeat); k0 = ir["reset_info"]["tick"] if ir.get("reset_info") else None
    out = {"reset_tick": k0, "reset_job": (ir.get("reset_info") or {}).get("job"), "tables": {}, "kit_errors": [ir["kit_error_count"], ic["kit_error_count"], ip["kit_error_count"]]}
    ok = True
    for t in sorted(ar.files):
        if t.startswith("t0"):
            continue
        a_, c_, p_ = ar[t], ac[t], ap_[t]
        if a_.shape != c_.shape:
            out["tables"][t] = {"shape_mismatch": [a_.shape, c_.shape]}; ok = False; continue
        n_obj = len((ir.get("objects") or {}).get(t[1:], []))
        raw = np.abs(a_ - c_).max(axis=1)
        d = quat_fix(np.abs(a_ - c_), a_, c_, n_obj).max(axis=1); f = quat_fix(np.abs(c_ - p_), c_, p_, n_obj).max(axis=1)
        row = {"max_delta_pre_reset": float(d[:k0].max()) if k0 else None, "max_delta_post_reset": float(d[k0:].max()) if k0 else float(d.max()),
               "raw_max_delta_post_reset_quat_sign_sensitive": float(raw[k0:].max()) if k0 else float(raw.max()),
               "floor_repeat_max": float(f.max()), "first_tick_delta_gt_floor": (int(np.argmax(d > f.max())) if (d > f.max()).any() else None),
               "delta_at": {str(k): float(d[k]) for k in ((k0, k0 + 1, k0 + 10, k0 + 60, len(d) - 1) if k0 else ())}}
        row["pass"] = row["max_delta_post_reset"] <= row["floor_repeat_max"]; ok &= row["pass"]; out["tables"][t] = row
    out["new_objects_valid"] = ir.get("valid_new_objects"); out["pass"] = bool(ok)
    return out


def ren(x):
    A = [json.loads(Path(p).read_text())["frame_hashes"] for p in x.a]; Bv = [json.loads(Path(p).read_text())["frame_hashes"] for p in x.b]
    def cmp(u, v):
        n = same = 0; per = {}
        for fu, fv in zip(u, v):
            for k in fu:
                if fu[k] is None or fv.get(k) is None:
                    continue
                for s, h in fu[k].items():
                    n += 1; e = h == fv[k].get(s); same += e; per.setdefault(s, [0, 0]); per[s][0] += e; per[s][1] += 1
        return {"compared": n, "identical": same, "by_stream": per}
    return {"floor_a": cmp(A[0], A[1]) if len(A) > 1 else None, "floor_b": cmp(Bv[0], Bv[1]) if len(Bv) > 1 else None,
            "cross": [cmp(u, v) for u in A for v in Bv]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s1 = sp.add_parser("invariance"); s1.add_argument("--reset", required=True); s1.add_argument("--control", required=True); s1.add_argument("--repeat", required=True); s1.add_argument("--out", required=True)
    s2 = sp.add_parser("render"); s2.add_argument("--a", nargs="+", required=True); s2.add_argument("--b", nargs="+", required=True); s2.add_argument("--out", required=True)
    x = ap.parse_args(); r = inv(x) if x.cmd == "invariance" else ren(x)
    Path(x.out).write_text(json.dumps(r, indent=1)); print(json.dumps(r)[:3000])
