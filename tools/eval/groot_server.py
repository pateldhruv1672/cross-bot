"""GR00T N1.7 policy server for the Isaac rollout client: same protocol as tools/eval/policy_server.py, so
tools/eval/policy_client.py and the North Star harness (tools/eval/northstar/harness.py, card groot.s1) are unchanged.

    python tools/eval/groot_server.py --checkpoint <run>/checkpoint-3000 --port 18800 \
        --train-meta tools/groot/data/train_meta --execution-horizon 8

Runs in the GR00T environment (Isaac-GR00T 708617f venv on the DGX Spark, with scripts/activate_spark.sh). The
observation/action contract lives in tools/groot/adapter_core.py. Only skill 1 (cup to spout) is served; other skills
answer with an error so a misconfigured chain stops instead of running an untrained skill.
Several clients (one per Isaac table) may connect at once: each connection has its own action queue and held right arm;
the single loaded model is shared under a lock. Each skill start reseeds torch with --seed + start number.
At load the server compares the checkpoint's normalisation statistics with the committed training statistics
(tools/groot/data/train_meta) and refuses to serve when they differ, unless --allow-stats-mismatch is given.
Protocol (multiprocessing.connection, localhost, authkey file):
  {"op": "hello"} -> {"ok", "name", "skills", "fake"}
  {"op": "start", "skill": k, "task": str} -> resets the action queue
  {"op": "act", "images": {dataset_key: [bytes, [H, W, 3]]}, "state": [16]} -> {"action": [16], "ms", "chunk"}
"""
import argparse, json, os, sys, threading, time
from multiprocessing.connection import Listener
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "groot"))
import adapter_core as AC


def stats_check(ckpt, train_meta, tol=1e-5):
    """Compare checkpoint statistics (per group) with the committed dataset statistics sliced by modality.json."""
    ck = None
    for p in (Path(ckpt) / "statistics.json", Path(ckpt) / "processor" / "statistics.json", Path(ckpt) / "experiment_cfg" / "dataset_statistics.json"):
        if p.exists():
            ck = json.loads(p.read_text()); src = str(p); break
    if ck is None:
        return {"ok": False, "why": "no statistics file in checkpoint"}
    ck = ck.get("new_embodiment", ck)
    tm = Path(train_meta); st = json.loads((tm / "stats.json").read_text()); rel = json.loads((tm / "relative_stats.json").read_text())
    mod = json.loads((tm / "modality.json").read_text()); bad = []; n = 0
    def cmp(a, b, where):
        nonlocal n
        a = np.asarray(a, float); b = np.asarray(b, float); n += 1
        if a.shape != b.shape or not np.allclose(a, b, rtol=tol, atol=tol):
            bad.append(where)
    for modality, col in (("state", "observation.state"), ("action", "action")):
        for g, sl in mod[modality].items():
            if g in ck.get(modality, {}):
                for k in ("min", "max", "q01", "q99", "mean", "std"):
                    if k in ck[modality][g] and k in st[col]:
                        cmp(ck[modality][g][k], st[col][k][sl["start"]:sl["end"]], f"{modality}.{g}.{k}")
    for g, v in ck.get("relative_action", {}).items():
        for k in ("min", "max", "q01", "q99", "mean", "std"):
            if k in v and g in rel:
                cmp(v[k], rel[g][k], f"relative_action.{g}.{k}")
    return {"ok": n > 0 and not bad, "compared": n, "mismatch": bad, "file": src}


class FakePolicy:
    """Protocol/concurrency tests without a model: holds the observed left arm and gripper (absolute)."""
    modality_configs = None

    def get_action(self, obs):
        la = obs["state"]["left_arm"][:, -1:, :].repeat(AC.HORIZON, 1)
        lg = obs["state"]["left_gripper"][:, -1:, :].repeat(AC.HORIZON, 1)
        return {"left_arm": la, "left_gripper": lg}, {}

    def reset(self):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=""); ap.add_argument("--port", type=int, default=18800)
    ap.add_argument("--authkey-file", default=os.path.expanduser("~/Dhruv/sim-eval/policy_server.key"))
    ap.add_argument("--train-meta", default=str(ROOT / "tools/groot/data/train_meta"))
    ap.add_argument("--execution-horizon", type=int, default=8); ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=0, help="torch seed; each skill start reseeds with seed + start number")
    ap.add_argument("--allow-stats-mismatch", action="store_true"); ap.add_argument("--name", default="groot_n17_c2s")
    ap.add_argument("--fake-policy", action="store_true", help="test mode: no model, holds the observed left arm (protocol checks only)")
    a = ap.parse_args()
    if a.fake_policy:
        pol, torch = FakePolicy(), None
        print(json.dumps({"mode": "FAKE POLICY (protocol test, not a model)"}), flush=True)
    else:
        sc = stats_check(a.checkpoint, a.train_meta); print(json.dumps({"stats_check": sc}), flush=True)
        if not sc["ok"] and not a.allow_stats_mismatch:
            raise SystemExit("checkpoint statistics differ from the committed training statistics; not serving")
        import torch
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        torch.manual_seed(a.seed)
        pol = Gr00tPolicy("NEW_EMBODIMENT", a.checkpoint, device=a.device, strict=True)
        mc = pol.modality_configs
        assert tuple(mc["video"].modality_keys) == AC.CAMS, mc["video"].modality_keys
        assert tuple(mc["state"].modality_keys) == tuple(AC.STATE_GROUPS), mc["state"].modality_keys
        assert tuple(mc["action"].modality_keys) == tuple(AC.ACTION_GROUPS), mc["action"].modality_keys
        assert len(mc["action"].delta_indices) == AC.HORIZON and tuple(mc["language"].modality_keys) == (AC.LANG_KEY,)
    key = open(a.authkey_file, "rb").read().strip()
    model_lock = threading.Lock(); counters = {"starts": 0, "conn": 0}

    def serve(conn, cid):
        """One client (one Isaac table): its own action queue; the model is shared under a lock."""
        Q = AC.ChunkQueue(a.execution_horizon); cur = {"k": None, "task": None, "imgs": None}

        def infer(s):
            with model_lock:
                act, _ = pol.get_action(AC.to_groot_obs(cur["imgs"], s, cur["task"]))
            return act

        try:
            while True:
                m = conn.recv(); op = m.get("op")
                if op == "hello":
                    conn.send({"ok": True, "name": a.name, "skills": ["1"], "fake": bool(a.fake_policy)})
                elif op == "start":
                    if int(m["skill"]) != 1:
                        conn.send({"error": f"{a.name} serves skill 1 only, got {m['skill']}"}); continue
                    if m["task"] != AC.TASK:
                        print(json.dumps({"warning": "task string differs from training", "task": m["task"], "conn": cid}), flush=True)
                    with model_lock:
                        counters["starts"] += 1; seed = a.seed + counters["starts"]
                        if torch is not None:
                            torch.manual_seed(seed)
                        pol.reset()
                    Q.reset(); cur.update(k=1, task=m["task"])
                    print(json.dumps({"start": counters["starts"], "conn": cid, "seed": seed}), flush=True); conn.send({"ok": True})
                elif op == "act":
                    if cur["k"] != 1:
                        conn.send({"error": "act before start"}); continue
                    t0 = time.perf_counter(); cur["imgs"] = AC.decode_images(m["images"])
                    cmd = Q.next(m["state"], infer)
                    conn.send({"action": [float(x) for x in cmd], "ms": round((time.perf_counter() - t0) * 1e3, 1), "chunk": Q.chunks})
                elif op == "bye":
                    conn.send({"ok": True}); break
                else:
                    conn.send({"error": f"unknown op {op}"})
        except EOFError:
            pass
        except Exception as e:                       # report to the client instead of dying silently
            try:
                conn.send({"error": f"{type(e).__name__}: {e}"})
            except Exception:
                pass
            print(json.dumps({"conn": cid, "exception": repr(e)}), flush=True)
        finally:
            conn.close()

    with Listener(("127.0.0.1", a.port), authkey=key) as L:
        print("POLICY_SERVER_LISTENING", a.port, json.dumps({"checkpoint": a.checkpoint, "execution_horizon": a.execution_horizon, "seed": a.seed, "concurrent_clients": True}), flush=True)
        while True:
            conn = L.accept(); counters["conn"] += 1
            threading.Thread(target=serve, args=(conn, counters["conn"]), daemon=True).start()


if __name__ == "__main__":
    main()
