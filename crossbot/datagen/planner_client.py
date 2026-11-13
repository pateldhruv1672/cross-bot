"""Client for crossbot.datagen.curobo_service (stdlib only, importable from Isaac Sim's Python)."""
from multiprocessing.connection import Client
AUTH = b"crossbot-datagen"


class Planner:
    def __init__(self, port: int = 18733, host: str = "127.0.0.1"):
        self.c = Client((host, port), authkey=AUTH)

    def call(self, op, **kw):
        self.c.send({"op": op, **kw}); out = self.c.recv()
        return out["result"] if set(out) <= {"result", "_s"} and "result" in out else out

    def __getattr__(self, op):
        return lambda **kw: self.call(op, **kw)
