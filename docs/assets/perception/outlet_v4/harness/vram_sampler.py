"""VRAM sampler: append time, used, free (MB) every PERIOD s while the capture process is alive."""
import subprocess, sys, time, datetime
pid, out, period = int(sys.argv[1]), sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 5.0
def alive(p):
    return str(p) in subprocess.run(["tasklist", "/FI", f"PID eq {p}", "/FO", "CSV", "/NH"], capture_output=True, text=True).stdout
with open(out, "a") as f:
    f.write("utc,used_mb,free_mb\n")
    while alive(pid):
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
        f.write(datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ") + "," + q.replace(" ", "") + "\n"); f.flush()
        time.sleep(period)
