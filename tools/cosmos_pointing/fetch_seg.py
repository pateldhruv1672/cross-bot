"""Parallel segmented HF downloader: each 512 MB segment is a fresh Range request (long single connections were
throttled to ~2 MB/s on this link). Resumable: finished segments are recorded in <file>.segs. Usage:
fetch.py <repo> <dataset|model> <dest> <glob,glob>"""
import os, sys, time, fnmatch, json, threading, requests
from concurrent.futures import ThreadPoolExecutor
from huggingface_hub import HfApi, get_token
repo, rtype, dest = sys.argv[1], sys.argv[2], sys.argv[3]
patterns = sys.argv[4].split(",") if len(sys.argv) > 4 else None
SEG = 512 << 20; WORKERS = 6
tok = get_token(); H = {"Authorization": f"Bearer {tok}"}
files = HfApi(token=tok).list_repo_files(repo, repo_type=rtype)
if patterns: files = [f for f in files if any(fnmatch.fnmatch(f, p) for p in patterns)]
files.sort(key=lambda f: (0 if "text_vqa" in f else 1, f))
base = f"https://huggingface.co/{'datasets/' if rtype=='dataset' else ''}{repo}/resolve/main/"
def cdn(f):
    r = requests.get(base + f, headers=H, allow_redirects=False, stream=True, timeout=30); r.close()
    return r.headers.get("location") or base + f


def auth_for(u):
    # Signed CDN URLs must not carry the token; direct huggingface.co URLs (small, non-LFS files) need it.
    return H if u.startswith("https://huggingface.co/") else {}
for f in files:
    out = os.path.join(dest, f); os.makedirs(os.path.dirname(out), exist_ok=True)
    if os.path.exists(out + ".done"): print("skip", f, flush=True); continue
    url = cdn(f); total = int(requests.head(url, headers=auth_for(url), timeout=30, allow_redirects=True).headers["content-length"])
    if not os.path.exists(out) or os.path.getsize(out) != total:
        with open(out, "ab") as fh: fh.truncate(total)
    segf = out + ".segs"; done = set(json.load(open(segf))) if os.path.exists(segf) else set()
    lock = threading.Lock(); t0 = time.time(); got = [0]
    def work(i):
        s, e = i * SEG, min(total, (i + 1) * SEG) - 1
        for attempt in range(20):
            try:
                u = cdn(f)
                with requests.get(u, headers={**auth_for(u), "Range": f"bytes={s}-{e}"}, stream=True, timeout=(20, 60)) as r:
                    assert r.status_code == 206, r.status_code
                    buf = bytearray()
                    for c in r.iter_content(4 << 20): buf += c
                assert len(buf) == e - s + 1, (len(buf), e - s + 1)
                with open(out, "r+b") as fh: fh.seek(s); fh.write(buf)
                with lock:
                    done.add(i); got[0] += len(buf); json.dump(sorted(done), open(segf, "w"))
                return
            except Exception as ex:
                print("retry seg", i, repr(ex)[:120], flush=True); time.sleep(3)
        raise RuntimeError(f"segment {i} failed")
    todo = [i for i in range((total + SEG - 1) // SEG) if i not in done]
    with ThreadPoolExecutor(WORKERS) as ex:
        for k, _ in enumerate(ex.map(work, todo)):
            if k % 4 == 3: print(f, f"{len(done)}/{(total+SEG-1)//SEG} segs", f"{got[0]/1e6/(time.time()-t0):.0f} MB/s", flush=True)
    open(out + ".done", "w").write(str(total)); os.remove(segf); print("done", f, total, flush=True)
print("ALL DONE", flush=True)
