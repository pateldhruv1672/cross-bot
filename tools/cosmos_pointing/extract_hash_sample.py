"""
Stream a RoboPoint image archive (its .tar.gz.part_NN files are consecutive pieces of ONE gzip stream) and extract a
deterministic, seed-fixed sample of members WITHOUT unpacking the whole archive. A member is kept iff
sha256(f"{SEED}:{name}") / 2**256 < rate, so the sample is reproducible and independent of read order. If only a prefix
of the parts is present (disk budget), extraction stops cleanly at the end of the available bytes; the sample then
covers that prefix only, which is recorded in the output listing.
Usage: extract_hash_sample.py <out_dir> <rate> <part> [<part> ...]
"""
import sys, tarfile, hashlib, json, time, os
from pathlib import Path
SEED = 20261125


class Chain:
    def __init__(self, paths): self.paths, self.i, self.fh, self.n = list(paths), 0, open(paths[0], "rb"), 0
    def read(self, n=-1):
        b = self.fh.read(n)
        while (n < 0 or len(b) < n) and self.i + 1 < len(self.paths):
            self.fh.close(); self.i += 1; self.fh = open(self.paths[self.i], "rb")
            b += self.fh.read(-1 if n < 0 else n - len(b))
        self.n += len(b); return b
    def close(self): self.fh.close()


def keep(name, rate):
    return int(hashlib.sha256(f"{SEED}:{name}".encode()).hexdigest(), 16) / 2 ** 256 < rate


def main():
    out, rate, parts = Path(sys.argv[1]), float(sys.argv[2]), sys.argv[3:]
    out.mkdir(parents=True, exist_ok=True)
    ch = Chain(parts); kept, seen, t0, complete = [], 0, time.time(), True
    try:
        with tarfile.open(fileobj=ch, mode="r|gz") as tf:
            for m in tf:
                if not m.isfile(): continue
                seen += 1
                if keep(m.name, rate):
                    f = tf.extractfile(m); dst = out / m.name; dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.write_bytes(f.read()); kept.append(m.name)
                if seen % 20000 == 0:
                    print(f"seen {seen} kept {len(kept)} read {ch.n/1e9:.1f} GB {ch.n/1e6/(time.time()-t0):.0f} MB/s", flush=True)
    except (EOFError, tarfile.ReadError, OSError) as e:
        complete = False; print("stream ended early (prefix only):", repr(e)[:150], flush=True)
    ch.close()
    rec = {"seed": SEED, "rate": rate, "parts": [os.path.basename(p) for p in parts], "complete_archive": complete,
           "members_seen": seen, "kept": sorted(kept)}
    json.dump(rec, open(out / f"extracted_{os.path.basename(parts[0]).split('.')[0]}.json", "w", encoding="utf-8"))
    print("DONE seen", seen, "kept", len(kept), "complete", complete, flush=True)


if __name__ == "__main__":
    main()
