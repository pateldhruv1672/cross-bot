"""Train the FAST action tokenizer (BPE over DCT coefficients) for the auxiliary FAST loss on OUR training chunks,
exactly as RLC scripts/train_fast_tokenizer.py does: delta chunks (arm joints minus anchor state, grippers absolute),
clipped to the global action q01/q99 from norm_stats.json and mapped to [-1, 1], DCT scale 10, vocab 1024, all 16 of
our action dims encoded. Saves to <assets>/<asset_id>/fast_tokenizer (+ metadata.json with compression stats) and
prints the token-count percentiles used to set max_fast_tokens (PI05_FAST_TOKENS).
    python tools/pi05/train_fast_tokenizer.py   (same PI05_* environment as train.py; norm stats must exist)"""
import json, os, runpy, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crossbot_pi05 import DELTA_MASK, default_rlc_root, install_rlc
install_rlc()
from crossbot_pi05.config import ASSET_ID, make_config  # noqa: E402
from crossbot_pi05.data import EpisodeCache, delta_chunks  # noqa: E402
from b1k.shared import normalize as _normalize  # noqa: E402

cfg = make_config()
out = cfg.assets_dirs / ASSET_ID
stats = _normalize.load(out)["actions"]
sp = json.load(open(cfg.data.split_file))
ch = delta_chunks(EpisodeCache(cfg.data.cache_root, "train", sp["train_all"]), DELTA_MASK)      # (N, 30, 16)
q01, q99 = np.asarray(stats.q01)[:16], np.asarray(stats.q99)[:16]
enc = 2.0 * (np.clip(ch, q01, q99) - q01) / np.maximum(q99 - q01, 1e-6) - 1.0
rlc = runpy.run_path(os.path.join(default_rlc_root(), "scripts", "train_fast_tokenizer.py"), run_name="rlc_fast")
tok = rlc["train_fast_tokenizer"](enc, vocab_size=1024, scale=10.0)
comp = rlc["compute_compression_stats"](tok, enc)
lens = np.array([len(tok(c[None])[0]) for c in enc[:: max(1, len(enc) // 5000)]])
d = out / "fast_tokenizer"; d.mkdir(parents=True, exist_ok=True); tok.save_pretrained(d)
meta = {"vocab_size": 1024, "scale": 10.0, "encoded_dims": "0:16", "action_horizon": int(ch.shape[1]), "num_training_chunks": int(len(enc)),
        "compression_stats": comp, "token_len_percentiles": {p: int(np.percentile(lens, p)) for p in (50, 90, 99, 100)}}
json.dump(meta, open(d / "metadata.json", "w"), indent=1, default=float)
print("FAST_DONE " + json.dumps(meta, default=float))
