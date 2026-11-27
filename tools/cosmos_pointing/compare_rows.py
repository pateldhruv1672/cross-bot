"""
Compare two pointing-evaluation row files item by item (e.g. sequential HF eval_pointing.py vs batched vLLM
eval_pointing_vllm.py, or base vs fine-tuned). Items are matched by index and must share question and image file name.

Reports identical raw text, identical parsed points, identical score, mean score of each file, the mean paired
difference and every disagreeing item (no item is dropped). Writes JSON with --out.

  python compare_rows.py A_rows.json B_rows.json --labels hf vllm --out cmp.json
"""
import argparse, json
from pathlib import PurePath


def key(r):
    return (r["i"], r["question"], PurePath(r["image"].replace("\\", "/")).name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--labels", nargs=2, default=["a", "b"])
    ap.add_argument("--out", default=None); ap.add_argument("--tol", type=float, default=1e-9)
    x = ap.parse_args(); A = json.load(open(x.a, encoding="utf-8")); B = json.load(open(x.b, encoding="utf-8"))
    if len(A) != len(B): raise SystemExit("row counts differ: %d vs %d" % (len(A), len(B)))
    bad = [i for i, (p, q) in enumerate(zip(A, B)) if key(p) != key(q)]
    if bad: raise SystemExit("items do not match at indices %s" % bad[:10])
    la, lb = x.labels; dis = []; same_raw = same_pts = same_score = 0
    for p, q in zip(A, B):
        sr = p["raw"] == q["raw"]; sp = [list(t) for t in p["points"]] == [list(t) for t in q["points"]]
        ss = abs(p["score"] - q["score"]) <= x.tol
        same_raw += sr; same_pts += sp; same_score += ss
        if not (sr and sp and ss):
            dis.append({"i": p["i"], "kind": p.get("kind"), "question": p["question"][:120], la + "_score": p["score"], lb + "_score": q["score"],
                        "delta": q["score"] - p["score"], "same_points": sp, la + "_raw": p["raw"][-200:], lb + "_raw": q["raw"][-200:]})
    n = len(A); ma = sum(r["score"] for r in A) / n; mb = sum(r["score"] for r in B) / n
    res = {"n": n, "labels": [la, lb], "mean_" + la: ma, "mean_" + lb: mb, "mean_delta": mb - ma,
           "identical_raw": same_raw, "identical_points": same_pts, "identical_score": same_score,
           "score_higher_in_" + lb: sum(1 for d in dis if d["delta"] > x.tol), "score_lower_in_" + lb: sum(1 for d in dis if d["delta"] < -x.tol),
           "disagreements": dis}
    print(json.dumps({k: v for k, v in res.items() if k != "disagreements"}, indent=1)); print("disagreeing items:", len(dis))
    if x.out: json.dump(res, open(x.out, "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
