"""
Silhouette score of domain separation (synthetic vs experimental),
before and after domain adaptation.

The two domains are treated as two clusters (label 0 = synthetic,
label 1 = experimental):
  ~ +1  -> domains are clearly separated (no alignment)
  ~  0  -> domains overlap / are mixed (good alignment)
  <  0  -> samples sit closer to the other domain than their own

By default each domain is subsampled to the same size, so the score is
not dominated by the larger domain.

Outputs
-------
CSV (one row per stage): silhouette, silhouette_syn, silhouette_exp,
    n_syn, n_exp, dim, metric, preprocess, change (after - before)
NPZ (<out>_arrays.npz): per-sample silhouette values and labels per stage,
    plus the settings used

Usage
-----
python compute_silhouette.py \
    --syn-before syn_before.npy --exp-before exp_before.npy \
    --syn-after  syn_after.npy  --exp-after  exp_after.npy \
    --out silhouette_scores.csv
"""

import argparse
import csv
import os
import numpy as np
from sklearn.metrics import silhouette_samples


def load_features(path):
    arr = np.load(path)
    if isinstance(arr, np.lib.npyio.NpzFile):  # take the first array in an .npz
        arr = arr[arr.files[0]]
    arr = np.asarray(arr, dtype=np.float64)
    return arr.reshape(arr.shape[0], -1)


def subsample(x, n, rng):
    if n is None or len(x) <= n:
        return x
    return x[rng.choice(len(x), size=n, replace=False)]


def preprocess(x, y, mode):
    """Apply the same preprocessing to both domains of one feature space."""
    if mode == "none":
        return x, y
    if mode == "l2":
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
        y = y / (np.linalg.norm(y, axis=1, keepdims=True) + 1e-12)
        return x, y
    if mode == "standardize":  # z-score using pooled statistics
        z = np.concatenate([x, y], axis=0)
        mu, sd = z.mean(0), z.std(0) + 1e-12
        return (x - mu) / sd, (y - mu) / sd
    raise ValueError(f"unknown preprocessing: {mode}")


def domain_silhouette(xs, xe, metric="euclidean"):
    z = np.concatenate([xs, xe], axis=0)
    labels = np.concatenate([np.zeros(len(xs), int), np.ones(len(xe), int)])
    s = silhouette_samples(z, labels, metric=metric)
    return {
        "silhouette": float(s.mean()),
        "silhouette_syn": float(s[labels == 0].mean()),
        "silhouette_exp": float(s[labels == 1].mean()),
        "samples": s,
        "labels": labels,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--syn-before", required=True)
    p.add_argument("--exp-before", required=True)
    p.add_argument("--syn-after", required=True)
    p.add_argument("--exp-after", required=True)
    p.add_argument("--out", default="silhouette_scores.csv",
                   help="CSV with the summary scores")
    p.add_argument("--out-arrays", default=None,
                   help="NPZ with per-sample values (default: <out>_arrays.npz)")
    p.add_argument("--metric", default="euclidean", choices=["euclidean", "cosine"])
    p.add_argument("--preprocess", default="none", choices=["none", "l2", "standardize"])
    p.add_argument("--max-n", type=int, default=3000,
                   help="max samples per domain (cost grows as (2*max_n)^2)")
    p.add_argument("--no-balance", action="store_true",
                   help="do not subsample domains to equal size")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    rows, arrays = [], {}
    for stage in ("before", "after"):
        xs = load_features(getattr(args, f"syn_{stage}"))
        xe = load_features(getattr(args, f"exp_{stage}"))
        if xs.shape[1] != xe.shape[1]:
            raise ValueError(f"{stage}: feature dims differ ({xs.shape[1]} vs {xe.shape[1]})")

        if args.no_balance:
            n_s = n_e = args.max_n
        else:
            n_s = n_e = min(len(xs), len(xe), args.max_n)
        xs = subsample(xs, n_s, rng)
        xe = subsample(xe, n_e, rng)
        xs, xe = preprocess(xs, xe, args.preprocess)

        r = domain_silhouette(xs, xe, args.metric)
        rows.append({
            "stage": stage,
            "silhouette": r["silhouette"],
            "silhouette_syn": r["silhouette_syn"],
            "silhouette_exp": r["silhouette_exp"],
            "n_syn": len(xs),
            "n_exp": len(xe),
            "dim": xs.shape[1],
            "metric": args.metric,
            "preprocess": args.preprocess,
            "change": "",
        })
        arrays[f"silhouette_samples_{stage}"] = r["samples"]
        arrays[f"labels_{stage}"] = r["labels"]

        print(f"[{stage:>6}] silhouette = {r['silhouette']:.4f}   "
              f"(syn {r['silhouette_syn']:.4f}, exp {r['silhouette_exp']:.4f}; "
              f"n_syn={len(xs)}, n_exp={len(xe)}, dim={xs.shape[1]})")

    rows[1]["change"] = rows[1]["silhouette"] - rows[0]["silhouette"]
    print(f"Change (after - before): {rows[1]['change']:+.4f}  (negative = better mixing)")

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved summary -> {args.out}")

    out_arrays = args.out_arrays or os.path.splitext(args.out)[0] + "_arrays.npz"
    arrays["config"] = np.array(str(vars(args)))
    np.savez(out_arrays, **arrays)
    print(f"Saved arrays  -> {out_arrays}")


if __name__ == "__main__":
    main()