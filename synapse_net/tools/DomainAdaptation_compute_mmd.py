"""
Compute MMD between synthetic and experimental feature spaces,
before and after domain adaptation, and save the summary statistics as a CSV file (one row per stage) and the
arrays (kernel bandwidths, permutation null distributions) as a .npz file.

Kernel: multi-kernel Gaussian (sum of RBF kernels at several bandwidths),
the same MK-MMD form used in DAN (kernel_mul=2, kernel_num=5 by default).
Base bandwidth: median heuristic on the pooled features of each space,
so the "before" and "after" spaces each get a bandwidth that matches
their own scale.

Estimator: unbiased MMD^2 (U-statistic, diagonals excluded).
Optional permutation test gives a p-value for "the two domains are
indistinguishable" in each space.

Usage
-----
python DomainAdaptation_compute_mmd.py \
    --syn-before feats/syn_before.npy --exp-before feats/exp_before.npy \
    --syn-after  feats/syn_after.npy  --exp-after  feats/exp_after.npy \
    --out mmd_scores.csv --n-perm 1000 --max-n 3000

Each input is an array of shape (N, D) (anything with more dims is
flattened to (N, -1)). Output columns: stage, mmd2, mmd, p_value, n_syn,
n_exp, dim, base_bandwidth, preprocess, relative_reduction.
Array file (mmd_scores_arrays.npz): bandwidths_before/after,
perm_null_before/after (if --n-perm > 0), config.
"""

import argparse
import csv
import os
import numpy as np


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def load_features(path):
    arr = np.load(path)
    if isinstance(arr, np.lib.npyio.NpzFile):  # take the first array in an .npz
        arr = arr[arr.files[0]]
    arr = np.asarray(arr, dtype=np.float64)
    return arr.reshape(arr.shape[0], -1)


def subsample(x, max_n, rng):
    if max_n is None or len(x) <= max_n:
        return x
    idx = rng.choice(len(x), size=max_n, replace=False)
    return x[idx]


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


def pairwise_sq_dists(z):
    sq = np.sum(z * z, axis=1)
    d2 = sq[:, None] + sq[None, :] - 2.0 * (z @ z.T)
    np.maximum(d2, 0.0, out=d2)
    return d2


def multi_rbf_kernel(d2, bandwidth, kernel_mul=2.0, kernel_num=5):
    """Sum of Gaussian kernels exp(-d2 / bw_i), bw_i = bandwidth * mul^(i - num//2)."""
    bws = [bandwidth * kernel_mul ** (i - kernel_num // 2) for i in range(kernel_num)]
    K = np.zeros_like(d2)
    for bw in bws:
        K += np.exp(-d2 / bw)
    return K, np.array(bws)


def median_heuristic(d2):
    """Median of the off-diagonal squared distances of the pooled sample."""
    iu = np.triu_indices_from(d2, k=1)
    med = np.median(d2[iu])
    return med if med > 0 else 1.0


def mmd2_from_masks(Kd, masks_x, m, n):
    """
    Unbiased MMD^2 for one or many splits of the pooled sample.
    Kd      : pooled kernel matrix with zeroed diagonal, (m+n, m+n)
    masks_x : (m+n, P) float matrix, 1 where the sample belongs to X in split p
    """
    masks_y = 1.0 - masks_x
    KX = Kd @ masks_x
    KY = Kd @ masks_y
    s_xx = np.sum(masks_x * KX, axis=0)
    s_yy = np.sum(masks_y * KY, axis=0)
    s_xy = np.sum(masks_x * KY, axis=0)
    return s_xx / (m * (m - 1)) + s_yy / (n * (n - 1)) - 2.0 * s_xy / (m * n)


def compute_mmd(x, y, kernel_mul=2.0, kernel_num=5, n_perm=0,
                perm_batch=200, rng=None):
    """Return dict with unbiased MMD^2, MMD, bandwidths, and optional p-value."""
    rng = np.random.default_rng() if rng is None else rng
    m, n = len(x), len(y)
    z = np.concatenate([x, y], axis=0)
    d2 = pairwise_sq_dists(z)
    base_bw = median_heuristic(d2)
    K, bws = multi_rbf_kernel(d2, base_bw, kernel_mul, kernel_num)
    del d2
    np.fill_diagonal(K, 0.0)

    true_mask = np.zeros((m + n, 1))
    true_mask[:m] = 1.0
    mmd2 = float(mmd2_from_masks(K, true_mask, m, n)[0])

    out = {
        "mmd2": mmd2,
        "mmd": float(np.sqrt(max(mmd2, 0.0))),
        "base_bandwidth": float(base_bw),
        "bandwidths": bws,
        "n_x": m,
        "n_y": n,
    }

    if n_perm > 0:
        null = []
        done = 0
        while done < n_perm:
            b = min(perm_batch, n_perm - done)
            masks = np.zeros((m + n, b))
            for j in range(b):
                masks[rng.permutation(m + n)[:m], j] = 1.0
            null.append(mmd2_from_masks(K, masks, m, n))
            done += b
        null = np.concatenate(null)
        out["perm_null"] = null
        out["p_value"] = float((1 + np.sum(null >= mmd2)) / (1 + n_perm))
    return out


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--syn-before", required=True)
    p.add_argument("--exp-before", required=True)
    p.add_argument("--syn-after", required=True)
    p.add_argument("--exp-after", required=True)
    p.add_argument("--out", default="mmd_scores.csv",
                   help="CSV with the summary statistics")
    p.add_argument("--out-arrays", default=None,
                   help="NPZ with bandwidths and permutation nulls "
                        "(default: <out>_arrays.npz)")
    p.add_argument("--preprocess", default="none", choices=["none", "l2", "standardize"])
    p.add_argument("--kernel-mul", type=float, default=2.0)
    p.add_argument("--kernel-num", type=int, default=5)
    p.add_argument("--max-n", type=int, default=3000,
                   help="max samples per domain (kernel memory grows as (2*max_n)^2)")
    p.add_argument("--n-perm", type=int, default=0,
                   help="number of permutations for a p-value (0 = skip)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    rows = []
    arrays = {}
    for stage in ("before", "after"):
        xs = load_features(getattr(args, f"syn_{stage}"))
        xe = load_features(getattr(args, f"exp_{stage}"))
        if xs.shape[1] != xe.shape[1]:
            raise ValueError(f"{stage}: feature dims differ ({xs.shape[1]} vs {xe.shape[1]})")
        xs = subsample(xs, args.max_n, rng)
        xe = subsample(xe, args.max_n, rng)
        xs, xe = preprocess(xs, xe, args.preprocess)

        r = compute_mmd(xs, xe, args.kernel_mul, args.kernel_num, args.n_perm, rng=rng)
        rows.append({
            "stage": stage,
            "mmd2": r["mmd2"],
            "mmd": r["mmd"],
            "p_value": r.get("p_value", ""),
            "n_syn": r["n_x"],
            "n_exp": r["n_y"],
            "dim": xs.shape[1],
            "base_bandwidth": r["base_bandwidth"],
            "preprocess": args.preprocess,
            "relative_reduction": "",
        })
        arrays[f"bandwidths_{stage}"] = r["bandwidths"]
        if "perm_null" in r:
            arrays[f"perm_null_{stage}"] = r["perm_null"]

        msg = f"[{stage:>6}] MMD^2 = {r['mmd2']:.6f}   MMD = {r['mmd']:.6f}   " \
              f"(n_syn={r['n_x']}, n_exp={r['n_y']}, dim={xs.shape[1]})"
        if "p_value" in r:
            msg += f"   p = {r['p_value']:.4f}"
        print(msg)

    b, a = rows[0]["mmd2"], rows[1]["mmd2"]
    reduction = (b - a) / b if b != 0 else float("nan")
    rows[1]["relative_reduction"] = reduction
    print(f"Relative MMD^2 reduction: {100 * reduction:.1f}%")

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


# python DomainAdaptation_compute_mmd.py --syn-before /scratch/htc/nhajarol/synapse-net/data/outputs/vesicles_cryo/V4/Supervised/V4_CTF/tomo_0199_v4_ctf_features_bottleneck_pooled.npy --exp-before /scratch/htc/nhajarol/synapse-net/data/outputs/vesicles_cryo/V4/Supervised/V4_CTF/tomo_0008_10529_IsoNet_features_bottleneck_pooled.npy --syn-after  /scratch/htc/nhajarol/synapse-net/data/outputs/vesicles_cryo/V4/DA/DA_10529_V4_CTF/tomo_0199_v4_ctf_features_bottleneck_pooled.npy --exp-after  /scratch/htc/nhajarol/synapse-net/data/outputs/vesicles_cryo/V4/DA/DA_10529_V4_CTF/tomo_0008_10529_IsoNet_features_bottleneck_pooled.npy --out /scratch/htc/nhajarol/synapse-net/data/outputs/vesicles_cryo/V4/DA/DA_10529_V4_CTF/mmd_scores.csv  --n-perm 1000 --preprocess standardize

# % [before] MMD^2 = 5.169388   MMD = 2.273629   (n_syn=256, n_exp=1044, dim=128)   p = 0.0010
# % [ after] MMD^2 = 4.129728   MMD = 2.032173   (n_syn=256, n_exp=1764, dim=128)   p = 0.0010
# % Relative MMD^2 reduction: 20.1%

