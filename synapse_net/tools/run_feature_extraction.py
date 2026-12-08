"""
Extract pooled bottleneck features for ONE tomogram with both models
(before = trained on synthetic, after = domain-adapted), using matched patches.

The tomogram is resampled to each model's training voxel size, a fixed grid of
patches is placed on the "before" volume, and the same physical patch centers
are used for the "after" volume. Row i in both outputs covers the same region.

Run it once for the synthetic tomogram and once for the experimental one.

Outputs (in --out-dir):
    <stem>_features_before.npy   (N, C)
    <stem>_features_after.npy    (N, C)
    <stem>_coords_before.npy     (N, 3) patch corners in the before volume
    <stem>_coords_after.npy      (N, 3) patch corners in the after volume

Usage
-----
python run_feature_extraction.py \
    --tomogram tomo_0008.mrc --voxel-size 1.0012 \
    --model-before path/to/supervised_checkpoint \
    --model-after  path/to/da_checkpoint \
    --out-dir features/
"""

import argparse
import os
import numpy as np
import torch
from scipy.ndimage import zoom

from synapse_net.tools.extract_features import grid_coords, extract_features

def load_volume(path, key=None):
    ext = os.path.splitext(path)[1].lower()
    if ext in (".mrc", ".rec", ".map"):
        import mrcfile
        with mrcfile.open(path, permissive=True) as f:
            return np.asarray(f.data, dtype=np.float32)
    if ext in (".h5", ".hdf5"):
        import h5py
        with h5py.File(path, "r") as f:
            key = key or list(f.keys())[0]
            return np.asarray(f[key][:], dtype=np.float32)
    if ext == ".npy":
        return np.load(path).astype(np.float32)
    raise ValueError(f"unsupported file type: {ext}")


def load_model(path, device):
    """torch_em checkpoint folder, or a .pt file that contains the whole model."""
    if os.path.isdir(path):
        from torch_em.util import load_model as torch_em_load
        return torch_em_load(path, device=device)
    obj = torch.load(path, map_location=device, weights_only=False)
    if isinstance(obj, torch.nn.Module):
        return obj
    raise ValueError(f"{path} holds a state dict, not a model: build the network "
                     "first and load the weights, then call extract_features directly")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tomogram", required=True)
    p.add_argument("--key", default=None, help="dataset key for .h5 files")
    p.add_argument("--voxel-size", type=float, required=True,
                   help="voxel size of the tomogram as stored on disk")
    p.add_argument("--model-before", required=True)
    p.add_argument("--model-after", required=True)
    p.add_argument("--voxel-before", type=float, default=1.22,
                   help="training voxel size of the before model")
    p.add_argument("--voxel-after", type=float, default=1.0012,
                   help="training voxel size of the adapted model")
    p.add_argument("--patch", type=int, default=48,
                   help="patch edge in voxels; must be divisible by 2**depth of the U-Net")
    p.add_argument("--stride", type=int, default=None,
                   help="grid step in voxels (default = patch, i.e. no overlap)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(args.tomogram))[0]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    vol = load_volume(args.tomogram, args.key)
    print(f"{stem}: shape {vol.shape} at {args.voxel_size}")

    f_b, f_a = args.voxel_size / args.voxel_before, args.voxel_size / args.voxel_after
    vol_b = vol if np.isclose(f_b, 1) else zoom(vol, f_b, order=1)
    vol_a = vol if np.isclose(f_a, 1) else zoom(vol, f_a, order=1)
    print(f"  before volume {vol_b.shape} at {args.voxel_before}, "
          f"after volume {vol_a.shape} at {args.voxel_after}")

    P = args.patch
    stride = args.stride or P
    coords_b = grid_coords(vol_b.shape, (P, P, P), (stride, stride, stride))
    ratio = np.array(vol_a.shape) / np.array(vol_b.shape)
    coords_a = np.round((coords_b + P // 2) * ratio).astype(int) - P // 2
    ok = np.all((coords_a >= 0) & (coords_a + P <= np.array(vol_a.shape)), axis=1)
    coords_b, coords_a = coords_b[ok], coords_a[ok]
    print(f"  {len(coords_b)} matched patches of {P}^3")

    feats = {}
    for stage, model_path, v, c in [("before", args.model_before, vol_b, coords_b),
                                    ("after", args.model_after, vol_a, coords_a)]:
        model = load_model(model_path, device)
        feats[stage] = extract_features(model, v, c, patch=(P, P, P),
                                        batch_size=args.batch_size, device=device)
        np.save(os.path.join(args.out_dir, f"{stem}_features_{stage}.npy"), feats[stage])
        np.save(os.path.join(args.out_dir, f"{stem}_coords_{stage}.npy"), c)
        print(f"  {stage}: features {feats[stage].shape}")
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"Saved to {args.out_dir}")


if __name__ == "__main__":
    main()