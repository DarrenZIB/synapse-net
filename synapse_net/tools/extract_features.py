"""
Extract pooled bottleneck features from a FIXED grid of patches, so the
model before and after domain adaptation see exactly the same patches.

For every patch, the bottleneck output (B, C, d, h, w) is averaged over
d, h, w inside a forward hook -> one C-dim vector per patch.

Output per call: features (N, C) and patch coordinates (N, 3).
Save the coordinates once and reuse them for the second model, so the
patch set is guaranteed to be identical.

Example
-------
import numpy as np, torch
from extract_features import grid_coords, extract_features

vol = ...                       # experimental tomogram as (Z, Y, X) numpy array,
                                # rescaled/normalized exactly like in training
coords = grid_coords(vol.shape, patch=(48, 48, 48), stride=(48, 48, 48))
np.save("exp_coords.npy", coords)

model_before = torch.load("source_only.pt", weights_only=False)   # however you load them
model_after  = torch.load("adapted.pt", weights_only=False)

f_before = extract_features(model_before, vol, coords)
f_after  = extract_features(model_after,  vol, coords)
np.save("exp_before.npy", f_before)
np.save("exp_after.npy",  f_after)
# repeat for the synthetic tomogram(s) with their own coords
"""

import numpy as np
import torch


def grid_coords(shape, patch=(48, 48, 48), stride=None):
    """Top-left corners of a regular patch grid that fits inside `shape`."""
    stride = stride or patch
    ranges = [range(0, s - p + 1, st) for s, p, st in zip(shape, patch, stride)]
    return np.array([(z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]])


def standardize(vol):
    """Zero-mean, unit-variance normalization. Replace if you trained with another one."""
    vol = vol.astype(np.float32)
    return (vol - vol.mean()) / (vol.std() + 1e-8)


@torch.no_grad()
def extract_features(model, vol, coords, patch=(48, 48, 48), layer=None,
                     batch_size=16, device=None, normalize=standardize):
    """
    model  : network with a bottleneck module (torch_em U-Nets call it `model.base`)
    vol    : (Z, Y, X) numpy array
    coords : (N, 3) patch corners, e.g. from grid_coords
    layer  : module to hook; defaults to model.base
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.eval().to(device)
    layer = layer if layer is not None else model.base

    captured = []

    def hook(_module, _inp, out):
        out = out[0] if isinstance(out, (tuple, list)) else out
        captured.append(out.mean(dim=tuple(range(2, out.ndim))).cpu())  # (B, C)

    handle = layer.register_forward_hook(hook)
    try:
        vol = normalize(vol) if normalize is not None else vol.astype(np.float32)
        pz, py, px = patch
        for i in range(0, len(coords), batch_size):
            batch = np.stack([vol[z:z + pz, y:y + py, x:x + px]
                              for z, y, x in coords[i:i + batch_size]])
            model(torch.from_numpy(batch[:, None]).to(device))
    finally:
        handle.remove()

    feats = torch.cat(captured).numpy()
    if len(feats) != len(coords):
        raise RuntimeError(f"hook captured {len(feats)} vectors for {len(coords)} patches; "
                           "the hooked layer runs more than once per forward pass")
    return feats