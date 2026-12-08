# Domain Adaptation Feature Analysis

![Domain adaptation feature analysis](images/title.png)

Tools for measuring how well domain adaptation aligns synthetic and experimental cryo-ET data in the feature space of a SynapseNet U-Net.

The workflow has three steps:

1. **Extract bottleneck features** from a synthetic and an experimental tomogram, once with the model trained on synthetic data ("before") and once with the domain-adapted model ("after").
2. **Compute the MMD** (Maximum Mean Discrepancy) between the synthetic and experimental features, before and after adaptation.
3. **Compute silhouette scores** for the synthetic and experimental features, before and after adaptation.

If domain adaptation works, the synthetic and experimental features should move closer together: the MMD should drop, and the silhouette score should move towards 0 (domains overlap instead of forming separate clusters).

---

## 1. Extract matched bottleneck features

Run once for the synthetic tomogram and once for the experimental tomogram. Both runs should use the same `--out-dir`.

```bash
python synapse_net/tools/run_feature_extraction.py \
  --tomogram <data_dir>/<tomogram>.mrc \
  --voxel-size <voxel_size_of_tomogram> \
  --model-before <checkpoint_dir>/<source_model> \
  --model-after  <checkpoint_dir>/<adapted_model> \
  --out-dir <features_dir>
```

| Argument | Description |
|---|---|
| `--tomogram` | Input tomogram (`.mrc`, `.rec`, `.h5` or `.npy`) |
| `--voxel-size` | Voxel size of the tomogram as stored on disk, in nm |
| `--model-before` | Checkpoint folder (or `best.pt`) of the model trained on synthetic data |
| `--model-after` | Checkpoint folder (or `best.pt`) of the domain-adapted model |
| `--out-dir` | Output folder for `<tomogram>_features_{before,after}.npy` and `<tomogram>_coords_{before,after}.npy` |
| `--voxel-before` | Training voxel size of the source model, in nm (default `1.22`) |
| `--voxel-after` | Training voxel size of the adapted model, in nm (default `1.0012`) |
| `--patch` | Patch edge length in voxels; must be divisible by 2^(U-Net depth) (default `48`) |
| `--stride` | Grid step in voxels (default: same as `--patch`, i.e. no overlap) |

---

## 2. Compute MMD between synthetic and experimental features

```bash
python synapse_net/tools/DomainAdaptation_compute_mmd.py \
  --syn-before <features_dir>/<synthetic_tomogram>_features_before.npy \
  --exp-before <features_dir>/<experimental_tomogram>_features_before.npy \
  --syn-after  <features_dir>/<synthetic_tomogram>_features_after.npy \
  --exp-after  <features_dir>/<experimental_tomogram>_features_after.npy \
  --out <output_dir>/mmd_scores.csv \
  --n-perm 1000 --preprocess standardize
```

| Argument | Description |
|---|---|
| `--syn-before` | Synthetic features extracted with the model trained on synthetic data, shape `(N, C)` |
| `--exp-before` | Experimental features extracted with the model trained on synthetic data, shape `(N, C)` |
| `--syn-after` | Synthetic features extracted with the domain-adapted model, shape `(N, C)` |
| `--exp-after` | Experimental features extracted with the domain-adapted model, shape `(N, C)` |
| `--out` | Output CSV with the summary statistics; arrays are saved alongside as `<name>_arrays.npz` |
| `--n-perm` | Number of permutations for the significance test (`0` skips it) |
| `--preprocess` | Feature scaling before MMD: `none`, `l2` or `standardize` |

---

## 3. Compute silhouette scores between synthetic and experimental features

```bash
python synapse_net/tools/DomainAdaptation_compute_silhouette.py \
  --syn-before <features_dir>/<synthetic_tomogram>_features_before.npy \
  --exp-before <features_dir>/<experimental_tomogram>_features_before.npy \
  --syn-after  <features_dir>/<synthetic_tomogram>_features_after.npy \
  --exp-after  <features_dir>/<experimental_tomogram>_features_after.npy \
  --out <output_dir>/silhouette_scores.csv \
  --preprocess standardize
```

| Argument | Description |
|---|---|
| `--syn-before` | Synthetic features extracted with the model trained on synthetic data, shape `(N, C)` |
| `--exp-before` | Experimental features extracted with the model trained on synthetic data, shape `(N, C)` |
| `--syn-after` | Synthetic features extracted with the domain-adapted model, shape `(N, C)` |
| `--exp-after` | Experimental features extracted with the domain-adapted model, shape `(N, C)` |
| `--out` | Output CSV with the summary scores; per-sample values are saved alongside as `<name>_arrays.npz` |
| `--preprocess` | Feature scaling before scoring: `none`, `l2` or `standardize` |
| `--metric` | Distance metric: `euclidean` (default) or `cosine` |
| `--max-n` | Maximum number of patches per domain (default `3000`) |
| `--no-balance` | Use all patches instead of an equal number per domain |

---

## Example: full run

```bash
# 1. Features for both domains (same output folder)
python synapse_net/tools/run_feature_extraction.py \
  --tomogram data/synthetic/tomo_syn.mrc --voxel-size 1.22 \
  --model-before checkpoints/source_model --model-after checkpoints/adapted_model \
  --out-dir features/

python synapse_net/tools/run_feature_extraction.py \
  --tomogram data/experimental/tomo_exp.rec --voxel-size 1.0012 \
  --model-before checkpoints/source_model --model-after checkpoints/adapted_model \
  --out-dir features/

# 2. MMD
python synapse_net/tools/DomainAdaptation_compute_mmd.py \
  --syn-before features/tomo_syn_features_before.npy \
  --exp-before features/tomo_exp_features_before.npy \
  --syn-after  features/tomo_syn_features_after.npy \
  --exp-after  features/tomo_exp_features_after.npy \
  --out results/mmd_scores.csv --n-perm 1000 --preprocess standardize

# 3. Silhouette
python synapse_net/tools/DomainAdaptation_compute_silhouette.py \
  --syn-before features/tomo_syn_features_before.npy \
  --exp-before features/tomo_exp_features_before.npy \
  --syn-after  features/tomo_syn_features_after.npy \
  --exp-after  features/tomo_exp_features_after.npy \
  --out results/silhouette_scores.csv --preprocess standardize
```
