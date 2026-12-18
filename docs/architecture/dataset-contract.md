# Dataset loading contract

The benchmark CLI and Python API use the same `opendeepclustering.data.load_dataset` function. Pass the CLI's `dataset` mapping to Python and set `config_dir` to the directory containing the YAML file to resolve relative paths in the same way.

```python
from opendeepclustering.data import load_dataset

bundle = load_dataset({
    "kind": "blobs",
    "params": {"n_samples": 120, "n_features": 8, "random_state": 7},
    "normalization": "unit",
})
X, y = bundle
print(bundle.provenance["shape_signature"])
```

For custom data, use `load_dataset({"kind": "npz", "path": "my_data.npz"})` with arrays `X` and `y`. The CLI passes only the features to `fit_predict` and uses labels for evaluation after fitting.

## Supported sources

| `kind` | Options |
| --- | --- |
| `blobs` | `params` goes to scikit-learn's `make_blobs`. Set `random_state` to reproduce the input. |
| `npz` | Required `path`. Override the array names with `features_key` and `labels_key`. Supply the intended split in the archive. |
| `mnist` | Requires torchvision. The default `root` is `datasets`. Downloads require explicit `download: true`. Supported splits are `train` and `all` (default). |

MNIST `all` concatenates the training and test sets in that order. The reference runs cluster and score that combined set, a transductive evaluation. They do not estimate performance on held-out data.

## Preprocessing order

1. Cast features to float32. Compute the RMS over the entire loaded split before sampling.
2. If requested, select `subset_size` samples without replacement using `subset_seed` (default 0). Apply the same indices to labels.
3. An optional `reshape` sets positive sample dimensions preserving the element count. By default `flatten: true` produces a matrix. With `flatten: false`, an array of shape `(N, H, W)` gains a channel axis and becomes `(N, 1, H, W)`. Other layouts are retained.
4. Apply one of the following recipes. Unknown normalization names raise an error.

| `normalization` | Operation |
| --- | --- |
| omitted or `none` | Keep the float32 values. |
| `global_rms` | Divide by the full split's RMS from step 1. The current DEC and IDEC references use this recipe. |
| `unit` | Divide by the maximum absolute value after selection. Negative values remain negative. |
| `dec` | Divide each row of a 2D matrix by its own RMS with a floor of 1e-12. Retained for the [historical comparison](../benchmarks/dec-idec-normalization-2026-10-30.md). |

A zero global divisor leaves values unchanged. Check the resulting range against the estimator's reconstruction model. For example, Bernoulli reconstruction requires inputs in [0, 1].

## Recorded identity

The Python bundle's `provenance` and the CLI result's `dataset` share these fields:

- `samples`, `features` (elements per sample) and `sample_shape` (excluding the sample count)
- `features_sha256` and `labels_sha256` over the contiguous bytes of the returned arrays
- `shape_signature`, for example `{"sample_shape": [1, 28, 28], "dtype": "<f4"}`. NumPy's `dtype.str` captures byte order and item size.

The bundle also records the requested `split` and `normalization` (null if omitted). Subsets add `subset_size`, `subset_seed` and `subset_indices_sha256`, a digest of the ordered int64 indices. The CLI retains the requested recipe in `config.dataset`. It does not copy the index digest into `dataset`.

A reshape can leave the byte digest unchanged. The [comparison](../benchmarks/comparison.md) separates flat MNIST and the NCHW view even though their unit-scaled feature bytes match. The compact audit preserves any recorded shape and signature. The signature is optional in CLI schema 2. Archived rows without it retain any recorded shape and have unknown dtype. They stay separate from rows with a full signature.
