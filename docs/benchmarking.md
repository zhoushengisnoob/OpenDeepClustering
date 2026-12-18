# Reproducible benchmarks

The command below uses the exact estimator core imported by Python users:

```bash
odc benchmark --config configs/benchmarks/dec_smoke.yaml
```

Reference runs use `dec_mnist_reference.yaml` and `idec_mnist_reference.yaml`; both combine the 60,000 training and 10,000 test samples used by the papers. MNIST is not downloaded implicitly; place it under the configured root or set `download: true` deliberately. Each output contains the resolved experiment configuration, Git commit, Python/package/CUDA/GPU environment, post-preprocessing feature and label checksums, per-seed metrics and aggregate mean/std.

Results carry a `schema_version`. Version 2 adds a per-run `effective_rank` field, written for any estimator exposing an `embedding_` attribute. It reports the effective rank of the fitted embedding as a representation-collapse indicator: a value near 1.0 means the embedding is effectively one-dimensional and the reported metrics should be read as a defect signal rather than as algorithm quality. See the [DeepCluster collapse record](benchmarks/deepcluster-collapse-2026-10-28.md) for a case where this field would have surfaced the problem during the original runs.

The other taxonomy representatives use `autoencoder_kmeans_mnist_reference.yaml`, `deepcluster_mnist_reference.yaml`, and `vade_mnist_reference.yaml`. DeepCluster keeps MNIST in NCHW form; the others receive flattened vectors. These configs validate comparable data provenance and metrics, but their method specifications explain where compact practical architectures differ from the original papers.

The reference configurations encode the paper-facing profile: 784-500-500-2000-10 autoencoder, greedy denoising layer pretraining, full autoencoder fine-tuning, KMeans centroid initialization, full-dataset DEC targets, update interval and label-change stopping. IDEC uses `L_r + gamma L_c`; DEC updates only encoder and clustering parameters after initialization.

Every `*_smoke.yaml` configuration checks CI wiring only. See the [dataset contract](architecture/dataset-contract.md) for the CLI's shape signature and the [comparison](benchmarks/comparison.md) for audited multi-seed results. Validate correctness against the authors' executable code or weights where available and label transcribed figures separately.

Checkpoint writes are opt-in. Add `checkpoint: {save_to: path.pt}` to save model, optimizer and fit state; use `checkpoint: {resume_from: path.pt}` to continue from it. With multiple seeds, the CLI appends the seed to each saved filename. Estimators never create a checkpoint unless `save_checkpoint` is called explicitly.
