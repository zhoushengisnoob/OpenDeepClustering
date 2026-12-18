"""Generate the configuration-matched method comparison from committed records.

Group only runs sharing input, representation, seeds and scoring protocol.
Keep the estimator configuration identifiable within each group.

Nothing here reads the GPU server. Every value comes from the per-seed metrics
in docs/benchmarks/records/, so the table regenerates anywhere the repository
is checked out.

    python tools/build_comparison_table.py --check
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics as st
import sys
from collections import Counter
from pathlib import Path

RECORDS_DIR = Path("docs/benchmarks/records")
OUTPUT = Path("docs/benchmarks/comparison.md")
METRICS = ("acc", "nmi", "ari", "f1")

T_CRITICAL_95 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
    8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145,
    15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
}

# Evidence status per estimator, mirroring docs/algorithms.md.
STATUS = {
    "AutoencoderKMeans": "Architecture reference",
    "VaDE": "Under investigation ([#23](https://github.com/zhoushengisnoob/OpenDeepClustering/issues/23))",
    "DeepCluster": "Unresolved: known defect",
    "DEC": "Reference implementation",
    "IDEC": "Reference implementation",
}

# Caveats that must travel with a figure rather than sit in prose elsewhere.
CAVEATS = {
    "VaDE": (
        "The training schedule and optimizer differ from the authors’ code. See the "
        "[variance record](vade-variance-2026-10-29.md)."
    ),
    "DeepCluster": (
        "Below raw-pixel KMeans under this protocol. The embedding collapses at "
        "initialisation; see the [collapse record](deepcluster-collapse-2026-10-28.md)."
    ),
}

# Superseded records stay committed for traceability but are excluded from the
# comparison, which shows the current protocol for each method.
SUPERSEDED = {"mnist-5seed-dec-idec-2026-09-15"}


def interval(values: list[float]) -> tuple[float, float, float]:
    """Return mean, sample standard deviation and 95% CI half-width."""
    mean = st.mean(values)
    sample_sd = st.stdev(values) if len(values) > 1 else 0.0
    half = (
        T_CRITICAL_95.get(len(values) - 1, 1.96) * sample_sd / math.sqrt(len(values))
        if len(values) > 1 else 0.0
    )
    return mean, sample_sd, half


def config_digest(estimator: str, block: dict) -> str:
    """Fingerprint the recorded configuration, independent of the current YAML."""
    config = {
        "estimator": estimator,
        "parameters": block["parameters"],
        "dataset": block["dataset"]["config"],
    }
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def protocol_key(block: dict) -> tuple:
    """Use the shared loader's identity without guessing missing archive fields."""
    dataset = block["dataset"]
    config = dataset["config"]
    shape = dataset.get("sample_shape")
    dtype = None
    if "shape_signature" in dataset:
        signature = dataset["shape_signature"]
        if not isinstance(signature, dict) or not {"sample_shape", "dtype"} <= signature.keys():
            raise ValueError("Incomplete shape_signature")
        if shape is not None and shape != signature["sample_shape"]:
            raise ValueError("sample_shape disagrees with shape_signature")
        shape, dtype = signature["sample_shape"], signature["dtype"]
        if not isinstance(dtype, str) or not dtype or shape is None:
            raise ValueError("Incomplete shape_signature")
    if shape is not None and (
        not isinstance(shape, list) or not shape
        or any(type(size) is not int or size <= 0 for size in shape)
        or math.prod(shape) != dataset["features"]
    ):
        raise ValueError("Invalid sample_shape for feature count")

    seeds = tuple(sorted(entry["seed"] for entry in block["per_seed"]))
    if (
        not seeds or len(set(seeds)) != len(seeds)
        or len(seeds) != block["n_runs"] or tuple(sorted(block["seeds"])) != seeds
    ):
        raise ValueError("Duplicate, missing or unexpected seeds")
    # CLI commits pin the scoring implementation. Compare dense encoders by
    # their layer widths, including the latent width stored separately by VaDE.
    params = block["parameters"]
    widths = params.get("dims")
    if "hidden_dims" in params and "latent_dim" in params:
        widths = [*params["hidden_dims"], params["latent_dim"]]
    return (
        config["kind"], dataset["samples"], dataset["features"],
        config.get("split"), config.get("normalization"),
        config.get("flatten", True), tuple(config.get("reshape") or ()),
        tuple(shape) if shape is not None else None, dtype,
        dataset["features_sha256"], dataset["labels_sha256"], seeds,
        params.get("n_clusters"), tuple(widths) if widths else None,
        block["git_sha"], block["schema_version"],
    )


def describe_key(key: tuple) -> list[str]:
    (kind, samples, features, split, normalization, flatten, reshape, shape,
     dtype, features_sha, labels_sha, seeds, clusters, widths, commit, schema) = key
    return [
        f"- Dataset: `{kind}`, split `{split}`, {samples:,} samples x {features} features",
        f"- Preprocessing: normalization `{normalization}`, flatten `{flatten}`, "
        f"reshape `{list(reshape) if reshape else 'none'}`",
        f"- Sample shape: `{list(shape) if shape else 'unrecorded'}`, "
        f"dtype: `{dtype or 'unrecorded'}`",
        f"- Clusters: {clusters}, dense layer widths: `{list(widths) if widths else 'n/a'}`",
        f"- Seeds: `{', '.join(map(str, seeds))}`",
        f"- Feature digest after preprocessing: `{features_sha}`",
        f"- Label digest: `{labels_sha}`",
        f"- Evaluation commit: `{commit}`, CLI schema: `{schema}`",
    ]


def load_records() -> list[tuple[str, dict, Path]]:
    entries = []
    for path in sorted(RECORDS_DIR.glob("*.json")):
        if path.stem in SUPERSEDED:
            continue
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["integrity_problems"] or not manifest["estimators"]:
            raise ValueError(f"{path}: failed audit: {manifest['integrity_problems']}")
        total = sum(b["n_runs"] for b in manifest["estimators"].values())
        if total != manifest["files_audited"]:
            raise ValueError(f"{path}: incomplete audit")
        for estimator, block in manifest["estimators"].items():
            reasons = Counter(entry["stop_reason"] for entry in block["per_seed"])
            if (
                reasons != block["stop_reasons"]
                or set(reasons) - {"completed", "label_change_below_tol", "max_epochs"}
            ):
                raise ValueError(f"{path}: {estimator} has unverified stops: {reasons}")
            entries.append((estimator, block, path))
    if not entries:
        raise ValueError("No audited benchmark records")
    return entries


def render() -> str:
    entries = load_records()
    groups: dict[tuple, list] = {}
    for estimator, block, path in entries:
        groups.setdefault(protocol_key(block), []).append((estimator, block, path))

    # Largest group first so the most comparable set leads.
    ordered = sorted(groups.items(), key=lambda item: (-len(item[1]), str(item[0])))

    lines = [
        "# Method comparison",
        "",
        "Generated by `tools/build_comparison_table.py` from the per-seed records "
        "in `docs/benchmarks/records/`. Every figure regenerates from a committed file. "
        "No GPU or server access is needed.",
        "",
        "```bash",
        "python tools/build_comparison_table.py",
        "python tools/build_comparison_table.py --check",
        "```",
        "",
        "Groups match input digests, split, preprocessing, available shape and dtype, "
        "seed set, cluster count, dense widths and evaluation code. A missing signature "
        "stays unknown and is grouped separately from a recorded signature. "
        "The [loader contract](../architecture/dataset-contract.md) explains why "
        "identical bytes can represent different inputs.",
        "",
        "Rows are alphabetical. Each config ID links to the exact recorded settings "
        "and shows the first 12 hex digits of SHA-256 over the sorted JSON for "
        "`estimator`, `parameters` and `dataset` (the dataset configuration). "
        "Training objectives, architectures and budgets may still differ within a group. "
        "These are descriptive results for specific configurations, not a ranking.",
        "",
        "ACC and macro-F1 use Hungarian label matching. NMI uses the arithmetic mean "
        "and ARI is the adjusted Rand index. Values are means ± sample standard "
        "deviations with two-sided 95% t intervals for mean ACC. "
        "See [algorithm status](../algorithms.md) for the limits of the evidence.",
        "",
        "The [20-seed audit](three-pattern-mnist-2026-09-18.md) and "
        "[five-seed reference](dec-idec-globalrms-2026-10-30.md) report all planned "
        "runs complete with no failures or interruptions. Records with audit errors "
        "or incomplete runs block regeneration.",
        "",
    ]

    for index, (key, members) in enumerate(ordered, start=1):
        members.sort(key=lambda item: item[0])
        lines.append(f"## Protocol group {index}")
        lines.append("")
        lines.extend(describe_key(key))
        environments = sorted(
            {
                f"torch {block['environment']['torch']}, "
                f"python {block['environment']['python']}"
                for _, block, _ in members
            }
        )
        lines.append("- Environment: " + "; ".join(environments))
        lines.append("")
        lines.append(
            "| Estimator | Status | Seeds | ACC | ACC 95% CI | NMI | ARI | Macro-F1 | Stop | Config ID | Record |"
        )
        lines.append("| --- | --- | ---: | ---: | :---: | ---: | ---: | ---: | --- | --- | --- |")
        for estimator, block, path in members:
            per_seed = block["per_seed"]
            cells = {}
            for metric in METRICS:
                values = [entry["metrics"][metric] for entry in per_seed]
                mean, sd, half = interval(values)
                cells[metric] = (mean, sd, half)
            stop = ", ".join(
                f"{reason} ({count})" if count != len(per_seed) else reason
                for reason, count in sorted(block["stop_reasons"].items())
            )
            config_cell = f"[`{config_digest(estimator, block)[:12]}`](records/{path.name})"
            acc_mean, acc_sd, acc_half = cells["acc"]
            lines.append(
                "| `%s` | %s | %d | %.4f ± %.4f | [%.4f, %.4f] | %.4f ± %.4f | "
                "%.4f ± %.4f | %.4f ± %.4f | %s | %s | [%s](records/%s) |" % (
                    estimator, STATUS.get(estimator, "—"), len(per_seed),
                    acc_mean, acc_sd, acc_mean - acc_half, acc_mean + acc_half,
                    cells["nmi"][0], cells["nmi"][1],
                    cells["ari"][0], cells["ari"][1],
                    cells["f1"][0], cells["f1"][1],
                    stop, config_cell, path.stem, path.name,
                )
            )
        lines.append("")
        notes = [
            (estimator, CAVEATS[estimator])
            for estimator, _, _ in members if estimator in CAVEATS
        ]
        if notes:
            for estimator, note in notes:
                lines.append(f"- `{estimator}`: {note}")
            lines.append("")

    lines.extend([
        "## Reading the MNIST records",
        "",
        "DEC and IDEC use [global RMS scaling](dec-idec-normalization-2026-10-30.md). "
        "The other methods use `unit` scaling. DeepCluster keeps NCHW images "
        "while AutoencoderKMeans and VaDE use flat vectors over the same bytes.",
        "",
        "The [DeepCluster image-scale experiment]"
        "(https://github.com/zhoushengisnoob/OpenDeepClustering/issues/24) is deferred "
        "pending a pooling repair and a matched normalization check on MNIST "
        "([#22](https://github.com/zhoushengisnoob/OpenDeepClustering/issues/22)).",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--check", action="store_true",
        help="Fail if the committed table differs from a fresh generation.",
    )
    args = parser.parse_args()

    rendered = render()
    digest = hashlib.sha256(rendered.encode()).hexdigest()

    if args.check:
        if not OUTPUT.exists():
            print(f"FAILED: {OUTPUT} does not exist; run without --check first.")
            return 1
        current = OUTPUT.read_text(encoding="utf-8")
        if current != rendered:
            print(
                f"FAILED: {OUTPUT} is stale. Regenerate with:\n"
                "  python tools/build_comparison_table.py"
            )
            return 1
        print(f"{OUTPUT} matches the records (sha256 {digest[:16]}).")
        return 0

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(rendered, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(rendered)} bytes, sha256 {digest[:16]}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
