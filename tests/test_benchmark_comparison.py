"""Protect the CLI -> compact audit -> comparison path without GPU data."""

import copy
import json
import sys

import numpy as np
import pytest
import yaml

from opendeepclustering.cli import run_benchmark
from tools import audit_benchmark_batch as audit
from tools import build_comparison_table as table


@pytest.fixture
def batch(tmp_path, monkeypatch):
    inputs, records = tmp_path / "inputs", tmp_path / "records"
    inputs.mkdir()
    output = records / "batch.json"
    monkeypatch.setattr(table, "RECORDS_DIR", records)
    monkeypatch.setattr(sys, "argv", [
        "audit", "--results", str(inputs), "--output", str(output),
        "--expected-seeds", "2",
    ])
    config = {
        "estimator": "AutoencoderKMeans",
        "dataset": {"kind": "blobs", "params": {
            "n_samples": 30, "n_features": 4, "centers": 2, "random_state": 7,
        }},
        "parameters": {"device": "cpu", "dims": [4, 2], "n_clusters": 2,
                       "max_epochs": 1, "n_init": 1},
    }
    path = tmp_path / "benchmark.yaml"
    for seed in range(2):
        config.update(seed=seed, output=str(inputs / f"{seed}.json"))
        path.write_text(yaml.safe_dump(config))
        run_benchmark(path)
    return inputs, output


def test_signature_survives_compaction_and_rendering(batch):
    inputs, output = batch
    assert audit.main() == 0
    block = json.loads(output.read_text())["estimators"]["AutoencoderKMeans"]
    dataset = block["dataset"]
    source = json.loads((inputs / "0.json").read_text())["dataset"]
    assert dataset["shape_signature"] == source["shape_signature"]
    assert dataset["sample_shape"] == [4]
    rendered = table.render()
    assert f"Sample shape: `[4]`, dtype: `{np.dtype(np.float32).str}`" in rendered
    assert "Macro-F1" in rendered
    assert table.config_digest("AutoencoderKMeans", block)[:12] in rendered


@pytest.mark.parametrize("problem", ["dtype", "missing", "interrupted", "extra"])
def test_audit_errors_block_publication(batch, problem):
    inputs, output = batch
    path = inputs / "1.json"
    payload = json.loads(path.read_text())
    if problem == "dtype":
        payload["dataset"]["shape_signature"]["dtype"] = "<i4"
    elif problem == "missing":
        del payload["dataset"]["shape_signature"]
    elif problem == "interrupted":
        payload["runs"][0]["stop_reason"] = "interrupted"
    else:
        path = inputs / "2.json"
        payload["runs"][0]["seed"] = 2
    path.write_text(json.dumps(payload))
    assert audit.main() == 1
    assert json.loads(output.read_text())["integrity_problems"]
    with pytest.raises(ValueError, match="failed audit"):
        table.render()


def test_equal_bytes_do_not_imply_equal_layout():
    block = next(block for name, block, _ in table.load_records() if name == "DEC")
    data = block["dataset"]
    keys = {table.protocol_key(block)}
    for shape in ([784], [1, 28, 28]):
        data["sample_shape"] = shape
        keys.add(table.protocol_key(block))
        for dtype in ("<f4", ">f4"):
            data["shape_signature"] = {"sample_shape": shape, "dtype": dtype}
            keys.add(table.protocol_key(block))
        del data["shape_signature"]
    assert len(keys) == 7
    data["shape_signature"] = {"sample_shape": [784], "dtype": "<f4"}
    with pytest.raises(ValueError, match="disagrees"):
        table.protocol_key(block)


def test_key_tracks_seeds_architecture_and_scoring_code():
    estimator = "DEC"
    block = next(block for name, block, _ in table.load_records() if name == estimator)
    key = table.protocol_key(block)
    block["per_seed"].reverse()
    assert table.protocol_key(block) == key
    changed = copy.deepcopy(block)
    changed["parameters"]["dims"] = [64, 10]
    assert table.protocol_key(changed) != key
    assert table.config_digest(estimator, block) != table.config_digest(estimator, changed)
    assert table.protocol_key(dict(block, git_sha="other")) != key
    block["per_seed"][0]["seed"] = 85
    with pytest.raises(ValueError, match="seeds"):
        table.protocol_key(block)
    block["seeds"][-1] = 85
    assert table.protocol_key(block) != key


def test_archived_protocols_preserve_separation():
    groups = {}
    for estimator, block, _ in table.load_records():
        groups.setdefault(table.protocol_key(block), set()).add(estimator)
    assert len(groups) == 3
    assert {"AutoencoderKMeans", "VaDE"} in groups.values()
    assert {"DeepCluster"} in groups.values()
    assert {"DEC", "IDEC"} in groups.values()
