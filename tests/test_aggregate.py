"""Run-level aggregation of per-sample results (aggregates.per_target / by_sequence_length)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from tensor_spectra.analysis import cluster_similarity, run
from tensor_spectra.analysis.aggregate import aggregate_samples, curve_stats, scalar_stats
from tensor_spectra.config import load_config
from tensor_spectra.logging import read
from tensor_spectra.pipeline import run as pipeline_run
from tensor_spectra.testing import synthetic_bundles
from tensor_spectra.viz.data import inter_layer_data, load_results, select_targets

CONFIG_PATH = Path(__file__).parent / "configs" / "tiny.yaml"
TARGETS = ("kv_cache.K", "kv_cache.V", "hidden_states")


def test_scalar_stats_ignore_missing_and_non_finite_values() -> None:
    assert scalar_stats([1.0, 3.0, None, float("nan"), float("inf")]) == {
        "mean": 2.0,
        "std": 1.0,
        "count": 2,
    }
    assert scalar_stats([None]) == {"mean": None, "std": None, "count": 0}


def test_curves_are_aligned_on_their_x_values() -> None:
    # Ranks resolve differently when a short sequence clips them: align on the rank value.
    blocks = [
        {"ranks": [1, 2, 4], "frobenius_error": [0.5, 0.25, 0.0]},
        {"ranks": [1, 2], "frobenius_error": [0.7, 0.35]},
    ]
    result = curve_stats(blocks, "ranks", ["frobenius_error", "absent"])
    assert result["ranks"] == [1, 2, 4]
    assert result["frobenius_error"]["mean"] == pytest.approx([0.6, 0.3, 0.0])
    assert result["frobenius_error"]["count"] == [2, 2, 1]
    assert "absent" not in result


def _samples():
    config = load_config(CONFIG_PATH)
    config.targets.selected = list(TARGETS)
    config.approximation.attention_aware.enabled = False
    samples = []
    for seed, length in ((3, 8), (5, 8), (7, 16)):
        analysis = run(synthetic_bundles("golden", targets=TARGETS, seed=seed), config)
        samples.append({"sequence_length": length, "targets": analysis["targets"]})
    return config, samples


def test_per_target_aggregate_matches_the_samples() -> None:
    config, samples = _samples()
    aggregates = aggregate_samples(samples, config)
    key = aggregates["per_target"]["kv_cache.K"]
    per_sample = [sample["targets"]["kv_cache.K"] for sample in samples]
    assert key["sample_count"] == 3

    curves = np.array([item["approximation"]["low_rank"]["frobenius_error"] for item in per_sample])
    low_rank = key["approximation"]["low_rank"]
    assert low_rank["frobenius_error"]["mean"] == pytest.approx(curves.mean(axis=0).tolist())
    assert low_rank["frobenius_error"]["std"] == pytest.approx(curves.std(axis=0).tolist())
    assert low_rank["frobenius_error"]["count"] == [3] * curves.shape[1]

    stable = np.array([item["model_summary"]["rank.stable"]["mean"] for item in per_sample])
    assert key["model_summary"]["rank.stable"]["mean"] == pytest.approx(stable.mean())

    trend = key["cross_layer_trends"]["stable_rank"]
    first_layer = [item["cross_layer_trends"]["stable_rank"][0]["mean"] for item in per_sample]
    assert trend[0]["layer"] == 0
    assert trend[0]["mean"] == pytest.approx(np.mean(first_layer))

    # Similarity matrices are averaged and the clustering is redone on the mean matrix.
    inter_layer = key["inter_layer_similarity"]
    matrices = np.array(
        [item["inter_layer_similarity"]["measures"]["cka"]["matrix"] for item in per_sample]
    )
    mean = matrices.mean(axis=0)
    np.testing.assert_allclose(inter_layer["measures"]["cka"]["matrix"], mean, rtol=1e-12)
    clustering = config.cross_layer.clustering
    expected = cluster_similarity(
        mean,
        method=clustering.method,
        linkage_method=clustering.linkage,
        select_k=clustering.select_k,
        fixed_k=clustering.fixed_k,
        seed=config.seed,
    )
    assert inter_layer["clustering"]["labels"] == list(expected["labels"])
    assert inter_layer["clustering"]["source"] == "mean similarity matrix"

    # Agreement is only defined between targets sharing a layer set (hidden_states adds
    # the embedding output as an extra layer).
    agreement = aggregates["cross_target"]["cluster_label_agreement"]
    assert set(agreement) == {"kv_cache.K|kv_cache.V"}


def test_aggregates_are_grouped_by_sequence_length() -> None:
    config, samples = _samples()
    by_length = aggregate_samples(samples, config)["by_sequence_length"]
    assert sorted(by_length) == ["16", "8"]
    assert by_length["8"]["sample_count"] == 2
    assert by_length["8"]["per_target"]["kv_cache.V"]["sample_count"] == 2
    curves = np.array(
        [
            sample["targets"]["kv_cache.V"]["approximation"]["quantization"]["sqnr_db"]
            for sample in samples[:2]
        ]
    )
    quantization = by_length["8"]["per_target"]["kv_cache.V"]["approximation"]["quantization"]
    assert quantization["sqnr_db"]["mean"] == pytest.approx(curves.mean(axis=0).tolist())
    assert by_length["16"]["per_target"]["kv_cache.V"]["sample_count"] == 1


def test_run_document_carries_schema_valid_aggregates(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    config = load_config(
        CONFIG_PATH,
        [
            "--output.dir",
            str(tmp_path),
            "--output.save_sidecar_npz",
            "false",
            "--targets.selected",
            "[kv_cache.K, kv_cache.V, hidden_states]",
            "--data.sequence_lengths",
            "[8, 12]",
            "--data.n_samples",
            "2",
        ],
    )
    output_path = pipeline_run.run_pipeline(config).output_path
    document = read(output_path)
    aggregates = document["aggregates"]
    assert aggregates["per_target"]["kv_cache.K"]["sample_count"] == 4
    assert {
        length: group["sample_count"] for length, group in aggregates["by_sequence_length"].items()
    } == {"8": 2, "12": 2}
    curves = np.array(
        [
            sample["targets"]["hidden_states"]["approximation"]["low_rank"]["frobenius_error"]
            for sample in document["samples"]
            if sample["sequence_length"] == 12
        ]
    )
    group = aggregates["by_sequence_length"]["12"]["per_target"]["hidden_states"]
    assert group["approximation"]["low_rank"]["frobenius_error"]["mean"] == pytest.approx(
        curves.mean(axis=0).tolist(),
        rel=1e-4,  # JSON floats are rounded by output precision
    )
    assert "kv_cache.K|kv_cache.V" in aggregates["cross_target"]["cluster_label_agreement"]

    # Figures show the clustering of the mean similarity matrix, not of the first sample.
    occurrences = select_targets(load_results([output_path]))["kv_cache.K"]
    figure_data = inter_layer_data(occurrences)
    longest = aggregates["by_sequence_length"]["12"]["per_target"]["kv_cache.K"]
    assert figure_data["clustering"] == longest["inter_layer_similarity"]["clustering"]


def test_whitened_curves_are_aggregated_on_the_low_rank_ranks() -> None:
    # Whitening blocks share the ranks of their low-rank block and do not repeat them: a
    # real Llama-3.2-1B run produced empty run-level whitened curves before this was handled.
    config = load_config(CONFIG_PATH)
    config.targets.selected = ["queries.Q", "kv_cache.K", "kv_cache.V"]
    config.approximation.low_rank.whiten = True
    config.approximation.attention_aware.enabled = False
    samples = []
    for seed in (3, 5):
        bundles = synthetic_bundles("golden", targets=config.targets.selected, seed=seed)
        samples.append({"sequence_length": 8, "targets": run(bundles, config)["targets"]})
    per_sample = [
        sample["targets"]["kv_cache.K"]["approximation"]["low_rank"] for sample in samples
    ]
    assert "ranks" not in per_sample[0]["whitening"]

    low_rank = aggregate_samples(samples, config)["per_target"]["kv_cache.K"]["approximation"][
        "low_rank"
    ]
    whitening = low_rank["whitening"]
    assert whitening["ranks"] == low_rank["ranks"] == per_sample[0]["ranks"]
    curves = np.array([item["whitening"]["frobenius_error"] for item in per_sample])
    assert whitening["frobenius_error"]["mean"] == pytest.approx(curves.mean(axis=0).tolist())
    assert whitening["frobenius_error"]["count"] == [2] * curves.shape[1]


def test_by_task_aggregates_only_for_runs_over_several_tasks() -> None:
    from tensor_spectra.analysis import run
    from tensor_spectra.analysis.aggregate import aggregate_samples
    from tensor_spectra.config import load_config
    from tensor_spectra.testing import synthetic_bundles

    config = load_config("tests/configs/tiny.yaml")
    config.targets.selected = ["kv_cache.K"]
    targets = run(synthetic_bundles("golden", targets=("kv_cache.K",)), config)["targets"]
    samples = [
        {"targets": targets, "sequence_length": 16, "task": task}
        for task in ("niah_single_1", "vt", "vt")
    ]
    aggregates = aggregate_samples(samples, config)
    assert set(aggregates["by_task"]) == {"niah_single_1", "vt"}
    assert aggregates["by_task"]["vt"]["sample_count"] == 2
    assert "kv_cache.K" in aggregates["by_task"]["vt"]["per_target"]
    assert "by_task" not in aggregate_samples(samples[1:], config)
    # A run configured over several tasks keeps by_task when only one task has samples left.
    config.data.task = ["niah_single_1", "vt"]
    assert set(aggregate_samples(samples[1:], config)["by_task"]) == {"vt"}
