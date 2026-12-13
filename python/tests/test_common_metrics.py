import math

import numpy as np
import pytest

from common import metrics, stats


class TestErrorMetrics:
    def test_identical_arrays_have_zero_error(self):
        a = np.arange(10, dtype=np.float32)
        e = metrics.error_metrics(a, a.copy())
        assert e["mae"] == 0.0
        assert e["rmse"] == 0.0
        assert e["max_abs"] == 0.0

    def test_known_values(self):
        ref = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        out = np.array([1.0, -1.0, 2.0, 0.0], dtype=np.float32)
        e = metrics.error_metrics(out, ref)
        assert e["mae"] == pytest.approx(1.0)
        assert e["rmse"] == pytest.approx(math.sqrt(6 / 4))
        assert e["max_abs"] == pytest.approx(2.0)

    def test_shape_mismatch_but_same_size_is_compared_flat(self):
        ref = np.zeros((2, 3), dtype=np.float32)
        out = np.ones(6, dtype=np.float32)
        assert metrics.error_metrics(out, ref)["mae"] == pytest.approx(1.0)

    def test_size_mismatch_raises(self):
        with pytest.raises(ValueError):
            metrics.error_metrics(np.zeros(3), np.zeros(4))

    def test_computed_in_float64(self):
        ref = np.full(1000, 1e8, dtype=np.float32)
        out = ref + np.float32(8.0)
        assert metrics.error_metrics(out, ref)["mae"] == pytest.approx(8.0)

    def test_nan_in_output_is_reported(self):
        e = metrics.error_metrics(np.array([np.nan, 1.0]), np.array([0.0, 1.0]))
        assert e["has_nan"] is True
        assert math.isnan(e["mae"])

    def test_top1_agreement(self):
        ref = np.array([[0.1, 0.9, 0.0], [0.8, 0.1, 0.1]])
        out = np.array([[0.2, 0.7, 0.1], [0.1, 0.8, 0.1]])
        assert metrics.top1_agreement(out, ref) == pytest.approx(0.5)

    def test_cosine_similarity(self):
        a = np.array([1.0, 0.0])
        assert metrics.cosine_similarity(a, a) == pytest.approx(1.0)
        assert metrics.cosine_similarity(a, np.array([0.0, 1.0])) == pytest.approx(0.0)


class TestLatencyStats:
    def test_percentiles_match_numpy_linear(self):
        rng = np.random.default_rng(42)
        xs = rng.random(101) * 10
        s = stats.latency_stats(xs)
        assert s["p50"] == pytest.approx(np.percentile(xs, 50))
        assert s["p95"] == pytest.approx(np.percentile(xs, 95))
        assert s["p99"] == pytest.approx(np.percentile(xs, 99))
        assert s["mean"] == pytest.approx(xs.mean())
        assert s["n"] == 101

    def test_simple_values(self):
        s = stats.latency_stats([1, 2, 3, 4, 5])
        assert s["p50"] == 3
        assert s["min"] == 1
        assert s["max"] == 5
        assert s["std"] == pytest.approx(np.std([1, 2, 3, 4, 5], ddof=1))

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            stats.latency_stats([])

    def test_aggregate_trials_reports_mean_of_trial_means_and_pooled_percentiles(self):
        trials = [[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]]
        agg = stats.aggregate_trials(trials)
        assert agg["mean"] == pytest.approx(2.0)
        assert agg["trial_mean_std"] == pytest.approx(np.std([1.0, 3.0], ddof=1))
        assert agg["p50"] == pytest.approx(2.0)
        assert agg["n_trials"] == 2
        assert agg["n"] == 6
