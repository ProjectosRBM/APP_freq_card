import math

from ml.common.features import hrv_features, mean_bpm, pnn50, rmssd, sdnn


def test_two_interval_hrv_matches_hand_calculation():
    rr = [0.8, 1.0]
    assert math.isclose(sdnn(rr), math.sqrt(0.02), abs_tol=1e-12)
    assert math.isclose(rmssd(rr), 0.2, abs_tol=1e-12)
    assert pnn50(rr) == 100.0
    assert math.isclose(mean_bpm(rr), 67.5, abs_tol=1e-12)
    features = hrv_features(rr)
    assert math.isclose(features["rmssd_ms"], 200.0, abs_tol=1e-9)


def test_identical_rr_has_zero_variability():
    features = hrv_features([1.0, 1.0, 1.0])
    assert features["sdnn_s"] == 0.0
    assert features["rmssd_s"] == 0.0
    assert features["pnn50"] == 0.0
    assert features["mean_bpm"] == 60.0


def test_short_series_returns_none():
    assert sdnn([0.8]) is None
    assert rmssd([0.8]) is None
    assert pnn50([]) is None
    assert mean_bpm([]) is None
