import numpy as np

from ml.rhythm.windows import bpm_1hz, extract_bpm_windows, extract_rr_windows


def test_rr_windows_label_normal_and_ventricular():
    times = [0.0, 1.0, 2.0, 3.0, 4.0]
    symbols = ["N", "N", "N", "V", "N"]
    windows = extract_rr_windows(times, symbols, window=2, stride=1, record_id="toy")
    assert [item["normal"] for item in windows] == [True, False, False]
    assert np.allclose(windows[0]["values"], [1.0, 1.0])
    assert windows[0]["record_id"] == "toy"


def test_rr_window_rejects_impossible_intervals():
    times = [0.0, 0.1, 0.2, 0.3]
    symbols = ["N", "N", "N", "N"]
    assert extract_rr_windows(times, symbols, window=2, stride=1) == []


def test_bpm_midpoint_is_sixty_for_one_second_rr():
    times = [0.0, 1.0, 2.0, 3.0]
    symbols = ["N", "N", "N", "N"]
    bpm, normal = bpm_1hz(times, symbols)
    assert np.allclose(bpm, [60.0, 60.0, 60.0])
    assert normal.tolist() == [True, True, True]


def test_bpm_window_marks_ventricular_stretch():
    times = list(np.arange(0, 15, 1.0))
    symbols = ["N"] * len(times)
    cursor = times[-1]
    extra = []
    for _ in range(40):
        cursor += 0.5
        extra.append(cursor)
    times = times + extra
    symbols = symbols + ["V"] * len(extra)
    windows = extract_bpm_windows(times, symbols, window=10, stride=10, record_id="mix")
    assert any(item["normal"] for item in windows)
    assert any(not item["normal"] for item in windows)
