import numpy as np

from ml.common.metrics import sensitivity_abnormal, specificity_normal
from ml.ecg.audit import overlap_count, uniqueness


def test_class5_sensitivity_uses_its_own_predictions():
    # The notebooks passed class-3 predictions into the class-5 sensitivity.
    pred_class3 = np.array([True, True, True])
    pred_class5 = np.array([False, False])
    assert sensitivity_abnormal(pred_class3) == 0.0
    assert sensitivity_abnormal(pred_class5) == 100.0
    assert specificity_normal(np.array([True, False, True])) == 100.0 * 2 / 3


def test_uniqueness_and_overlap():
    rows = np.array(
        [
            [1.0, 0.0],
            [1.0, 0.0],
            [2.0, 1.0],
        ]
    )
    other = np.array([[2.0, 1.0], [3.0, 0.0]])
    stats = uniqueness(rows, decimals=6)
    assert stats == {"rows": 3, "unique": 2, "extra_copies": 1}
    assert overlap_count(rows, other) == 1
