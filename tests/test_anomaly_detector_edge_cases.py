import numpy as np
import pandas as pd
import pytest

from pdt.anomaly_detector import AnomalyDetector, AnomalyDetectorError


def test_constructor_rejects_non_dataframe():
    with pytest.raises(AnomalyDetectorError, match="Expected pandas DataFrame"):
        AnomalyDetector([1, 2, 3])


def test_constructor_rejects_empty_dataframe():
    with pytest.raises(AnomalyDetectorError, match="empty"):
        AnomalyDetector(pd.DataFrame())


@pytest.mark.parametrize("kwargs", [{"iqr_multiplier": 0}, {"zscore_threshold": 0}])
def test_constructor_rejects_non_positive_parameters(kwargs):
    with pytest.raises(AnomalyDetectorError, match="must be positive"):
        AnomalyDetector(pd.DataFrame({"A": [1, 2]}), **kwargs)


def test_data_and_results_are_defensive_copies():
    detector = AnomalyDetector(pd.DataFrame({"A": [1, 2, 3]}))

    data = detector.data
    data.loc[0, "A"] = 99
    assert detector.data.loc[0, "A"] == 1
    assert detector.results is None

    detector.detect(method="iqr")
    results = detector.results
    results.loc[0, "A_iqr_anomaly"] = True
    assert not detector.results.loc[0, "A_iqr_anomaly"]


def test_detect_handles_empty_and_single_value_columns():
    detector = AnomalyDetector(
        pd.DataFrame(
            {
                "empty": [np.nan, np.nan],
                "single": [1.0, np.nan],
            }
        )
    )

    flags = detector.detect(columns=["empty", "single"], method="both")

    assert not flags.any().any()


def test_get_summary_before_detect_raises():
    detector = AnomalyDetector(pd.DataFrame({"A": [1, 2]}))

    with pytest.raises(AnomalyDetectorError, match="Call detect"):
        detector.get_summary()


def test_get_anomaly_rows_with_iqr_method():
    detector = AnomalyDetector(pd.DataFrame({"A": [1, 2, 3, 4, 100]}))

    rows = detector.get_anomaly_rows(method="iqr")

    assert rows["A"].tolist() == [100]


def test_detect_missing_column_raises():
    detector = AnomalyDetector(pd.DataFrame({"A": [1, 2]}))

    with pytest.raises(AnomalyDetectorError, match="Columns not found"):
        detector.detect(columns=["missing"])


def test_detect_non_numeric_column_raises():
    detector = AnomalyDetector(pd.DataFrame({"A": ["x", "y"]}))

    with pytest.raises(AnomalyDetectorError, match="Non-numeric"):
        detector.detect(columns=["A"])


def test_get_anomaly_rows_with_no_selected_columns():
    detector = AnomalyDetector(pd.DataFrame({"A": [1, 2]}))

    rows = detector.get_anomaly_rows(columns=[], method="iqr")

    assert rows.empty
