import numpy as np
import pandas as pd
import pytest

from pdt.data_cleaner import DataCleaner, DataCleanerError


def test_constructor_empty_dataframe():
    with pytest.raises(DataCleanerError, match="empty"):
        DataCleaner(pd.DataFrame())


def test_data_property_returns_copy():
    cleaner = DataCleaner(pd.DataFrame({"A": [1, 2]}))

    returned = cleaner.data
    returned.loc[0, "A"] = 99

    assert cleaner.data.loc[0, "A"] == 1


def test_handle_missing_values_median_non_numeric_raises():
    cleaner = DataCleaner(pd.DataFrame({"A": ["a", None]}))

    with pytest.raises(DataCleanerError, match="not numeric"):
        cleaner.handle_missing_values(strategy="median")


def test_handle_missing_values_all_missing_with_fill_value():
    cleaner = DataCleaner(pd.DataFrame({"A": [np.nan, np.nan]}))

    result = cleaner.handle_missing_values(strategy="mode", fill_value=0)

    assert result["A"].tolist() == [0, 0]


def test_handle_missing_values_all_missing_without_fill_value_raises():
    cleaner = DataCleaner(pd.DataFrame({"A": [np.nan, np.nan]}))

    with pytest.raises(DataCleanerError, match="no mode"):
        cleaner.handle_missing_values(strategy="mode")


def test_remove_duplicates_invalid_keep():
    cleaner = DataCleaner(pd.DataFrame({"A": [1, 1]}))

    with pytest.raises(DataCleanerError, match="Invalid keep"):
        cleaner.remove_duplicates(keep="invalid")  # type: ignore[arg-type]


def test_remove_duplicates_with_subset():
    cleaner = DataCleaner(pd.DataFrame({"A": [1, 1, 2], "B": ["x", "y", "z"]}))

    result = cleaner.remove_duplicates(subset=["A"])

    assert result["A"].tolist() == [1, 2]


def test_convert_types_empty_map_raises():
    cleaner = DataCleaner(pd.DataFrame({"A": [1]}))

    with pytest.raises(DataCleanerError, match="must not be empty"):
        cleaner.convert_types({})


def test_convert_types_additional_dtypes():
    cleaner = DataCleaner(
        pd.DataFrame(
            {
                "category": ["a", "b"],
                "flag": [1, 0],
                "text": [1, 2],
                "small": [1, 2],
            }
        )
    )

    result = cleaner.convert_types(
        {
            "category": "category",
            "flag": "bool",
            "text": "str",
            "small": "int8",
        }
    )

    assert isinstance(result["category"].dtype, pd.CategoricalDtype)
    assert result["flag"].dtype == bool
    assert result["text"].tolist() == ["1", "2"]
    assert result["small"].dtype == np.dtype("int8")


def test_resolve_columns_missing_raises():
    cleaner = DataCleaner(pd.DataFrame({"A": [1]}))

    with pytest.raises(DataCleanerError, match="Columns not found"):
        cleaner.handle_missing_values(columns=["missing"])


@pytest.mark.parametrize("exporter", ["to_excel", "to_csv", "to_parquet"])
def test_export_errors_are_wrapped(monkeypatch, tmp_path, exporter):
    cleaner = DataCleaner(pd.DataFrame({"A": [1]}))

    def fail_export(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(pd.DataFrame, exporter, fail_export)

    with pytest.raises(DataCleanerError, match="Failed to write"):
        getattr(cleaner, exporter)(tmp_path / "output")
