import pandas as pd
import pytest

from pdt.report_generator import ReportGenerator, ReportGeneratorError


def test_constructor_rejects_non_dataframe():
    with pytest.raises(ReportGeneratorError, match="Expected pandas DataFrame"):
        ReportGenerator([1, 2, 3])


def test_constructor_rejects_empty_dataframe():
    with pytest.raises(ReportGeneratorError, match="empty"):
        ReportGenerator(pd.DataFrame())


def test_constructor_rejects_blank_title():
    with pytest.raises(ReportGeneratorError, match="title"):
        ReportGenerator(pd.DataFrame({"A": [1]}), title="   ")


def test_data_property_returns_copy():
    generator = ReportGenerator(pd.DataFrame({"A": [1]}))

    data = generator.data
    data.loc[0, "A"] = 99

    assert generator.data.loc[0, "A"] == 1


def test_generate_rejects_negative_sample_rows():
    generator = ReportGenerator(pd.DataFrame({"A": [1]}))

    with pytest.raises(ReportGeneratorError, match="non-negative"):
        generator.generate(sample_rows=-1)


def test_generate_can_disable_optional_sections():
    generator = ReportGenerator(pd.DataFrame({"A": [1]}))

    report = generator.generate(
        include_stats=False,
        include_missing=False,
        include_sample=True,
        sample_rows=0,
    )

    assert "Overview" in report
    assert "Descriptive Statistics" not in report
    assert "Missing Values" not in report
    assert "Sample Data" not in report


@pytest.mark.parametrize("output_format", ["text", "markdown"])
def test_generate_with_missing_values(output_format):
    generator = ReportGenerator(pd.DataFrame({"A": [1, None], "B": ["x", "y"]}))

    report = generator.generate(format=output_format)

    assert "Missing Values" in report
    assert "50.0%" in report


def test_generate_without_numeric_columns():
    generator = ReportGenerator(pd.DataFrame({"A": ["x", "y"]}))

    report = generator.generate(format="text")

    assert "No numeric columns available" in report


@pytest.mark.parametrize("output_format", ["text", "markdown"])
def test_generate_with_sample_data(output_format):
    generator = ReportGenerator(pd.DataFrame({"A": [1, 2, 3]}), title=" Sample ")

    report = generator.generate(
        format=output_format,
        include_sample=True,
        sample_rows=2,
    )

    assert "Sample Data" in report
    assert "1" in report
    assert "3" not in report.split("Sample Data", 1)[1]
    assert generator.title == "Sample"


def test_save_wraps_os_errors(monkeypatch, tmp_path):
    generator = ReportGenerator(pd.DataFrame({"A": [1]}))

    def fail_write(*args, **kwargs):
        raise OSError("read-only filesystem")

    monkeypatch.setattr("pdt.report_generator.Path.write_text", fail_write)

    with pytest.raises(ReportGeneratorError, match="Failed to write report"):
        generator.save(tmp_path / "report.md")
