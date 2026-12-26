import runpy
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

import pdt.cli as cli_module
from pdt.cli import cli


@pytest.fixture
def input_csv(tmp_path):
    path = tmp_path / "input.csv"
    path.write_text("value,other\n1,10\n2,20\n2,20\n,40\n", encoding="utf-8")
    return path


def test_cli_version():
    result = CliRunner().invoke(cli, ["--version"])

    assert result.exit_code == 0
    assert "1.0.0" in result.output


@pytest.mark.parametrize("output_format", ["csv", "xlsx", "parquet"])
def test_clean_exports_to_supported_formats(input_csv, tmp_path, output_format):
    output = tmp_path / f"cleaned.{output_format}"

    result = CliRunner().invoke(
        cli,
        [
            "clean",
            str(input_csv),
            "--columns",
            "value",
            "--output",
            str(output),
            "--format",
            output_format,
        ],
    )

    assert result.exit_code == 0, result.exception
    assert output.exists()
    assert "Saved cleaned data" in result.output


def test_clean_writes_csv_to_stdout(input_csv):
    result = CliRunner().invoke(
        cli,
        [
            "clean",
            str(input_csv),
            "--columns",
            "value",
        ],
    )

    assert result.exit_code == 0, result.exception
    assert "value,other" in result.output


@pytest.mark.parametrize("with_output", [False, True])
def test_detect_writes_flags(input_csv, tmp_path, with_output):
    args = [
        "detect",
        str(input_csv),
        "--columns",
        "value",
        "--method",
        "both",
    ]
    output = tmp_path / "flags.csv"
    if with_output:
        args.extend(["--output", str(output)])

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.exception
    if with_output:
        assert output.exists()
    else:
        assert "value_iqr_anomaly" in result.output


@pytest.mark.parametrize("with_output", [False, True])
def test_report_generates_markdown(input_csv, tmp_path, with_output):
    args = ["report", str(input_csv), "--format", "markdown"]
    output = tmp_path / "report.md"
    if with_output:
        args.extend(["--output", str(output)])

    result = CliRunner().invoke(cli, args)

    assert result.exit_code == 0, result.exception
    if with_output:
        assert "# Data Analysis Report" in output.read_text(encoding="utf-8")
    else:
        assert "# Data Analysis Report" in result.output


@pytest.mark.parametrize("output_format", ["text", "markdown"])
def test_analyze_supports_both_formats(output_format):
    result = CliRunner().invoke(
        cli,
        [
            "analyze",
            "SELECT * FROM users",
            "--format",
            output_format,
        ],
    )

    assert result.exit_code == 0, result.exception
    assert "SQL Query Analysis" in result.output


def test_cli_main_guard(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["pdt", "--version"])

    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(Path(cli_module.__file__), run_name="__main__")

    assert exc_info.value.code == 0
