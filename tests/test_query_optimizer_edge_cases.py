import pytest

from pdt.query_optimizer import QueryAnalysis, QueryOptimizer, QueryOptimizerError


def test_analyze_high_complexity_query():
    optimizer = QueryOptimizer()
    query = """
        SELECT * FROM a
        JOIN b ON a.id = b.a_id
        JOIN c ON a.id = c.a_id
        JOIN d ON a.id = d.a_id
        JOIN e ON a.id = e.a_id
        WHERE a.id IN (SELECT id FROM f)
        ORDER BY a.id
    """

    result = optimizer.analyze(query)

    assert result.join_count == 4
    assert result.estimated_complexity == "high"
    assert any("High join count" in warning for warning in result.warnings)
    assert any("ORDER BY" in suggestion for suggestion in result.suggestions)
    assert any("subqueries" in suggestion for suggestion in result.suggestions)


def test_analyze_group_by_and_medium_complexity():
    optimizer = QueryOptimizer()

    result = optimizer.analyze("SELECT * FROM users GROUP BY id")

    assert result.estimated_complexity == "medium"
    assert result.has_group_by is True
    assert any(
        "Filtering before aggregation" in suggestion
        for suggestion in result.suggestions
    )


def test_analyze_limit_prevents_full_scan_warning():
    optimizer = QueryOptimizer()

    result = optimizer.analyze("SELECT id FROM users LIMIT 10")

    assert result.has_limit is True
    assert not any("Full table scan" in warning for warning in result.warnings)


def test_extract_columns_with_alias_and_quotes():
    optimizer = QueryOptimizer()

    result = optimizer.analyze("SELECT `id` AS `user_id`, name FROM `users`")

    assert result.columns == ["user_id", "name"]
    assert result.tables == ["users"]


def test_analyze_query_without_select_or_from():
    optimizer = QueryOptimizer()

    result = optimizer.analyze("UPDATE users SET active = 1")
    report = optimizer.generate_report(result)

    assert result.columns == []
    assert "none detected" in report


def test_generate_report_rejects_invalid_analysis():
    optimizer = QueryOptimizer()

    with pytest.raises(QueryOptimizerError, match="Expected QueryAnalysis"):
        optimizer.generate_report("invalid")  # type: ignore[arg-type]


def test_generate_markdown_report_with_findings():
    optimizer = QueryOptimizer()
    analysis = optimizer.analyze("SELECT * FROM users")

    report = optimizer.generate_report(analysis, format="markdown")

    assert "# SQL Query Analysis" in report
    assert "## Warnings" in report
    assert "## Suggestions" in report
    assert "```sql" in report


def test_compare_queries_reports_all_difference_types():
    optimizer = QueryOptimizer()
    complex_query = """
        SELECT * FROM a
        JOIN b ON a.id = b.a_id
        JOIN c ON a.id = c.a_id
        JOIN d ON a.id = d.a_id
        JOIN e ON a.id = e.a_id
    """

    comparison = optimizer.compare_queries(
        complex_query,
        "SELECT id FROM different WHERE active = 1",
    )

    assert len(comparison["differences"]) == 4


def test_generate_reports_without_findings():
    optimizer = QueryOptimizer()
    analysis = QueryAnalysis(query="SELECT 1")

    text = optimizer.generate_report(analysis, format="text")
    markdown = optimizer.generate_report(analysis, format="markdown")

    assert "Warnings:" not in text
    assert "Suggestions:" not in text
    assert "none detected" in text
    assert "## Warnings" not in markdown
    assert "## Suggestions" not in markdown
