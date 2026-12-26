import pytest

from app import validate


def test_validate_accepts_basic_dataframe_analysis():
    validate("result = df.head(3)")


def test_validate_rejects_imports():
    with pytest.raises(ValueError, match="Imports are not allowed"):
        validate("import os")


def test_validate_rejects_private_attribute_access():
    with pytest.raises(ValueError, match="Blocked for safety"):
        validate("result = df.__class__")


def test_validate_rejects_file_export_helpers():
    with pytest.raises(ValueError, match="Blocked for safety"):
        validate("df.to_csv('output.csv')")



def test_schema_text_includes_data_quality_details():
    import pandas as pd
    from app import schema_text

    df = pd.DataFrame({"sales": [10, None, 10], "region": ["east", "west", "east"]})
    summary = schema_text(df)

    assert "Duplicate rows: 1" in summary
    assert "missing=1 (33.3%)" in summary
    assert "distinct=2" in summary


def test_chat_context_includes_previous_successful_analysis():
    import pandas as pd
    from app import chat_context_messages

    df = pd.DataFrame({"sales": [10, 20, 30]})
    history = [
        {"q": "What is total sales?", "result": 60, "stdout": "", "error": None},
        {"q": "This failed", "result": None, "stdout": "", "error": "ValueError"},
    ]

    messages = chat_context_messages(df, "Which row is highest?", history)
    content = messages[0]["content"]

    assert "What is total sales?" in content
    assert "60" in content
    assert "This failed" not in content
    assert "Which row is highest?" in content


def test_format_result_for_context_limits_dataframe_rows():
    import pandas as pd
    from app import format_result_for_context

    result = format_result_for_context(pd.DataFrame({"value": range(20)}))

    assert "showing up to 10 rows" in result
    assert "0" in result



def test_dataset_analysis_context_includes_numeric_and_category_summaries():
    import pandas as pd
    from app import dataset_analysis_context

    df = pd.DataFrame({
        "revenue": [10, 20, 30],
        "region": ["north", "south", "north"],
    })
    context = dataset_analysis_context(df)

    assert "Numeric column summary" in context
    assert "revenue" in context
    assert "Most common categorical values" in context
    assert "north" in context


def test_analysis_evidence_contains_only_executed_step_details():
    import pandas as pd
    from app import format_analysis_evidence

    evidence = [{
        "intent": "Step 1",
        "code": "result = df['revenue'].sum()",
        "stdout": "Total: 60",
        "result": 60,
    }]
    rendered = format_analysis_evidence(evidence)

    assert "result = df['revenue'].sum()" in rendered
    assert "Total: 60" in rendered
    assert "60" in rendered


def test_business_analysis_guidance_mentions_time_and_group_checks():
    import pandas as pd
    from app import business_analysis_guidance

    df = pd.DataFrame({
        "order_date": pd.to_datetime(["2025-01-01", "2025-01-02"]),
        "revenue": [100, 150],
        "region": ["north", "south"],
    })
    guidance = business_analysis_guidance(df, "Why did revenue decline?")

    assert "order_date" in guidance
    assert "revenue" in guidance
    assert "region" in guidance
    assert "period completeness" in guidance
    assert "group sizes" in guidance
    assert "Why did revenue decline?" in guidance


def test_business_analysis_guidance_does_not_assume_time_column_exists():
    import pandas as pd
    from app import business_analysis_guidance

    guidance = business_analysis_guidance(
        pd.DataFrame({"score": [1, 2], "team": ["A", "B"]}),
        "Which team performs best?",
    )

    assert "Possible time columns" in guidance
    assert "[]" in guidance
    assert "Do not infer causes" in guidance

