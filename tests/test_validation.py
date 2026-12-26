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
