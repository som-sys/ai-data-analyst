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
