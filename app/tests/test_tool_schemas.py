import pytest
from pydantic import ValidationError

from app.tools.schemas import (
    AddArguments,
    DivideArguments,
    PercentageArguments,
)


def test_add_arguments_valid():
    args = AddArguments.model_validate({
        "a": 10,
        "b": 20
    })

    assert args.a == 10.0
    assert args.b == 20.0


def test_add_arguments_rejects_invalid_type():
    with pytest.raises(ValidationError):
        AddArguments.model_validate({
            "a": 10,
            "b": "hello"
        })


def test_add_arguments_rejects_extra_fields():
    with pytest.raises(ValidationError):
        AddArguments.model_validate({
            "a": 10,
            "b": 20,
            "c": 30
        })


def test_divide_arguments_valid():
    args = DivideArguments.model_validate({
        "a": 10,
        "b": 2
    })

    assert args.a == 10.0
    assert args.b == 2.0


def test_percentage_arguments_valid():
    args = PercentageArguments.model_validate({
        "value": 500,
        "percent": 20
    })

    assert args.value == 500.0
    assert args.percent == 20.0