import pytest
from app.tools.functions import add, subtract, multiply, divide, percentage


def test_add():
    assert add(10, 5) == 15


def test_subtract():
    assert subtract(10, 5) == 5

def test_subtract_negative_result():
    assert subtract(5, 10) == -5

def test_multiply():
    assert multiply(10, 5) == 50


def test_divide():
    assert divide(10, 5) == 2


def test_divide_with_decimal():
    assert divide(7, 2) == pytest.approx(3.5)


def test_divide_by_zero():
    with pytest.raises(ValueError):
        divide(10, 0)


def test_percentage():
    assert percentage(500, 20) == 100
    assert percentage(200, 0) == 0

def test_percentage_with_decimal():
    assert percentage(250, 12.5) == pytest.approx(31.25)


def test_percentage_with_negative_value():
    assert percentage(-200, 10) == -20