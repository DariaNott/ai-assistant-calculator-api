def add(a: float, b: float) -> float:
    return a + b


def subtract(a: float, b: float) -> float:
    return a - b


def multiply(a: float, b: float) -> float:
    return a * b

def divide(a: float, b: float) -> float:
    if b == 0:
        raise ValueError("Denominator cannot be zero.")
    return a / b


def percentage(value: float, percent: float) -> float:
    return (value * percent) / 100