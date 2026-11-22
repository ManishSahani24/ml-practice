"""Small helpers used across modules."""
from decimal import ROUND_DOWN, Decimal


def truncate(value, decimals=3):
    """Cut a number to `decimals` places WITHOUT rounding (e.g. 0.12379 -> 0.123).

    Use this when an answer must be "correct up to 3 decimal places without rounding off".
    """
    q = Decimal(1).scaleb(-decimals)
    return float(Decimal(str(float(value))).quantize(q, rounding=ROUND_DOWN))
