"""Tests for clean(). Run from the repo root:  pytest -v tests/test_cleaning.py"""
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from cleaning import clean


@pytest.fixture
def tiny():
    # step 1: a few hand-made rows that contain each problem found in the raw data
    #   A, A : exact duplicate rows
    #   B    : age 0, lowercase "month-to-month"
    #   C    : negative monthly charge, "Electronic check " with a trailing space
    #   D    : brand-new customer (tenure 0) with no total_charges
    return pl.DataFrame({
        "customer_id": ["A", "A", "B", "C", "D"],
        "age": [40, 40, 0, 55, 30],
        "tenure_months": [10, 10, 5, 10, 0],
        "contract_type": ["One year", "One year", "month-to-month", "Two year", "Month-to-month"],
        "payment_method": ["Credit card", "Credit card", "Mailed check", "Electronic check ", "Bank transfer"],
        "monthly_charges": [50.0, 50.0, 70.0, -60.0, 80.0],
        "total_charges": [500.0, 500.0, 350.0, 600.0, None],
        "cancellation_reason": [None, None, "Price", None, "Moved"],
        "churn": [0, 0, 1, 0, 1],
    })


# step 2: one test per fix
def test_duplicates_removed(tiny):
    out = clean(tiny)
    assert out.height == 4
    assert out["customer_id"].to_list() == ["A", "B", "C", "D"]


def test_impossible_age_becomes_missing(tiny):
    out = clean(tiny)
    assert out.filter(pl.col("customer_id") == "B")["age"].item() is None
    assert out.filter(pl.col("customer_id") == "A")["age"].item() == 40


def test_negative_monthly_charge_flipped(tiny):
    out = clean(tiny)
    assert out.filter(pl.col("customer_id") == "C")["monthly_charges"].item() == 60.0
    assert (out["monthly_charges"] > 0).all()


def test_missing_total_for_new_customer_is_zero(tiny):
    out = clean(tiny)
    assert out.filter(pl.col("customer_id") == "D")["total_charges"].item() == 0.0
    assert out["total_charges"].null_count() == 0


def test_labels_standardized(tiny):
    out = clean(tiny)
    assert set(out["contract_type"].to_list()) == {"Month-to-month", "One year", "Two year"}
    assert "Electronic check" in out["payment_method"].to_list()
    assert "Electronic check " not in out["payment_method"].to_list()


def test_leaky_column_dropped(tiny):
    assert "cancellation_reason" not in clean(tiny).columns


# step 3: clean() does not modify its input
def test_input_not_modified(tiny):
    before = tiny.clone()
    clean(tiny)
    assert_frame_equal(tiny, before)
