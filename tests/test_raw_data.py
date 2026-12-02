"""What should the raw data look like? Run from the repo root:  pytest -v tests/test_raw_data.py

These tests describe what the data SHOULD look like. Several fail on the raw file on purpose:
each failure is a data problem listed in the README (clean() fixes them).
"""
import polars as pl
import pytest
from cleaning import load_raw

EXPECTED_LABELS = {
    "gender": {"Male", "Female"},
    "contract_type": {"Month-to-month", "One year", "Two year"},
    "payment_method": {"Electronic check", "Mailed check", "Bank transfer", "Credit card"},
    "paperless_billing": {"Yes", "No"},
    "internet_service": {"DSL", "Fiber optic", "No"},
    "phone_service": {"Yes", "No"},
    "online_security": {"Yes", "No", "No internet service"},
    "tech_support": {"Yes", "No", "No internet service"},
}


@pytest.fixture(scope="module")
def raw():
    return load_raw()


# example 1: a test that passes
def test_churn_is_binary(raw):
    assert set(raw["churn"].unique()) <= {0, 1}


# example 2: a test that fails, and says how badly in its message
def test_customer_id_unique(raw):
    n = raw["customer_id"].is_duplicated().sum()
    assert n == 0, f"{n} rows share a customer_id"


# step 1: ages are plausible (adult customers, nobody over 100)
def test_age_is_plausible(raw):
    bad = raw.filter(~pl.col("age").is_between(18, 100))
    assert bad.height == 0, f"{bad.height} rows have an age outside 18-100 (values: {sorted(bad['age'].unique().to_list())})"


# step 2: charges make sense
def test_monthly_charges_positive(raw):
    n = (raw["monthly_charges"] <= 0).sum()
    assert n == 0, f"{n} rows have monthly_charges <= 0"


def test_total_charges_not_missing(raw):
    n = raw["total_charges"].null_count()
    assert n == 0, f"{n} rows have no total_charges"


def test_total_charges_match_tenure_times_monthly(raw):
    # total should be roughly tenure x monthly (within 10%); uses |monthly| to check the size of the bill
    ratio = (
        raw.filter(pl.col("tenure_months") > 0, pl.col("total_charges").is_not_null())
        .select(pl.col("total_charges") / (pl.col("tenure_months") * pl.col("monthly_charges").abs()))
        .to_series()
    )
    n = (~ratio.is_between(0.9, 1.1)).sum()
    assert n == 0, f"{n} rows have total_charges far from tenure x monthly_charges"


def test_tenure_in_range(raw):
    assert raw["tenure_months"].is_between(0, 72).all()


# step 3: category columns only contain the labels we expect
@pytest.mark.parametrize("column", list(EXPECTED_LABELS))
def test_category_labels(raw, column):
    is_expected = raw[column].is_in(list(EXPECTED_LABELS[column]))
    unexpected = set(raw.filter(~is_expected)[column].to_list())
    assert is_expected.all(), f"{(~is_expected).sum()} rows have unexpected {column} labels: {unexpected!r}"


# step 4: my own ideas
def test_no_internet_means_no_internet_addons(raw):
    # "No internet service" in the add-on columns should happen exactly when internet_service is "No"
    for col in ["online_security", "tech_support"]:
        mismatch = raw.filter((pl.col("internet_service") == "No") != (pl.col(col) == "No internet service"))
        assert mismatch.height == 0, f"{mismatch.height} rows: {col} disagrees with internet_service"


def test_no_column_gives_away_the_target(raw):
    # a feature that is filled in exactly when churn == 1 is only known AFTER the customer leaves (leakage)
    for col in raw.columns:
        if col in ("customer_id", "churn"):
            continue
        filled = raw[col].is_not_null()
        assert not (filled == (raw["churn"] == 1)).all(), f"{col} is filled in exactly for the churners (target leakage)"
