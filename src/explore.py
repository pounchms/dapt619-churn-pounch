"""Part 2: what drives churn? Run from the repo root:  python src/explore.py"""
import polars as pl
from cleaning import clean, load_raw

pl.Config.set_tbl_rows(20)
df = clean(load_raw())

# step 1: churn rate by contract type (number of customers and churn rate per contract type)
by_contract = (
    df.group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("Churn rate by contract type")
print(by_contract)

# step 2: my question for the retention team:
#         "How much more likely is a customer on a month-to-month contract to cancel than a customer
#          on a one- or two-year contract?"  Answered overall, then within each tenure band
#         (tenure x contract), because new and long-time customers behave very differently.
is_m2m = pl.col("contract_type") == "Month-to-month"
m2m_vs_contract = [
    is_m2m.sum().alias("m2m_customers"),
    pl.col("churn").filter(is_m2m).mean().alias("m2m_churn"),
    (~is_m2m).sum().alias("contract_customers"),
    pl.col("churn").filter(~is_m2m).mean().alias("contract_churn"),
]
times_more_likely = (pl.col("m2m_churn") / pl.col("contract_churn")).round(1).alias("times_more_likely")
rounded = pl.col("m2m_churn", "contract_churn").round(3)

overall = df.select(m2m_vs_contract).with_columns(times_more_likely).with_columns(rounded)
print("\nMonth-to-month vs one/two-year contracts: how much more likely to churn? (all customers)")
print(overall)

by_tenure = (
    df.with_columns(
        pl.when(pl.col("tenure_months") <= 12).then(pl.lit("0-12"))
        .when(pl.col("tenure_months") <= 24).then(pl.lit("13-24"))
        .when(pl.col("tenure_months") <= 48).then(pl.lit("25-48"))
        .otherwise(pl.lit("49-72"))
        .alias("tenure_band")
    )
    .group_by("tenure_band")
    .agg(m2m_vs_contract)
    .with_columns(times_more_likely)
    .with_columns(rounded)
    .sort("tenure_band")
)
print("\nSame question within each tenure band (months)")
print(by_tenure)

# step 3: query 1 as a lazy query: start from pl.scan_csv(...), reuse the same clean(), then explain the plan
q = (
    clean(pl.scan_csv("data/raw/churn_raw.csv"))
    .group_by("contract_type")
    .agg(pl.len().alias("customers"), pl.col("churn").mean().round(3).alias("churn_rate"))
    .sort("churn_rate", descending=True)
)
print("\nLazy query plan (optimized):")
print(q.explain())
print("\nLazy result (should match the first table):")
print(q.collect())
