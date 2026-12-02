import polars as pl


def load_raw(path="data/raw/churn_raw.csv"):
    return pl.read_csv(path)


CONTRACT_LABELS = {"month-to-month": "Month-to-month", "one year": "One year", "two year": "Two year"}


def clean(df):
    """Return a cleaned copy of the raw data. Never modify the raw file.

    Works on a DataFrame or a LazyFrame (so explore.py can reuse it on pl.scan_csv).
    One step per row of the data issues table in the README.
    """
    return (
        df
        # issue 7: cancellation_reason is only filled in for churners -> target leakage, drop it
        .drop("cancellation_reason", strict=False)
        # issue 6: stray whitespace in labels ("Electronic check ")
        .with_columns(pl.col(pl.String).str.strip_chars())
        # issue 1: exact duplicate rows (every duplicated customer_id has identical rows) -> keep one
        .unique(subset="customer_id", keep="first", maintain_order=True)
        .with_columns(
            # issue 5: inconsistent capitalization ("month-to-month" vs "Month-to-month")
            pl.col("contract_type").str.to_lowercase().replace(CONTRACT_LABELS),
            # issue 2: age 0 (or anything under 18) is not a real age -> missing, imputed at training time
            pl.when(pl.col("age") < 18).then(pl.lit(None)).otherwise(pl.col("age")).alias("age"),
            # issue 3: negative monthly charges are sign errors (total ~= tenure * |monthly|) -> flip
            pl.col("monthly_charges").abs(),
            # issue 4: total_charges missing only for tenure 0 (never billed yet) -> 0
            pl.when(pl.col("total_charges").is_null() & (pl.col("tenure_months") == 0))
            .then(0.0)
            .otherwise(pl.col("total_charges"))
            .alias("total_charges"),
        )
    )
