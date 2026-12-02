# Customer churn: Matt Pounch

DAPT 619 · Fall 2026 homework. Instructions: `class-material/HW_instructions.md` in the course repo.

## How to run

Built and tested with Python 3.13 in a `venv` environment (all packages install fine on 3.13).

```bash
git clone https://github.com/pounchms/dapt619-churn-pounch.git
cd dapt619-churn-pounch
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash; on Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
pytest -v
python src/explore.py              # Part 2 tables and lazy query plan
python src/train.py                # Part 3 model comparison (optional: the saved model is already in models/)
python src/app.py                  # Part 4 app, then open http://127.0.0.1:7860
```

The saved model (`models/churn_model.joblib`) is committed, so the tests and the app run without retraining. `train.py` downloads TabICL's checkpoint (about 110 MB) from Hugging Face the first time it runs.

Expected: `7 failed, 17 passed`. The 7 tests in `tests/test_raw_data.py` that check for the problems below **fail** on the raw file (one per issue):

- `test_customer_id_unique` (issue 1)
- `test_age_is_plausible` (issue 2)
- `test_monthly_charges_positive` (issue 3)
- `test_total_charges_not_missing` (issue 4)
- `test_category_labels[contract_type]` (issue 5)
- `test_category_labels[payment_method]` (issue 6)
- `test_no_column_gives_away_the_target` (issue 7)

Every test in `tests/test_cleaning.py` passes.

## 1. Data issues

The raw file has 3,020 rows and 15 columns. After `clean()` it has 3,000 rows (one per customer) and 14 columns.

| # | Problem | Rows affected | How you found it | What you did about it, and why |
|---|---|---|---|---|
| 1 | Duplicate rows: 20 `customer_id`s appear twice, and each pair is identical in every column | 40 rows (20 extra copies) | `test_customer_id_unique` | Kept the first copy of each `customer_id` (20 rows removed). Why: I wasn't able to speak directy with whomever maintains the data, so I had to make the assumption that the dataset's intention is one row per customer. A legitimate second row would usually differ somewhere, and these rows were exact copies in all 15 columns, and the extras were scattered throughout the file, so it didn't seem to be a targeted group. Keeping them would have thrown off our churn rates and training.|
| 2 | Impossible age: `age = 0` (every other age is 18–80) | 35 | `test_age_is_plausible` | Set age to missing for anything under 18, then filled it with the median age inside the model pipeline, learned from the training folds only. Why: Felt safe to assume the company wasn't actually billing 0 year olds. |
| 3 | Negative `monthly_charges` (−25.08 to −109.26) | 4 | `test_monthly_charges_positive`. On these rows `total_charges` ≈ `tenure_months` × \|`monthly_charges`\| (within 1–5%), which `test_total_charges_match_tenure_times_monthly` also checks | Flipped the sign to positive. Why: I first thought these could have been legitimate credits, but for all four rows total charges = tenure_months x the value with the minus sign removed. And four unrelated credits that each cmae out to exactly that customer's usual monthly rate would be a hell of a coincidence. |
| 4 | Missing `total_charges`, all on customers with `tenure_months = 0` | 42 | `test_total_charges_not_missing`. Every missing row has tenure 0 | Set `total_charges` to 0. Why: If I left these null, the model would fill them with the median, these customers haven't been billed yet so $0 is the true value.  |
| 5 | Inconsistent label: `"month-to-month"` next to `"Month-to-month"` in `contract_type` | 40 | `test_category_labels[contract_type]` | Standardized to `"Month-to-month"`. Why: It's clearly the same label, leaving it would split the group into two. |
| 6 | Trailing space: `"Electronic check "` next to `"Electronic check"` in `payment_method` | 31 | `test_category_labels[payment_method]` | Stripped leading/trailing whitespace from every text column. Why: Similar to 5, the trailing space would have created a second category. |
| 7 | Target leakage: `cancellation_reason` is filled in for exactly the 877 churners and empty for all 2,143 non-churners | All 3,020 (one column) | `test_no_column_gives_away_the_target` | Dropped the column in `clean()`. Why: Dropped so no model or downstream step can use it by accident and perfectly predict churn. |

Final `pytest -v` output (failure tracebacks trimmed; the short summary at the end lists each failure's message):

```
============================= test session starts =============================
platform win32 -- Python 3.13.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\mattp\venvs\churn\Scripts\python.exe
cachedir: .pytest_cache
configfile: pyproject.toml
plugins: anyio-4.16.0
collected 24 items

tests/test_cleaning.py::test_duplicates_removed PASSED                   [  4%]
tests/test_cleaning.py::test_impossible_age_becomes_missing PASSED       [  8%]
tests/test_cleaning.py::test_negative_monthly_charge_flipped PASSED      [ 12%]
tests/test_cleaning.py::test_missing_total_for_new_customer_is_zero PASSED [ 16%]
tests/test_cleaning.py::test_labels_standardized PASSED                  [ 20%]
tests/test_cleaning.py::test_leaky_column_dropped PASSED                 [ 25%]
tests/test_cleaning.py::test_input_not_modified PASSED                   [ 29%]
tests/test_raw_data.py::test_churn_is_binary PASSED                      [ 33%]
tests/test_raw_data.py::test_customer_id_unique FAILED                   [ 37%]
tests/test_raw_data.py::test_age_is_plausible FAILED                     [ 41%]
tests/test_raw_data.py::test_monthly_charges_positive FAILED             [ 45%]
tests/test_raw_data.py::test_total_charges_not_missing FAILED            [ 50%]
tests/test_raw_data.py::test_total_charges_match_tenure_times_monthly PASSED [ 54%]
tests/test_raw_data.py::test_tenure_in_range PASSED                      [ 58%]
tests/test_raw_data.py::test_category_labels[gender] PASSED              [ 62%]
tests/test_raw_data.py::test_category_labels[contract_type] FAILED       [ 66%]
tests/test_raw_data.py::test_category_labels[payment_method] FAILED      [ 70%]
tests/test_raw_data.py::test_category_labels[paperless_billing] PASSED   [ 75%]
tests/test_raw_data.py::test_category_labels[internet_service] PASSED    [ 79%]
tests/test_raw_data.py::test_category_labels[phone_service] PASSED       [ 83%]
tests/test_raw_data.py::test_category_labels[online_security] PASSED     [ 87%]
tests/test_raw_data.py::test_category_labels[tech_support] PASSED        [ 91%]
tests/test_raw_data.py::test_no_internet_means_no_internet_addons PASSED [ 95%]
tests/test_raw_data.py::test_no_column_gives_away_the_target FAILED      [100%]

=========================== short test summary info ===========================
FAILED tests/test_raw_data.py::test_customer_id_unique - AssertionError: 40 rows share a customer_id
FAILED tests/test_raw_data.py::test_age_is_plausible - AssertionError: 35 rows have an age outside 18-100 (values: [0])
FAILED tests/test_raw_data.py::test_monthly_charges_positive - AssertionError: 4 rows have monthly_charges <= 0
FAILED tests/test_raw_data.py::test_total_charges_not_missing - AssertionError: 42 rows have no total_charges
FAILED tests/test_raw_data.py::test_category_labels[contract_type] - AssertionError: 40 rows have unexpected contract_type labels: {'month-to-month'}
FAILED tests/test_raw_data.py::test_category_labels[payment_method] - AssertionError: 31 rows have unexpected payment_method labels: {'Electronic check '}
FAILED tests/test_raw_data.py::test_no_column_gives_away_the_target - AssertionError: cancellation_reason is filled in exactly for the churners (target leakage)
======================== 7 failed, 17 passed in 0.53s =========================
```

## 2. What drives churn?

All tables come from `python src/explore.py` (Polars, on the cleaned data, 3,000 customers).

### Churn rate by contract type

| contract_type | customers | churn_rate |
|---|---:|---:|
| Month-to-month | 1638 | 0.439 |
| One year | 742 | 0.148 |
| Two year | 620 | 0.069 |

### My question: How much more likely is a customer on a month-to-month contract to cancel than a customer on a one- or two-year contract?

All customers:

| m2m_customers | m2m_churn | contract_customers | contract_churn | times_more_likely |
|---:|---:|---:|---:|---:|
| 1638 | 0.439 | 1362 | 0.112 | 3.9 |

The same comparison within each tenure band (months):

| tenure_band | m2m_customers | m2m_churn | contract_customers | contract_churn | times_more_likely |
|---|---:|---:|---:|---:|---:|
| 0-12 | 308 | 0.688 | 239 | 0.280 | 2.5 |
| 13-24 | 265 | 0.415 | 242 | 0.124 | 3.3 |
| 25-48 | 535 | 0.406 | 438 | 0.073 | 5.6 |
| 49-72 | 530 | 0.340 | 443 | 0.054 | 6.3 |

Takeaway for the retention team: New customers churn the most, whatever their contract. Moving m2m customers onto yearly/multi year contracts looks like the biggest opportunity.

### Lazy query plan

The churn-by-contract query, rewritten lazily: `clean(pl.scan_csv("data/raw/churn_raw.csv")).group_by("contract_type").agg(...).sort(...)`, then `print(q.explain())`:

```
SORT BY [descending: [true]] [col("churn_rate")]
  AGGREGATE[maintain_order: false]
    [len().alias("customers"), col("churn").mean().round().alias("churn_rate")] BY [col("contract_type")]
    FROM
     WITH_COLUMNS:
     [col("contract_type").str.to_lowercase().replace([["month-to-month", "one year", "two year"], ["Month-to-month", "One year", "Two year"]])]
      simple π 2/2 ["contract_type", "churn"]
        UNIQUE[maintain_order: false, keep_strategy: First] BY Some(["customer_id"])
          simple π 3/3 ["contract_type", "churn", ... 1 other column]
             WITH_COLUMNS:
             [col("customer_id").str.strip_chars([null]), col("contract_type").str.strip_chars([null])]
              Csv SCAN [data/raw/churn_raw.csv]
              PROJECT 3/15 COLUMNS
              ESTIMATED ROWS: 2482
```

What Polars optimized: through projection pushdown, Polars read only the 3 of 15 columns the query needs (`customer_id`, `contract_type`, `churn`; see `PROJECT 3/15 COLUMNS`) and skipped every cleaning step on the columns it never uses. The lazy result matches the eager table above.

## 3. Model comparison

`python src/train.py`: 3,000 customers, 26 features after one-hot encoding, churn rate 29.1%. 3-fold `StratifiedKFold(shuffle=True, random_state=314)`, scored by ROC AUC. Each model is a pipeline that starts with a median imputer (for the 35 missing ages), so nothing is learned from the held-out fold. Logistic regression also standardizes the features. All three ran locally (TabICL did not need Colab). Times are for the full 3-fold CV, from a second run after TabICL's checkpoint was cached.

| Model | CV AUC (mean ± sd) | Time |
|---|---|---|
| Logistic regression | 0.832 ± 0.002 | 0.1 s |
| Gradient boosting (`HistGradientBoostingClassifier`) | 0.809 ± 0.004 | 0.6 s |
| TabICL (`TabICLClassifier`) | 0.839 ± 0.006 | 54.2 s |

I would recommend the logistic regression model in this case. Despite narrowly losing to TabICL on AUC (they're virtually tied), logistic regression wins on every other metric that would be meaningful in a business context. Logistic regressoin is instant, can run on the oldest laptop in the offce, gives each feature a coefficient- so the team can see which features make a customer more or less risky, and retraining takes under a second. TabICL costs more in hardware, setup size, wait time on every prediction (especially as the customer history grows), and doesn't offer any explainabilty to the team. The gap between those two models and gradient boosting in AUC is large enough to eliminate gradient boosting first.   

Saved model: logistic regression, fit on all 3,000 customers, in `models/churn_model.joblib` with its 26 feature columns.

## 4. App

`python src/app.py`: the retention team enters a customer's details and gets a churn probability from the saved model. Monthly charges that are missing, zero, negative, or over $500 show an error message instead of a prediction.

![A prediction](screenshots/prediction.png)
![The error message for bad input](screenshots/error.png)
