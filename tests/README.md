# Tests

A small set of tests that check that the main steps of the workflow run and give sensible output.
The whole suite runs on synthetic data in a few seconds.

## Running the tests

```shell
poetry install
poetry run pytest
```

GitHub Actions also runs the tests on every push and pull request (see `.github/workflows/tests.yml`).

## Shared setup (`conftest.py`)

- `SmallConfig`: the project `Config`, but with the years 2020–2024 only, so the tests run fast.
  This gives training data for 2020–2022, validation data for 2023 and test data for 2024.
- `raw_df`: synthetic turnover data for 60 units.
- `df_errors`: `raw_df` with accumulation errors added.
- `df_features`: `df_errors` with time features added.

The three datasets are built once and shared by all tests.

## `test_data.py`: data, errors, features and split

| Test | What it checks |
|---|---|
| `test_synthetic_data` | The synthetic data has the expected columns and number of rows, and no negative turnover. |
| `test_error_formulas` | The cumulative-sum and cascading errors give the expected values for a short example series. |
| `test_error_label_marks_changed_values` | The error label is 1 exactly on the rows where turnover was changed. |
| `test_same_seed_gives_same_errors` | The same seed gives the same errors. |
| `test_time_features` | The lag and month-to-month change features give the expected values for a short example series. |
| `test_split_is_temporal_and_has_no_labels` | The training data ends before the validation period, the test data starts at the test date, and neither the error label nor the original turnover is used as a feature. |

## `test_post_processing.py`: filtering of flagged runs

| Test | What it checks |
|---|---|
| `test_short_runs_removed_and_long_runs_truncated` | Runs of flagged months shorter than the minimum are removed, and runs longer than the maximum are cut. |
| `test_output_follows_input_row_order` | The filtered flags come back in the same row order as the input, also when the input is not sorted. |

## `test_models.py`: detection methods

| Test | What it checks |
|---|---|
| `test_lightgbm` | LightGBM trains and predicts 0/1 flags for every row in the test period. |
| `test_isolation_forest` | Isolation Forest runs and gives F1, precision and recall between 0 and 1 for the validation and test periods. |
| `test_hb_and_accumulation` | The HB method and the change-from-previous-period method are tuned on a small parameter grid and give F1, precision and recall between 0 and 1 for the validation and test periods. |
