# Used Car Listings — EDA, Data Cleaning & Feature Engineering

## Working submission links
- **GitHub repository (main submission link):** https://github.com/SHARVESH-SE-07/USED_CAR_EDA
- **Task 1 — EDA notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/used_car_eda.ipynb
- **Task 2 — Data cleaning notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/data_cleaning_feature_engineering.ipynb
- **Task 2 — Reusable Python pipeline:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/cleaning_pipeline.py
- **Open Task 2 notebook in Google Colab:** https://colab.research.google.com/github/SHARVESH-SE-07/USED_CAR_EDA/blob/main/data_cleaning_feature_engineering.ipynb


This repository contains Task 1 (EDA) and Task 2 (data cleaning and feature engineering).

## Dataset
- Primary input: `used_car_listings.csv`, when supplied in the task files.
- Fallback: [Craigslist Cars & Trucks — Austin Reese (Kaggle)](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data).
- The Task 1 notebook documents the dataset as CC0 Public Domain; verify the current Kaggle licence page before redistribution.
- Geography: US vehicle listings; findings should not be generalized to India's used-car market.

## Task 2 files
- `data_cleaning_feature_engineering.ipynb` — complete Google Colab/Jupyter workflow.
- `cleaning_pipeline.py` — reusable cleaning, feature engineering, encoding, and scaling functions.
- `clean_used_cars.csv` — generated when the notebook is run.
- `used_cars_encoded_scaled.csv` — generated model-ready train and test features, target, and split label.
- `cleaning_log.csv` — generated row-count log.

## Cleaning decisions
1. Standardise column names and trim/lowercase categorical text to resolve inconsistent labels.
2. Remove exact duplicate rows because they repeat the same observation.
3. Convert price, year, and odometer to numeric values; malformed values become missing.
4. Treat non-positive prices, implausible vehicle years, and negative odometer values as invalid.
5. Drop rows with missing/invalid price because price is the modelling target. Other missing predictors are retained and imputed using training-set median (numeric) or most-frequent (categorical) values.
6. Potential numeric predictor outliers are capped using 1.5×IQR bounds learned from training data only; plausible extreme vehicles are retained and no rows are removed by this step. Clearly invalid values are marked missing. Numeric predictors are median-imputed and standard-scaled; categorical predictors are mode-imputed and one-hot encoded.

## Feature engineering
The pipeline creates applicable features including vehicle_age, age_group, mileage_per_year, model_text_length, listing_month, listing_year, and listing_weekday. Feature creation depends on source columns being available.

## Cleaning log
The notebook prints and saves the actual row counts at runtime. No row counts are hard-coded or fabricated.

| Step | Rows before | Rows after | Rows removed |
|---|---:|---:|---:|
| Standardise column names | Raw input count | Same as input | 0 |
| Remove exact duplicate rows | Calculated at runtime | Calculated at runtime | Calculated at runtime |
| Normalise categorical labels and whitespace | Calculated at runtime | Same row count | 0 |
| Convert numeric types and mark invalid values missing | Calculated at runtime | Same row count | 0 |
| Drop rows with missing/invalid target price | Calculated at runtime | Calculated at runtime | Calculated at runtime |
| Parse listing date | Calculated at runtime | Same row count | 0 |
| Create engineered features | Calculated at runtime | Same row count | 0 |
| IQR cap numeric predictor outliers (training-fitted) | Cleaned row count | Same as cleaned row count | 0 |

Open `cleaning_log.csv` after running the notebook to see the exact counts for your dataset.

## Avoiding data leakage
The notebook splits the cleaned data into train and test sets before learning IQR limits, imputers, one-hot encoders, or scalers. IQR clipping limits and all preprocessing statistics are learned from training predictors only. The test set is transformed using those training-fitted rules.

## Run in Google Colab
1. Open `data_cleaning_feature_engineering.ipynb` in Colab.
2. Upload `used_car_listings.csv` if your task supplied it. Otherwise, the notebook downloads the public Kaggle dataset.
3. Keep `cleaning_pipeline.py` in the same Colab working directory (upload it beside the notebook).
4. Select **Runtime → Run all**.
5. Download the generated CSV files and inspect the cleaning log.

## Dependencies
`pandas`, `numpy`, `scikit-learn`, and `kagglehub`.

## Task 1 — EDA
See `used_car_eda.ipynb` for exploratory analysis and visualizations.