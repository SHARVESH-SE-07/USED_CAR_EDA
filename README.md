# Data Science Internship — Tasks 1 to 3

## Working submission links
- **GitHub repository (main submission link):** https://github.com/SHARVESH-SE-07/USED_CAR_EDA
- **Task 1 — EDA notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/used_car_eda.ipynb
- **Task 2 — Data cleaning notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/data_cleaning_feature_engineering.ipynb
- **Task 2 — Reusable Python pipeline:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/cleaning_pipeline.py
- **Task 3 — A/B test analysis notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/task3_ab_test_analysis.ipynb
- **Open Task 3 notebook in Google Colab:** https://colab.research.google.com/github/SHARVESH-SE-07/USED_CAR_EDA/blob/main/task3_ab_test_analysis.ipynb
- **Open Task 2 notebook in Google Colab:** https://colab.research.google.com/github/SHARVESH-SE-07/USED_CAR_EDA/blob/main/data_cleaning_feature_engineering.ipynb

This repository contains Task 1 (EDA), Task 2 (data cleaning and feature engineering), and Task 3 (A/B test analysis).

## Task 3 — A/B Test Analysis with Hypothesis Testing

### Files
- `task3_ab_test_analysis.ipynb` — notebook for data validation, user-level conversion analysis, a two-proportion z-test, a 95% confidence interval, plots, and a manager recommendation.
- Official input files: `landing_page_ab_test.csv` and `experiment_brief.pdf), available in the [VirtualWorks Task 3 project files](https://virtualwork.in/project-files/data-science/#task-3).
- Runtime outputs: `task3_conversion_results.csv`, `task3_tracking_checks.csv`, and `task3_results_summary.md` (created when the notebook is run).

### Analysis method
1. Load the official synthetic Task 3 dataset and read the experiment brief.
2. Check exact duplicate records, repeated users, users appearing in both groups, and page/group mismatches.
3. Remove exact duplicates and mismatched rows where applicable; exclude users appearing in both groups from the primary comparison.
4. Aggregate repeated visits to one outcome per eligible user (converted at least once = 1) so repeated visits are not treated as independent users.
5. Calculate conversion rates and run a two-sided two-proportion z-test at a 5% significance level.
6. Calculate a 95% confidence interval for treatment minus control and compare the observed difference with the brief's 1-percentage-point practical threshold.
7. Produce a plain-language recommendation and save the results.

### Important interpretation notes
- The p-value is not the probability that a hypothesis is true. It is calculated assuming the null hypothesis is true.
- Statistical significance and practical business importance are considered separately.
- The notebook uses the first alphabetical group label as Control and the second as Treatment. Check the printed labels against the experiment brief before interpreting the result.
- The result is based on synthetic practice data and should not be presented as evidence about a real business.
- The result tables and numerical recommendation are generated at runtime; no results are fabricated or hard-coded.

### Run Task 3 in Google Colab
1. Open the Task 3 Colab link above.
2. Select **Runtime → Run all**. The notebook first attempts to download the official Task 3 ZIP and extract the CSV and PDF.
3. If automatic download fails, download the Task 3 ZIP from the VirtualWorks project-files page, extract it, and upload `landing_page_ab_test.csv` and `experiment_brief.pdf` when the notebook asks.
4. Check the experiment brief, group labels, tracking exclusions, test result, confidence interval, and recommendation.
5. Download the three generated output files if your reviewer asks for them.

## Task 1 — Exploratory Data Analysis

### Dataset
- Primary input: `used_car_listings.csv`, supplied in the VirtualWorks task files.
- The VirtualWorks dataset is synthetic and free to use for this internship. The Task 1 notebook documents the source and licence.
- Fallback previously used: [Craigslist Cars & Trucks — Austin Reese (Kaggle)](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data). Verify the current Kaggle licence before redistribution.

### Notebook
- `used_car_eda.ipynb` — column descriptions, summary statistics, value counts, visualisations, insights and follow-up questions.

## Task 2 — Data Cleaning and Feature Engineering

### Files
- `data_cleaning_feature_engineering.ipynb` — complete Google Colab/Jupyter workflow.
- `cleaning_pipeline.py` — reusable cleaning, feature engineering, encoding, and scaling functions.
- `clean_used_cars.csv` — generated when the notebook is run.
- `used_cars_encoded_scaled.csv` — generated model-ready train and test features, target, and split label.
- `cleaning_log.csv` — generated row-count log.

### Cleaning decisions
1. Standardise column names and trim/lowercase categorical text to resolve inconsistent labels.
2. Remove exact duplicate rows because they repeat the same observation.
3. Convert price, year, and odometer to numeric values; malformed values become missing.
4. Treat non-positive prices, implausible vehicle years, and negative odometer values as invalid.
5. Drop rows with missing/invalid price because price is the modelling target. Other missing predictors are retained and imputed using training-set median (numeric) or most-frequent (categorical) values.
6. Potential numeric predictor outliers are capped using 1.5×IQR bounds learned from training data only; plausible extreme vehicles are retained and no rows are removed by this step. Clearly invalid values are marked missing. Numeric predictors are median-imputed and standard-scaled; categorical predictors are mode-imputed and one-hot encoded.

### Feature engineering
The pipeline creates applicable features including vehicle_age, age_group, mileage_per_year, model_text_length, listing_month, listing_year, and listing_weekday. Feature creation depends on source columns being available.

### Cleaning log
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

### Avoiding data leakage
The notebook splits the cleaned data into train and test sets before learning IQR limits, imputers, one-hot encoders, or scalers. IQR clipping limits and all preprocessing statistics are learned from training predictors only. The test set is transformed using those training-fitted rules.

### Run in Google Colab
1. Open `data_cleaning_feature_engineering.ipynb` in Colab.
2. Upload `used_car_listings.csv` if your task supplied it. Otherwise, the notebook downloads the public Kaggle dataset.
3. Keep `cleaning_pipeline.py` in the same Colab working directory (upload it beside the notebook).
4. Select **Runtime → Run all**.
5. Download the generated CSV files and inspect the cleaning log.

## Task 4 — House Price Prediction (Regression)

- **Notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/task4_house_price_prediction.ipynb
- **Task 4 README and results:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/README_task4.md
- Dataset: official synthetic `house_prices_pune.csv` from the VirtualWorks Task 4 ZIP. Upload it to the Colab session when prompted; it is not stored in this repository.
- Held-out test results: Mean baseline MAE 33.928 lakh / RMSE 43.742 lakh / R² -0.000; Linear Regression 9.342 / 12.907 / 0.913; Random Forest 7.088 / 9.757 / 0.950.
- Random Forest is the preferred model for this synthetic practice dataset. It must not be used to value real properties.

## Task 5 — Customer Segmentation and Data Story

- **Notebook:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/task5_customer_segmentation.ipynb
- **One-page data story and methodology:** https://github.com/SHARVESH-SE-07/USED_CAR_EDA/blob/main/README_task5.md
- Official inputs: `online_store_transactions.csv` and `customers_profile.csv` from the VirtualWorks Task 5 ZIP; upload both in Colab when prompted.

## Dependencies
Task 2: `pandas`, `numpy`, `scikit-learn`, and `kagglehub`.  
Task 3: `pandas`, `numpy`, `matplotlib`, `scipy`, `statsmodels`, `pypdf`, and `requests`.

