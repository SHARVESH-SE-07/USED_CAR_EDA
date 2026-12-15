# Used Car Listings — Exploratory Data Analysis (EDA)

This project explores a used-car listings dataset before modelling. It includes dataset inspection, missing-value analysis, summary statistics, category counts, seven visualizations, five evidence-based insights, and three follow-up questions.

## Dataset
The notebook downloads the public [Craigslist Cars & Trucks dataset by Austin Reese](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) using `kagglehub`, unless a local `used_car_listings.csv` is present. It contains well over 1,000 records and represents US listings, not the Indian used-car market. Check the dataset page for current licensing and attribution terms before redistribution.

## Run
1. Open `used_car_eda.ipynb` in Google Colab or Jupyter.
2. Optionally upload `used_car_listings.csv` to use your own task dataset.
3. Run all cells from top to bottom.
4. Review actual output values before submitting your report.

## Visualizations
Price histogram and box plot, manufacturer count bar chart, odometer-versus-price scatter plot, numeric correlation heatmap, fuel-type bar chart, and median price by transmission.

## Interpretation
Correlation describes association; it does not establish cause and effect. The dataset is observational and may contain missing values, outliers, and reporting inconsistencies.
