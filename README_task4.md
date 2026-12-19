# VirtualWorks Internship — Task 4: House Price Prediction

## Dataset
- Official file: `house_prices_pune.csv` supplied in the VirtualWorks Task 4 ZIP.
- 3,200 synthetic Pune flat records; target: `price_lakh` (price in lakh rupees).
- This is synthetic practice data, not real property-market evidence.

## Files
- `task4_house_price_prediction.ipynb` — EDA, baseline, Linear Regression, Random Forest, five-fold cross-validation, final test metrics, feature importance, predicted-vs-actual plot and error analysis.
- Upload `house_prices_pune.csv` to the same Colab session when prompted. The dataset is supplied separately in the VirtualWorks Task 4 project ZIP.

## Held-out test results
| Model | MAE (lakh) | RMSE (lakh) | R² |
|---|---:|---:|---:|
| Mean baseline | 33.928 | 43.742 | -0.000 |
| Linear Regression | 9.342 | 12.907 | 0.913 |
| Random Forest | **7.088** | **9.757** | **0.950** |

## Five-fold cross-validation (training data)
| Model | Mean CV MAE (lakh) | Mean CV RMSE (lakh) | Mean CV R² |
|---|---:|---:|---:|
| Linear Regression | 9.226 | 12.951 | 0.917 |
| Random Forest | 7.829 | 11.871 | 0.930 |

## Recommendation
Random Forest performed best on this synthetic dataset, with the lowest held-out MAE and RMSE and the highest R². Its average absolute error was about ₹7.09 lakh. Use it as the preferred model for this exercise, not for real property valuation.

MAE is the average absolute prediction error and RMSE penalises larger errors more heavily; both are expressed in lakh rupees. The notebook keeps preprocessing inside training pipelines, performs cross-validation on training data only, and uses the held-out test set for final evaluation.

## Run in Google Colab
1. Open the notebook in Colab.
2. Run all cells.
3. When prompted, upload the official `house_prices_pune.csv` from the Task 4 ZIP.
