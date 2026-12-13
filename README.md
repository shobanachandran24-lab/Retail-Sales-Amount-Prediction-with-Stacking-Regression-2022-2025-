# Retail Sales Amount Prediction with Stacking Regression (2022–2025)

Predicting the value of retail sales transactions by comparing five regression algorithms and combining them in a stacking ensemble.

## Overview

This project takes transaction-level retail data through cleaning, feature engineering, encoding, model training and tuning. The target variable is `Sales_Amount`.

## Dataset

File: `Sales_transactions_2022_2025.csv` (18,045 rows, 36 columns)

It covers customer details, order date and time, sales channel, location, product, quantity, pricing, discount, payment, shipping, returns and ratings, across 6 countries and 4 sales channels.

## Workflow

1. **Column removal:** dropped identifiers and names, `Cost_Amount`, `Profit`, return fields, sales representative and promotion code.
2. **Missing values:** median for age and inventory level; mode for rating, gender, product name, payment method and delivery days.
3. **Duplicates:** removed duplicate rows.
4. **Feature engineering:** extracted day, weekday, month and hour from the order date and time.
5. **Encoding:** ordinal encoding of categorical columns.
6. **Split:** 75% training, 25% testing (`random_state=42`).
7. **Modelling:** trained five regressors, tuned them with `GridSearchCV`, and built a stacking ensemble.

## Results

| Model | Test R² (default) | Test R² (tuned) |
|---|---|---|
| Decision Tree | 0.981 | 0.673 |
| Random Forest | 0.992 | 0.992 |
| Linear Regression | 0.659 | 0.659 |
| K-Nearest Neighbors | 0.466 | 0.513 |
| Support Vector Regressor | 0.223 | not recorded |
| **Stacking Regressor** | **0.992** | not tuned |

The stacking model uses all five algorithms with default settings as base learners and Linear Regression as the final estimator. It performs about the same as Random Forest alone.

## Limitations

- `Sales_Amount` equals `Quantity × Unit_Price × (1 − Discount_Percentage / 100)` in about 98% of rows. These are all model inputs, so the high R² mainly shows the models learning this calculation. It is not evidence of forecasting ability.
- Inconsistent category labels (such as `PayPal` and `paypal`) are encoded as separate values.
- Some records have zero or negative quantity, a discount above 100% or implausible ages.
- Cancelled and returned orders are included.
- Features are not scaled, which affects KNN and SVR.
- Imputation and encoding happen before the train/test split.

## Getting Started

Install the dependencies (the notebook's text column selection expects pandas 3):

```bash
pip install numpy "pandas>=3" scikit-learn category_encoders jupyter
```

Place the CSV in the same folder as the notebook, then run:

```bash
jupyter notebook Sales_Transaction_Stacking_Algorithm_2022_2025.ipynb
```

The grid searches, particularly for SVR, may take a while.


- Use scaling and preprocessing pipelines.
- Reframe the task as forecasting monthly sales by store or category.
- Add MAE and RMSE alongside R².
