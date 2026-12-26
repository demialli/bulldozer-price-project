# Bulldozer Sale Price Prediction

A machine learning project that predicts the auction sale price of bulldozers from their characteristics and past sales of similar machines.

## Results

Final model: `RandomForestRegressor`, evaluated on sales from 2012.

| Metric | Training | Validation |
|---|---|---|
| MAE | 2,954 | 5,951 |
| RMSLE | 0.145 | 0.245 |
| R² | 0.959 | 0.882 |

RMSLE is the evaluation metric used by the Kaggle competition.

## Data

The data comes from the [Kaggle Blue Book for Bulldozers competition](https://www.kaggle.com/c/bluebook-for-bulldozers/data). The files are too large for GitHub, so they are not included. Download them and place them in a `data/` folder.

## Approach

1. Explored the data and parsed sale dates.
2. Added date features (year, month, day, day of week, day of year).
3. Converted text columns to numerical categories.
4. Filled missing numerical values with the median and flagged where values were missing.
5. Split by time: 2012 sales for validation, earlier sales for training.
6. Tuned hyperparameters with `RandomizedSearchCV` on smaller samples, then trained the final model on the full training set.
7. Made predictions on the test set and examined feature importance.

## Built with

Python, pandas, NumPy, scikit-learn, Matplotlib, Jupyter

## Running it

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook e2e-bulldozer-price-regression.ipynb
```
