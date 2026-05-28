"""
Monthly sales forecasting using Random Forest Regression.

WHY Random Forest?
  - Handles non-linear patterns (sales seasonality is not linear)
  - Robust to outliers
  - Gives feature importance — tells you WHICH factors drive sales most
  - No need to scale features (unlike K-Means or linear models)

Alternative considered: Linear Regression — too simple for seasonal data.
XGBoost would also work but Random Forest is easier to interpret.

Evaluation metrics:
  MAE  = Mean Absolute Error — average dollar error per month
  RMSE = Root Mean Squared Error — penalizes large errors more
  R²   = Coefficient of determination — 1.0 = perfect, 0 = predicts mean
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR    = Path(__file__).parent.parent / "data" / "models"
MODELS_DIR.mkdir(exist_ok=True)


def load_features() -> pd.DataFrame:
    monthly = pd.read_csv(PROCESSED_DIR / "monthly_revenue.csv")

    # Feature engineering: create time-series features
    # Lag features: last month's revenue, last 3 months' average
    # These teach the model that "this month usually follows last month"
    monthly = monthly.sort_values(["year", "month"]).reset_index(drop=True)
    monthly["revenue_lag1"]   = monthly["revenue"].shift(1)
    monthly["revenue_lag2"]   = monthly["revenue"].shift(2)
    monthly["revenue_lag3"]   = monthly["revenue"].shift(3)
    monthly["revenue_rolling3"] = monthly["revenue"].rolling(3).mean().shift(1)
    monthly["is_q4"] = monthly["month"].isin([10, 11, 12]).astype(int)  # holiday season
    monthly["is_summer"] = monthly["month"].isin([6, 7, 8]).astype(int)

    monthly = monthly.dropna().reset_index(drop=True)
    return monthly


def train_forecast_model() -> dict:
    df = load_features()

    feature_cols = [
        "year", "month", "order_count", "unique_customers", "avg_order_value",
        "revenue_lag1", "revenue_lag2", "revenue_lag3", "revenue_rolling3",
        "is_q4", "is_summer",
    ]
    X = df[feature_cols]
    y = df["revenue"]

    # TimeSeriesSplit: unlike random split, this respects time order.
    # NEVER use random train/test split on time series — it leaks the future!
    tscv = TimeSeriesSplit(n_splits=4)

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=8,
        min_samples_split=3,
        random_state=42,
        n_jobs=-1,      # use all CPU cores
    )

    # Cross-validation scores
    cv_mae = -cross_val_score(model, X, y, cv=tscv, scoring="neg_mean_absolute_error")
    print(f"  CV MAE: ${cv_mae.mean():,.0f} ± ${cv_mae.std():,.0f}")

    # Final train on all data
    model.fit(X, y)
    y_pred = model.predict(X)

    mae  = mean_absolute_error(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    r2   = r2_score(y, y_pred)

    print(f"\n  Train MAE:  ${mae:,.0f}")
    print(f"  Train RMSE: ${rmse:,.0f}")
    print(f"  Train R²:   {r2:.4f}")

    # Feature importance: which variables matter most?
    importance = pd.DataFrame({
        "feature":   feature_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    print("\n  Feature Importance:")
    print(importance.to_string(index=False))

    joblib.dump(model, MODELS_DIR / "sales_forecast_model.pkl")
    importance.to_csv(PROCESSED_DIR / "feature_importance.csv", index=False)

    return {
        "model":           model,
        "feature_cols":    feature_cols,
        "metrics":         {"mae": mae, "rmse": rmse, "r2": r2},
        "feature_importance": importance,
        "cv_mae_mean":     cv_mae.mean(),
    }


def predict_next_month(year: int, month: int, recent_orders: dict) -> dict:
    """
    Predict revenue for a specific year/month.

    Args:
        year, month: target period
        recent_orders: dict with lag features (revenue_lag1, revenue_lag2, etc.)
    """
    model = joblib.load(MODELS_DIR / "sales_forecast_model.pkl")

    features = {
        "year":                year,
        "month":               month,
        "order_count":         recent_orders.get("order_count", 1000),
        "unique_customers":    recent_orders.get("unique_customers", 500),
        "avg_order_value":     recent_orders.get("avg_order_value", 100),
        "revenue_lag1":        recent_orders.get("revenue_lag1", 0),
        "revenue_lag2":        recent_orders.get("revenue_lag2", 0),
        "revenue_lag3":        recent_orders.get("revenue_lag3", 0),
        "revenue_rolling3":    recent_orders.get("revenue_rolling3", 0),
        "is_q4":               int(month in [10, 11, 12]),
        "is_summer":           int(month in [6, 7, 8]),
    }

    X = pd.DataFrame([features])
    prediction = float(model.predict(X)[0])
    return {"year": year, "month": month, "predicted_revenue": round(prediction, 2)}


if __name__ == "__main__":
    print("Training sales forecast model...")
    result = train_forecast_model()
    print("\nModel saved.")

    ex = predict_next_month(2025, 1, {"revenue_lag1": 150000, "revenue_lag2": 130000,
                                       "revenue_lag3": 110000, "revenue_rolling3": 130000,
                                       "order_count": 1200, "unique_customers": 700,
                                       "avg_order_value": 120})
    print(f"\nExample prediction: {ex}")
