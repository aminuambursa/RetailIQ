"""
Customer churn prediction using XGBoost classification.

DEFINITION: A customer has "churned" if they haven't ordered in the last 90 days
(and they had ordered before). This is a binary classification problem:
  0 = Active customer
  1 = Churned customer

WHY XGBoost?
  - State-of-the-art for tabular data (wins Kaggle competitions)
  - Handles class imbalance better than logistic regression
  - Built-in feature importance
  - Fast (optimized C++ core with Python API)

Class imbalance: in our data ~25% of customers churned. If we predict
"Active" for everyone, we get 75% accuracy but miss all churners!
We use scale_pos_weight to tell XGBoost to care more about churners.
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score,
    precision_recall_curve, average_precision_score,
)
from xgboost import XGBClassifier

PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
MODELS_DIR    = Path(__file__).parent.parent / "data" / "models"
MODELS_DIR.mkdir(exist_ok=True)

CHURN_THRESHOLD_DAYS = 90


def build_churn_features() -> pd.DataFrame:
    rfm = pd.read_csv(PROCESSED_DIR / "customer_rfm.csv")

    # Target: churned = 1 if last purchase was > 90 days ago
    rfm["churned"] = (rfm["recency"] > CHURN_THRESHOLD_DAYS).astype(int)

    print(f"  Total customers: {len(rfm):,}")
    print(f"  Churned:         {rfm['churned'].sum():,} ({rfm['churned'].mean()*100:.1f}%)")
    print(f"  Active:          {(1-rfm['churned']).sum():,} ({(1-rfm['churned']).mean()*100:.1f}%)")

    return rfm


def train_churn_model() -> dict:
    df = build_churn_features()

    feature_cols = ["recency", "frequency", "monetary", "avg_order_value", "category_diversity"]
    X = df[feature_cols]
    y = df["churned"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # scale_pos_weight balances the loss for imbalanced classes.
    # Formula: count(negative) / count(positive)
    neg, pos = (y_train == 0).sum(), (y_train == 1).sum()
    spw = neg / pos if pos > 0 else 1

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=spw,
        random_state=42,
        eval_metric="logloss",
        verbosity=0,
    )

    # Stratified K-Fold ensures each fold has the same class ratio
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, X_train, y_train, cv=skf, scoring="roc_auc")
    print(f"\n  CV ROC-AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")

    model.fit(X_train, y_train)
    y_pred      = model.predict(X_test)
    y_pred_prob = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_pred_prob)
    avg_prec = average_precision_score(y_test, y_pred_prob)

    print(f"\n  Test ROC-AUC:        {roc_auc:.4f}")
    print(f"  Avg Precision Score: {avg_prec:.4f}")
    print("\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Active", "Churned"]))

    # Save churn scores for all customers
    probs = model.predict_proba(X)[:, 1]
    df["churn_probability"] = probs
    df["churn_prediction"]  = (probs > 0.5).astype(int)
    df[["customer_id", "segment", "recency", "frequency", "monetary",
        "churn_probability", "churn_prediction"]].to_csv(
        PROCESSED_DIR / "churn_scores.csv", index=False
    )

    joblib.dump(model, MODELS_DIR / "churn_model.pkl")

    return {
        "model":       model,
        "roc_auc":     roc_auc,
        "avg_prec":    avg_prec,
        "cv_auc":      cv_auc.mean(),
        "feature_cols": feature_cols,
    }


def predict_churn(customer_features: dict) -> dict:
    """Predict churn probability for a customer."""
    model = joblib.load(MODELS_DIR / "churn_model.pkl")
    feature_cols = ["recency", "frequency", "monetary", "avg_order_value", "category_diversity"]
    X = pd.DataFrame([[customer_features.get(f, 0) for f in feature_cols]], columns=feature_cols)
    prob = float(model.predict_proba(X)[0, 1])
    return {
        "churn_probability": round(prob, 4),
        "will_churn":        bool(prob > 0.5),
        "risk_level":        "High" if prob > 0.7 else "Medium" if prob > 0.4 else "Low",
    }


if __name__ == "__main__":
    print("Training churn prediction model...")
    result = train_churn_model()
    print(f"\nFinal ROC-AUC: {result['roc_auc']:.4f}")
    print("Model saved to data/models/")

    ex = predict_churn({"recency": 120, "frequency": 3, "monetary": 500,
                         "avg_order_value": 167, "category_diversity": 2})
    print(f"\nExample prediction: {ex}")
