"""Train/evaluate regression and classification models."""
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, confusion_matrix,
    classification_report
)
from .data_utils import FEATURES, TARGET_REG, TARGET_CLF

def train_models(df, test_size=0.2, random_state=42, model_name="Random Forest"):
    X = df[FEATURES].copy()
    y_reg = df[TARGET_REG].astype(float)
    y_clf = df[TARGET_CLF].astype(str)
    X_train, X_test, yr_train, yr_test = train_test_split(
        X, y_reg, test_size=test_size, random_state=random_state
    )
    # Use same deterministic split for classification.
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X, y_clf, test_size=test_size, random_state=random_state, stratify=y_clf
    )
    if model_name == "Linear":
        reg = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LinearRegression())
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(max_iter=1000))
    else:
        reg = make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(
            n_estimators=160, max_depth=8, random_state=random_state))
        clf = make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=160, max_depth=8, random_state=random_state, class_weight="balanced"))
    reg.fit(X_train, yr_train)
    pred_reg = reg.predict(X_test)
    clf.fit(Xc_train, yc_train)
    pred_clf = clf.predict(Xc_test)
    labels = sorted(y_clf.unique())
    metrics = {
        "mae": float(mean_absolute_error(yr_test, pred_reg)),
        "rmse": float(np.sqrt(mean_squared_error(yr_test, pred_reg))),
        "r2": float(r2_score(yr_test, pred_reg)),
        "accuracy": float(accuracy_score(yc_test, pred_clf)),
        "precision": float(precision_score(yc_test, pred_clf, pos_label="Pass", zero_division=0)),
        "recall": float(recall_score(yc_test, pred_clf, pos_label="Pass", zero_division=0)),
        "confusion_matrix": confusion_matrix(yc_test, pred_clf, labels=labels),
        "labels": labels,
        "y_test_reg": yr_test,
        "pred_reg": pred_reg,
        "y_test_clf": yc_test,
        "pred_clf": pred_clf,
    }
    return reg, clf, metrics

def predict_one(reg_model, clf_model, values):
    import pandas as pd
    row = pd.DataFrame([values])
    return float(reg_model.predict(row)[0]), str(clf_model.predict(row)[0])
