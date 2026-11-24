from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)

feature_cols = [col for col in df.columns if col != "Class"]

df_clean = df.drop_duplicates(
    subset=feature_cols,
    keep="first"
).copy()

X = df_clean.drop(columns=["Class"])
y = df_clean["Class"]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)


lr_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=2,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=1
)

scale_pos_weight = (
    (y_train == 0).sum() / (y_train == 1).sum()
)

xgb_model = XGBClassifier(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="aucpr",
    random_state=42,
    n_jobs=1,
    tree_method="hist"
)

models = {
    "Logistic Regression": lr_model,
    "Random Forest": rf_model,
    "XGBoost": xgb_model
}

results = []

thresholds = [0.50, 0.70]

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)

    y_val_prob = model.predict_proba(X_val)[:, 1]

    roc_auc = roc_auc_score(y_val, y_val_prob)
    pr_auc = average_precision_score(y_val, y_val_prob)

    for threshold in thresholds:

        y_val_pred = (y_val_prob >= threshold).astype(int)

        results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Precision": precision_score(
                y_val, y_val_pred, zero_division=0
            ),
            "Recall": recall_score(
                y_val, y_val_pred, zero_division=0
            ),
            "F1 Score": f1_score(
                y_val, y_val_pred, zero_division=0
            ),
            "ROC-AUC": roc_auc,
            "PR-AUC": pr_auc
        })

    print(f"{model_name} completed!")


results_df = pd.DataFrame(results)

print("\n----- DATA VERIFICATION -----")

print("Training fraud cases:", y_train.sum())
print("Validation fraud cases:", y_val.sum())
print("Testing fraud cases:", y_test.sum())

print("\nTraining rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

print("\n========== MODEL COMPARISON ==========")

print(
    results_df.round(4).to_string(index=False)
)

REPORTS_PATH = PROJECT_ROOT / "reports"
REPORTS_PATH.mkdir(exist_ok=True)

results_df.to_csv(
    REPORTS_PATH / "model_comparison.csv",
    index=False
)

print("\nComparison report saved:")
print(REPORTS_PATH / "model_comparison.csv")

print("\nAll model comparisons completed!")


print("\n-----Final XGBoost Test Evaluation------")

xgb_test_prob = xgb_model.predict_proba(X_test)[:,1]
best_threshold = 0.70

xgb_test_pred = (
    xgb_test_prob >= best_threshold
).astype(int)

print("Selected Threshold:", best_threshold)
print("Precision:",
      precision_score(y_test,xgb_test_pred,zero_division=0))
print("Recall:",
      recall_score(y_test, xgb_test_pred,zero_division=0))
print("F1 score:",
      f1_score(y_test,xgb_test_pred,zero_division=0))
print("ROC-AUC:",
      roc_auc_score(y_test, xgb_test_prob))

print("PR-AUC:",
      average_precision_score(y_test, xgb_test_prob))

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, xgb_test_pred)

print("\nConfusion Matrix:")
print(cm)

print("\nFinal XGBoost test evaluation completed!")

print("\n------Saving Final Model-------")

X_train_final = pd.concat([X_train,X_val])
y_train_final = pd.concat([y_train,y_val])

negative_count_final = (y_train_final ==0).sum()
positive_count_final = (y_train_final ==1).sum()

scale_pos_weight_final = (
    negative_count_final / positive_count_final
)

final_xgb_model = XGBClassifier(
    n_estimators = 300,
    max_depth =5,
    learning_rate = 0.05,
    subsample = 0.8,
    colsample_bytree = 0.8,
    scale_pos_weight =scale_pos_weight_final,
    objective = "binary:logistic",
    eval_metric ="aucpr",
    random_state =42,
    n_jobs = 1,
    tree_method = "hist"
)

final_xgb_model.fit(X_train_final,y_train_final)

model_bundle ={
    "model" : final_xgb_model,
    "threshold" :0.70,
    "feature_names" :list(X.columns)
}

MODELS_PATH = PROJECT_ROOT /"models"
MODELS_PATH.mkdir(exist_ok=True)

MODELS_PATH = MODELS_PATH / "fraud_detection_model.joblib"

joblib.dump(model_bundle, MODELS_PATH)

print("Final model saved successfully!")
print("Model Locarion: ",MODELS_PATH)