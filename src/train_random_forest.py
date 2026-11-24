from pathlib import Path

import pandas as pd 

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

print("\n Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape :",df.shape)

feature_cols = [
    col for col in df.columns  if col != "Class"
  ]

df_clean = df.drop_duplicates(
    subset=feature_cols,
    keep="first"
).copy()

print("Cleaned dataset shape:",df_clean.shape)

X = df_clean.drop(columns=["Class"])
y = df_clean["Class"]

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)

print("\n -----DATA SPLIT-----")

print("Training:",X_train.shape)
print("Validation:",X_val.shape)
print("Testing:",X_test.shape)

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_leaf=42,
    class_weight="balanced_subsample",
    random_state=42,
    n_jobs=1
)

print("\n Training Random Forest Model...")
model.fit(X_train, y_train)
print("Random Forest training completed!")

y_val_prob = model.predict_proba(X_val)[:,1]

thresholds = [0.30, 0.50, 0.70, 0.90]

print("\n----- RANDOM FOREST THRESHOLD COMPARISON -----")

for threshold in thresholds:

    y_val_pred = (y_val_prob >= threshold).astype(int)

    precision = precision_score(
        y_val, y_val_pred, zero_division=0
    )

    recall = recall_score(
        y_val, y_val_pred, zero_division=0
    )

    f1 = f1_score(
        y_val, y_val_pred, zero_division=0
    )

    print(f"\nThreshold: {threshold:.2f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
y_val_pred_default = (y_val_prob >= 0.50).astype(int)

print("\n ------RANDOM FOREST VALIDATION RESULTS------")

print(
     "Precision:",
     precision_score(y_val,y_val_pred_default,zero_division=0)
)

print(
    "F1 Score:",
    f1_score(y_val, y_val_pred_default, zero_division=0)
)

print(
    "ROC-AUC:",
    roc_auc_score(y_val, y_val_prob)
)

print(
    "PR-AUC:",
    average_precision_score(y_val, y_val_prob)
)

print("\nRandom Forest validation completed!")
