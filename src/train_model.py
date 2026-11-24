
from pathlib import Path

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

REPORTS_PATH = PROJECT_ROOT / "reports"
REPORTS_PATH.mkdir(exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

print("\nLoading dataset...")

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape)


# ==========================================
# 3. DATA CLEANING
# ==========================================

feature_cols = [
    col for col in df.columns if col != "Class"
]

df_clean = df.drop_duplicates(
    subset=feature_cols,
    keep="first"
).copy()

print("Cleaned dataset shape:", df_clean.shape)


# ==========================================
# 4. SEPARATE FEATURES AND TARGET
# ==========================================

X = df_clean.drop(columns=["Class"])

y = df_clean["Class"]

print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)


# ==========================================
# 5. SPLIT DATASET (60/20/20)
# ==========================================

# First split: 80% train + validation, 20% test

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# Second split: 60% train, 20% validation

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=42,
    stratify=y_train_val
)


print("\n----- DATA SPLIT -----")

print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nValidation class distribution:")
print(y_val.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())


# ==========================================
# 6. BUILD MACHINE LEARNING PIPELINE
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),

    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=42
    ))
])


# ==========================================
# 7. TRAIN MODEL
# ==========================================

print("\nTraining Logistic Regression model...")

model.fit(X_train, y_train)

print("Model training completed!")


# ==========================================
# 8. VALIDATION THRESHOLD COMPARISON
# ==========================================

y_val_prob = model.predict_proba(X_val)[:, 1]

thresholds = [0.30, 0.50, 0.70, 0.90]

print("\n----- VALIDATION THRESHOLD COMPARISON -----")

for threshold in thresholds:

    y_val_pred = (
        y_val_prob >= threshold
    ).astype(int)

    precision = precision_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    recall = recall_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_val,
        y_val_pred,
        zero_division=0
    )

    print(f"\nThreshold: {threshold}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")


# ==========================================
# 9. SELECT CLASSIFICATION THRESHOLD
# ==========================================

# Temporary selection.
# We will choose the final threshold after
# reviewing validation results.

best_threshold = 0.50

print("\nSelected threshold:", best_threshold)


# ==========================================
# 10. FINAL TEST PREDICTIONS
# ==========================================

# Predict fraud probabilities on test data

y_test_prob = model.predict_proba(X_test)[:, 1]

# Convert probabilities into class labels

y_test_pred = (
    y_test_prob >= best_threshold
).astype(int)


# ==========================================
# 11. FINAL MODEL EVALUATION
# ==========================================

print("\n----- FINAL TEST EVALUATION -----")

print("Accuracy:",
      accuracy_score(y_test, y_test_pred))

print("Precision:",
      precision_score(y_test, y_test_pred, zero_division=0))

print("Recall:",
      recall_score(y_test, y_test_pred, zero_division=0))

print("F1 Score:",
      f1_score(y_test, y_test_pred, zero_division=0))

print("ROC-AUC:",
      roc_auc_score(y_test, y_test_prob))

print("PR-AUC:",
      average_precision_score(y_test, y_test_prob))


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_test_pred)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 13. CONFUSION MATRIX VISUALIZATION
# ==========================================

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.title("Credit Card Fraud Detection - Confusion Matrix")

plt.xlabel("Predicted Label")

plt.ylabel("Actual Label")

plt.tight_layout()


# Save confusion matrix image

plt.savefig(
    REPORTS_PATH / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved successfully!")

plt.show()


# ==========================================
# 14. CLASSIFICATION REPORT
# ==========================================

print("\n----- CLASSIFICATION REPORT -----")

print(
    classification_report(
        y_test,
        y_test_pred,
        zero_division=0
    )
)


print("\nProject model evaluation completed successfully!")
