
from pathlib import Path
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import numpy as np 
PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_model.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
REPORTS_PATH = PROJECT_ROOT / "reports"
REPORTS_PATH.mkdir(exist_ok=True)

# Load model
model_data = joblib.load(MODEL_PATH)

model = model_data["model"]
feature_names = model_data["feature_names"]
threshold = model_data["threshold"]

# Load dataset
df = pd.read_csv(DATA_PATH)

# Remove duplicates
df_clean = df.drop_duplicates(
    subset=feature_names,
    keep="first"
).copy()

# Separate features and target
X = df_clean[feature_names]
y = df_clean["Class"]

print("Model loaded successfully!")
print("Model type:", type(model))
print("Classification threshold:", threshold)
print("Number of features:", len(feature_names))
print("Cleaned dataset shape:", df_clean.shape)

print("\nClass distribution:")
print(y.value_counts())

print("\nData preparation completed!")

# Select sample
X_sample = X.sample(
    n=1000,
    random_state=42
)

# SHAP explanation
print("\nCreating SHAP explainer...")

explainer = shap.TreeExplainer(model)

shap_values = explainer(X_sample)

print("SHAP values calculated successfully!")
print("SHAP values shape:", shap_values.values.shape)

plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    show=False
)

plt.title("SHAP Summary Plot - Fraud Detection")
plt.tight_layout()

plt.savefig(
    REPORTS_PATH / "shap_summary.png",
    dpi=300,
    bbox_inches ="tight"
)

plt.close()

plt.figure()
shap.summary_plot(
    shap_values,
    X_sample,
    plot_type="bar",
    show=False
)

plt.title("SHAP Feature Importance ")
plt.tight_layout()

plt.savefig(
    REPORTS_PATH / "shap_feature_importance.png",
    dpi=300,
    bbox_inches ="tight"
)

plt.close()

### Waterfall model 
transaction_index = 0
single_transaction = X_sample.iloc[[transaction_index]]

fraud_candidates = X.loc[y == 1]

# Calculate their predicted fraud probabilities
fraud_probabilities = model.predict_proba(
    fraud_candidates
)[:, 1]

# Find correctly detected fraud transactions
detected_mask = fraud_probabilities >= threshold

detected_frauds = fraud_candidates.loc[detected_mask]

if len(detected_frauds) == 0:
    print("No correctly detected fraud transaction found.")
else:
    # Select one detected fraud transaction
    single_transaction = detected_frauds.iloc[[0]]

    # Calculate SHAP explanation
    single_shap = explainer(single_transaction)

    # Get prediction probability
    fraud_probability = model.predict_proba(
        single_transaction
    )[0, 1]

    prediction = int(fraud_probability >= threshold)

    print("\nFraud Transaction Explanation")
    print("--------------------------------")
    print("Actual Class: 1 (Fraud)")
    print("Fraud Probability:", round(fraud_probability, 4))
    print("Threshold:", threshold)
    print("Predicted Class:", prediction)

    # Generate waterfall plot
    shap.plots.waterfall(
        single_shap[0],
        max_display=15,
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        REPORTS_PATH / "shap_waterfall_fraud.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Fraud SHAP Waterfall saved successfully!")
