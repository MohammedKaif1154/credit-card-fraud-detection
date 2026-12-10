
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "models" / "fraud_detection_model.joblib"
REPORTS_PATH = PROJECT_ROOT / "reports"


model_data = joblib.load(MODEL_PATH)


model = model_data["model"]
feature_names = model_data["feature_names"]

importance_scores = model.feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


top_10 = importance_df.head(10)

print("\nTop 10 Important Features:")
print(top_10.to_string(index=False))

# Create reports folder if necessary
REPORTS_PATH.mkdir(exist_ok=True)

# Create feature importance chart
plt.figure(figsize=(10, 6))

plt.barh(
    top_10["Feature"][::-1],
    top_10["Importance"][::-1]
)

plt.xlabel("Feature Importance")
plt.ylabel("Features")
plt.title("Top 10 Features - XGBoost Fraud Detection")

plt.tight_layout()

# Save chart
chart_path = REPORTS_PATH / "feature_importance.png"
plt.savefig(chart_path, dpi=300, bbox_inches="tight")

plt.show()

print("\nFeature importance chart saved at:", chart_path)
