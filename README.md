# Credit Card Fraud Detection System

An end-to-end Machine Learning project that detects potentially fraudulent credit card transactions using Python, Scikit-learn, XGBoost, SHAP, Streamlit, and Power BI.

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent a very small percentage of all transactions.

This project explores transaction data, preprocesses it, trains machine learning models, evaluates their performance, explains model predictions using SHAP, and provides an interactive Streamlit application for transaction predictions.

## Key Features

- Exploratory Data Analysis (EDA)
- Data cleaning and duplicate handling
- Handling highly imbalanced data
- Logistic Regression and other model experiments
- XGBoost model training
- Model evaluation and threshold analysis
- SHAP-based model explainability
- Streamlit application for manual and CSV predictions
- Power BI dashboards for transaction analytics and model performance

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Visualization | Matplotlib |
| Web application | Streamlit |
| Business Intelligence | Power BI |
| Model storage | Joblib |
| Development | VS Code, Jupyter Notebook |

## Dataset

The project uses the European credit card transactions dataset from September 2013.

- Total original transactions: 284,807
- Original features: 30
- Target column: `Class`
- `Class = 0`: Legitimate transaction
- `Class = 1`: Fraudulent transaction

The dataset contains anonymized PCA-transformed features (`V1` to `V28`), along with `Time` and `Amount`.

After duplicate removal:

- Cleaned transactions: 283,726
- Legitimate transactions: 283,253
- Fraudulent transactions: 473
- Fraud percentage: approximately 0.167%

**Dataset note:** The original dataset is not included in this repository. Place your downloaded `creditcard.csv` file inside the `data/` directory before running the training scripts.

## Project Structure

```text
Fraud-detection-system/
│
├── data/
│   └── sample_transactions.csv
│
├── models/
│
├── notebooks/
│
├── reports/
│   ├── confusion_matrix.png
│   ├── feature_importance.png
│   ├── shap_summary.png
│   ├── shap_feature_importance.png
│   ├── shap_waterfall.png
│   └── shap_waterfall_fraud.png
│
├── src/
│   ├── compare_model.py
│   ├── explore_data.py
│   ├── feature_importance.py
│   ├── prepare_data.py
│   ├── prepare_powerbi_data.py
│   ├── shap_analysis.py
│   ├── train_model.py
│   ├── train_random_forest.py
│   └── train_xgboost.py
│
├── tests/
├── app.py
├── create_sample.py
├── requirements.txt
└── README.md
```

## Model Evaluation

The Logistic Regression model was evaluated using a stratified train/validation/test split.

### Final test results — Logistic Regression

| Metric | Result |
|---|---:|
| Accuracy | 97.25% |
| Precision | 5.08% |
| Recall | 87.37% |
| F1 Score | 9.61% |
| ROC-AUC | 96.46% |
| PR-AUC | 68.65% |

### Confusion Matrix

At the selected threshold of 0.50:

| | Predicted Legitimate | Predicted Fraud |
|---|---:|---:|
| Actual Legitimate | 55,101 | 1,550 |
| Actual Fraud | 12 | 83 |

The model detected 83 of the 95 fraudulent transactions in the test set.

**Important:** The dataset is highly imbalanced. Accuracy alone is not sufficient to judge model performance. Precision and false positives are important considerations.

The metrics above describe the Logistic Regression evaluation, not the XGBoost model used in the application.

## SHAP Explainability

SHAP (SHapley Additive exPlanations) is used to understand how the XGBoost model makes predictions.

The project includes:

- SHAP summary plot
- SHAP feature importance plot
- Waterfall plot for a legitimate transaction
- Waterfall plot for a fraudulent transaction

These visualizations explain how model features influence individual predictions and overall model behavior.

The anonymized PCA features should not be interpreted as direct real-world causes of fraud.

## Streamlit Application

The Streamlit application supports:

1. Manual transaction prediction using feature inputs.
2. CSV batch prediction.
3. Fraud probability display.
4. Prediction classification.
5. SHAP explanation for manual predictions.

Run the application using:
## 🚀 Live Demo

Try the deployed application here:

👉 [Credit Card Fraud Detection – Live App](https://kaif-fraud-detection.streamlit.app/)

The application loads the saved XGBoost model and uses its configured prediction threshold.

## Power BI Dashboard

The Power BI report contains three main sections:

1. **Transaction Analytics:** Transaction distribution, fraud percentage, transaction amounts, and fraud analysis.
2. **Model Performance:** Evaluation metrics, confusion matrix, and threshold comparison.
3. **System Architecture:** Overview of the project workflow.

The model performance dashboard uses the Logistic Regression test results and validation threshold analysis described above.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/MohammedKaif1154/credit-card-fraud-detection.git
```

### 2. Navigate to the project

```bash
cd Fraud-detection-system
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

### 4. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Add the dataset

Place `creditcard.csv` inside the `data/` directory.

### 7. Run the application

```bash
streamlit run app.py
```

## Power BI Dashboard Preview

### 1. Transaction Analytics Dashboard

![Transaction Analytics](reports/dashboard_transaction_analytics.png)

### 2. Model Performance Dashboard

![Model Performance](reports/dashboard_model_performance.png)

### 3. System Architecture

![System Architecture](reports/dashboard_system_architecture.png)

**Note:** The trained model file is excluded from the repository. The application requires the compatible saved model at `models/fraud_detection_model.joblib`. You must generate or obtain that model before launching the application.

## Limitations

- The project uses historical transaction data, not a live banking transaction feed.
- The dataset does not contain cardholder, merchant, or geographic information.
- PCA-transformed features are anonymized.
- The selected threshold involves a trade-off between fraud detection and false positives.
- The model's predictions should not be treated as confirmed fraud without further verification.

## Future Improvements

- Improve precision while maintaining useful fraud recall.
- Perform further hyperparameter tuning.
- Add automated model testing.
- Develop real-time transaction integration.
- Explore Microsoft Azure Machine Learning deployment.
- Improve monitoring and model retraining workflows.

## Author

**Mohammed Kaif Shaikh**

MCA Student | Aspiring Data Scientist

Interested in Python, Machine Learning, Data Analytics, and Artificial Intelligence.

GitHub: https://github.com/MohammedKaif1154

---

If you find this project useful, consider giving the repository a star!