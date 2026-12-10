from pathlib import Path
import pandas as pd 

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
REPORT_PATH =PROJECT_ROOT / "reports"

REPORT_PATH.mkdir(exist_ok=True)

print("Loading credit card dataset ....")

df = pd.read_csv(DATA_PATH)

print("Orginal dataset shape:",df.shape)

feature_cols =[
    col for col in df.columns if col != "Class"
]

df_clean = df.drop_duplicates (
    subset=feature_cols,
    keep="first"
).copy()

print("Cleaned dataset shape:", df_clean.shape)

df_clean["Fraud_Label"] = df_clean["Class"].map({
    0 :"Legitimate",
    1: "Fraud"
})

print("\n Avaiable Columns ")
print(df_clean.columns.tolist())

df_clean["Elapsed_Hours"] = (
    df_clean["Time"] / 3600
).round(2)


powerbi_df = df_clean[
    [
        "Time",
        "Elapsed_Hours",
        "Amount",
        "Class",
        "Fraud_Label"
    ]
].copy()

output_path = (
    REPORT_PATH / "powerbi_transactions.csv"
)

powerbi_df.to_csv(
    output_path,
    index=False
)

print("\nPower BI dataset created successfully!")
print("Exported rows:", len(powerbi_df))
print("Export location:", output_path)

#
print("\nTransaction distribution:")
print(powerbi_df["Fraud_Label"].value_counts())

print("\nPower BI data preparation completed!")
