
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Fraud class distribution:")
print(df["Class"].value_counts().sort_index())

print("\n3. Fraud percentages:")
print(
    (df["Class"].value_counts(normalize=True).sort_index() * 100)
    .round(4)
)

print("\n4. Missing values:")
print("Total missing values:", df.isnull().sum().sum())

print("\n5. Duplicate rows:")
print("Duplicate count:", df.duplicated().sum())

print("\n6. Transaction amount statistics:")
print(df["Amount"].describe())

print("\n7. Target validation:")
print(df["Class"].value_counts().index.tolist())

print("\nDataset inspection complete.")

print("\n8. Duplicate investigation:")

duplicate_rows = df[df.duplicated(keep=False)]

print("Rows involved in exact duplicates:", len(duplicate_rows))

if not duplicate_rows.empty:
    print("\n Fraud labels among duplicate rows:")
    print(duplicate_rows["Class"].value_counts().sort_index())

    print("\nNumber of unique labels per duplicated transcation:")
    labels_per__record = ( 
        duplicate_rows
        .groupby([col for col in df.columns if col !="Class "])["Class"]
        .nunique()
    )
    print("Duplicate feature groups with conflicting labels:",
          (labels_per__record > 1).sum())
    
print("\n9. Duplicate feature and label investigation:")

feature_cols = [col for col  in df.columns if col != "Class "]

duplicate_features = df[ df.duplicated(subset=feature_cols,keep=False)]

print("Rows sharing identical features:",len(duplicate_features)   )

if not duplicate_features.empty:
    labels_per__record =(
        duplicate_features
        .groupby(feature_cols,dropna=False)["Class"]
        .nunique()
    )

conflicting_groups = labels_per__record[
    labels_per__record > 1
]

print ("Feature groups with conflicting fraud labels :",
len(conflicting_groups) )

print("Rows sharing features  but having conflicting labels :",
      int(
          duplicate_features
          .groupby(feature_cols,dropna=False)["Class"]
          .transform("nunique")
          .gt(1)
          .sum()
      )
      )
print("\nInvestigation complete.")
