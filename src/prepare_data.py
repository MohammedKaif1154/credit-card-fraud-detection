from pathlib import Path 
import pandas as pd 
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent 
DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"

df = pd.read_csv(DATA_PATH)

print("Original dataset shape:", df.shape )

feature_cols = [col for col in df.columns if col != "Class" ]

df_clean = df.drop_duplicates(
    subset=feature_cols,
    keep="first"
) .copy() 

print("Cleaned Dataset shape :",df_clean.shape)

X = df_clean.drop(columns=["Class"])
y = df_clean["Class"]

X_train, X_test ,y_train ,y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n Training features:",X_train.shape)
print("Testing Features :",X_test.shape)

print("\nTraining class distribution:")
print(y_train.value_counts())

print("\nTesting class distribution:")
print(y_test.value_counts())

print("\nTraining fraud percentage:",
      round(y_train.mean() * 100, 4), "%")

print("Testing fraud percentage:",
      round(y_test.mean() * 100, 4), "%")

print("\nData preparation completed successfully!")
