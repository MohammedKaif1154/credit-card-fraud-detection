
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "sample_transactions.csv"

# Load original dataset
df = pd.read_csv(DATA_PATH)

# Select 10 real transactions
sample = df.sample(n=10, random_state=42).copy()

# Remove target column because the app predicts it
sample = sample.drop(columns=["Class"])

# Save sample CSV
sample.to_csv(OUTPUT_PATH, index=False)

print("Sample CSV created successfully!")
print("Location:", OUTPUT_PATH)
print("Shape:", sample.shape)
