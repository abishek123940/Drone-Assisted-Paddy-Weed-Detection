
import pandas as pd
from pathlib import Path

file_path = Path("convnext_validation_results.csv")

df = pd.read_csv(file_path)

print("VALIDATION RESULTS")
print("=" * 45)

print("Total images:", len(df))
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMetric summary:")
print(df.describe())

print("\nAverage metrics:")
for column in ["Dice", "IoU", "Precision", "Recall"]:
    if column in df.columns:
        print(f"{column}: {df[column].mean():.4f}")

print("\nAverage coverage:")
for column in ["Actual_Coverage", "Predicted_Coverage"]:
    if column in df.columns:
        print(f"{column}: {df[column].mean():.2f}%")