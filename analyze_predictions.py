"""Analyse prediction records stored by the FastAPI application."""
import sqlite3
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

DB_PATH = Path("predictions.db")
if not DB_PATH.exists():
    raise SystemExit("predictions.db not found. Make at least one API prediction first.")

with sqlite3.connect(DB_PATH) as connection:
    df = pd.read_sql_query(
        "SELECT id, message, prediction, spam_probability, created_at FROM predictions",
        connection,
    )

if df.empty:
    raise SystemExit("No prediction records are available yet.")

print("\nPrediction counts:")
print(df["prediction"].value_counts())
print("\nAverage predicted spam probability:")
print(df.groupby("prediction")["spam_probability"].mean().round(4))

df.to_csv("prediction_records_export.csv", index=False)
print("\nSaved prediction_records_export.csv")

counts = df["prediction"].value_counts().reindex(["ham", "spam"], fill_value=0)
plt.figure(figsize=(6, 4))
plt.bar(counts.index, counts.values)
plt.title("SMS Prediction Counts")
plt.xlabel("Predicted class")
plt.ylabel("Number of messages")
plt.tight_layout()
plt.savefig("prediction_counts.png")
plt.close()
print("Saved prediction_counts.png")
