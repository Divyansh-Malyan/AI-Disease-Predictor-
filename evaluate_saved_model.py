#!/usr/bin/env python3
# evaluate_saved_model.py
import argparse
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report

def load_and_clean(csv_path):
    """Cleans CSV just like training code did."""
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in df.columns if c.strip().lower().startswith("unnamed")]
    if drop_cols:
        df = df.drop(columns=drop_cols)
    df = df.dropna(axis=1, how="all")
    df.columns = [c.strip() for c in df.columns]
    return df

def main():
    ap = argparse.ArgumentParser(description="Evaluate saved disease prediction model on test data")
    ap.add_argument("--model", required=True, help="Path to saved .joblib model file")
    ap.add_argument("--data", required=True, help="Path to Testing.csv file")
    ap.add_argument("--label-col", required=True, help="Name of label column (e.g. prognosis)")
    args = ap.parse_args()

    # Load model
    payload = joblib.load(args.model)
    model = payload["model"]

    # Load test data
    df = load_and_clean(args.data)
    X = df.drop(columns=[args.label_col])
    y_true = df[args.label_col]

    # Predict
    y_pred = model.predict(X)

    # Evaluate
    acc = accuracy_score(y_true, y_pred)
    print(f"\n✅ Accuracy on test data: {acc:.4f}\n")
    print("Detailed classification report:\n")
    print(classification_report(y_true, y_pred))

if __name__ == "__main__":
    main()

# Run using:- [python .\evaluate_saved_model.py --model "C:\Projects\AI_Disease_Prediction\disease_rf_model.joblib" --data "C:\Projects\AI_Disease_Prediction\Testing.csv" --label-col prognosis]