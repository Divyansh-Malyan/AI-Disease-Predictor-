import argparse, sys, json, joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder  # no scaling for trees
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.utils.multiclass import type_of_target

RANDOM_STATE = 42
DEFAULT_LABEL_CANDIDATES = ["prognosis", "disease", "Diagnosis", "diagnosis", "label", "target", "class"]

def load_and_clean(csv_path):
    df = pd.read_csv(csv_path)
    drop_cols = [c for c in df.columns if c.strip().lower().startswith("unnamed")]
    if drop_cols: df = df.drop(columns=drop_cols)
    df = df.dropna(axis=1, how="all")
    df.columns = [c.strip() for c in df.columns]
    return df

def pick_label(df, label_col):
    if label_col and label_col in df.columns:
        return label_col
    for c in DEFAULT_LABEL_CANDIDATES:
        if c in df.columns: return c
    raise ValueError(
        f"Label column not found. Pass --label-col. "
        f"Tried: {DEFAULT_LABEL_CANDIDATES} in columns: {list(df.columns)[:12]}..."
    )

def split_X_y(df, label_name):
    y = df[label_name]
    X = df.drop(columns=[label_name])
    return X, y

def build_pipeline(X):
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

    clf = RandomForestClassifier(
        n_estimators=400,
        max_depth=None,
        n_jobs=-1,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
    )

    pipe = Pipeline(steps=[("pre", pre), ("clf", clf)])
    return pipe

def main():
    ap = argparse.ArgumentParser(description="Train Random Forest for disease prediction and save model.")
    ap.add_argument("--train", required=True, help="Path to training CSV")
    ap.add_argument("--label-col", default=None, help="Name of label column (optional)")
    ap.add_argument("--test-size", type=float, default=0.2, help="Test size fraction")
    ap.add_argument("--model-out", default="disease_rf_model.joblib", help="Output model filename")
    args = ap.parse_args()

    df = load_and_clean(args.train)
    label_name = pick_label(df, args.label_col)
    X, y = split_X_y(df, label_name)

    tgt_type = type_of_target(y)
    if tgt_type not in ("binary", "multiclass"):
        raise ValueError(f"Unsupported target type: {tgt_type}. Expected binary or multiclass classification.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=RANDOM_STATE, stratify=y
    )

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)

    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nAccuracy: {acc:.4f}\n")
    print("Classification report:\n")
    print(classification_report(y_test, y_pred))

    payload = {
        "model": pipe,
        "metadata": {
            "model_type": "RandomForestClassifier",
            "label_name": label_name,
            "classes_": list(getattr(pipe.named_steps["clf"], "classes_", [])),
            "train_file": args.train,
        },
    }
    joblib.dump(payload, args.model_out)
    print(f"\nSaved model to: {args.model_out}")

if __name__ == "__main__":
    main()

# Run this using:- [python train_random_forest.py --train C:\Projects\AI_Disease_Prediction\Training.csv --label-col prognosis --model-out disease_rf_model.joblib]