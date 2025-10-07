
import os
import sys
import warnings
from typing import Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")
plt.rcParams["figure.dpi"] = 120

DATA_PATH = "Summer-Olympic-medals-1976-to-2008.csv"
OUTPUT_DIR = "outputs"


def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_and_inspect(path: str) -> pd.DataFrame:
    try:
        df = pd.read_csv(path, encoding="latin1")
    except Exception:
        df = pd.read_csv(path, encoding="utf-8", errors="ignore")
    print(f"Loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
    print("Columns:", list(df.columns))
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    # Normalize column names
    df.columns = [c.strip() for c in df.columns]

    # Drop obviously useless columns if present
    for c in ["Event_gender", "Country_Code"]:
        if c in df.columns:
            df = df.drop(columns=[c])

    # Drop rows that are completely empty
    df = df.dropna(how="all")

    # Year -> integer if present
    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")

    # Trim whitespace
    for c in df.select_dtypes(include="object").columns:
        df[c] = df[c].astype(str).str.strip()

    # Drop rows missing essential fields for modelling
    essential = [c for c in ["Year", "Sport", "Event", "Athlete", "Gender", "Country", "Medal"] if c in df.columns]
    df = df.dropna(subset=essential)

    df = df.reset_index(drop=True)
    print("After cleaning:", df.shape)
    return df


def basic_eda(df: pd.DataFrame):
    print("\n=== BASIC EDA ===")
    if "Year" in df.columns:
        print("Years in dataset:", sorted(df["Year"].unique()))
    if "Country" in df.columns:
        print("\nTop 10 countries by medal-count (person-medals):")
        print(df["Country"].value_counts().head(10).to_string())
    if "Athlete" in df.columns:
        print("\nTop 10 athletes by medal-count:")
        print(df["Athlete"].value_counts().head(10).to_string())
    if "Gender" in df.columns:
        print("\nGender distribution:")
        print(df["Gender"].value_counts().to_string())

    ensure_output_dir()
    # save top countries plot if present
    if "Country" in df.columns:
        top_countries = df["Country"].value_counts().head(10)
        plt.figure(figsize=(10, 5))
        top_countries.plot(kind="bar")
        plt.title("Top 10 countries by person-medals")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "top_countries.png"))
        plt.close()

    # medals per year plot
    if "Year" in df.columns:
        medals_per_year = df.groupby("Year")["Medal"].count()
        plt.figure(figsize=(10, 4))
        plt.plot(medals_per_year.index, medals_per_year.values, marker="o")
        plt.title("Person-medals per Year")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "medals_over_years.png"))
        plt.close()

    # medal type counts
    if "Medal" in df.columns:
        med_counts = df["Medal"].value_counts()
        plt.figure(figsize=(6, 4))
        med_counts.plot(kind="bar")
        plt.title("Medal type counts")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "medal_counts.png"))
        plt.close()


def prepare_ml_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """
    Prepare features X and multiclass target y (Medal type).
    Returns X, y (encoded), and encoders dict (for inverse transform if needed).
    """
    df_ml = df.copy()

    # Keep only known medal types (Gold, Silver, Bronze) - unify casing
    df_ml["Medal"] = df_ml["Medal"].astype(str).str.strip().str.title()
    valid_medals = {"Gold", "Silver", "Bronze"}
    df_ml = df_ml[df_ml["Medal"].isin(valid_medals)].reset_index(drop=True)

    # Build feature list; include Year, Country, Sport, Gender, Discipline (if present), Event (optional)
    feature_cols = []
    for col in ["Year", "Country", "Sport", "Gender", "Discipline", "Event"]:
        if col in df_ml.columns:
            feature_cols.append(col)

    # Label-encode categorical columns; leave Year numeric (but fill missing)
    encoders = {}
    X = pd.DataFrame(index=df_ml.index)
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df_ml[col]):
            X[col] = df_ml[col].fillna(df_ml[col].median())
        else:
            le = LabelEncoder()
            vals = df_ml[col].fillna("NA").astype(str)
            X[col + "_enc"] = le.fit_transform(vals)
            encoders[col] = le

    # Target encode
    y_le = LabelEncoder()
    y = y_le.fit_transform(df_ml["Medal"])
    encoders["Medal"] = y_le

    print(f"Prepared ML dataset: X shape {X.shape}, y shape {y.shape}")
    print("Target classes (encoded):", dict(zip(y_le.classes_, range(len(y_le.classes_)))))
    return X, y, encoders


def train_and_evaluate(X: pd.DataFrame, y: pd.Series, encoders: dict):
    # Ensure there are at least 2 classes
    unique_classes = np.unique(y)
    if unique_classes.size < 2:
        print("ERROR: target has fewer than 2 classes. Can't train. Aborting.", file=sys.stderr)
        sys.exit(3)

    # Train/test split with stratify
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # Random Forest multiclass baseline
    clf = RandomForestClassifier(n_estimators=200, random_state=42, class_weight="balanced")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print("\n=== MODEL EVALUATION (RandomForest multiclass) ===")
    print("Accuracy:", round(acc, 4))
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))
    print("\nClassification Report:")
    target_names = list(encoders["Medal"].classes_)
    print(classification_report(y_test, y_pred, target_names=target_names, digits=4))

    # Save model
    ensure_output_dir()
    model_path = os.path.join(OUTPUT_DIR, "model_rf.pkl")
    joblib.dump({"model": clf, "encoders": encoders}, model_path)
    print(f"Saved trained model + encoders to: {model_path}")

    return clf


def main():
    print("Intern (assistant) running FIXED pipeline on dataset...")
    if not os.path.exists(DATA_PATH):
        print(f"ERROR: dataset not found at {DATA_PATH}", file=sys.stderr)
        sys.exit(2)

    df = load_and_inspect(DATA_PATH)
    df = clean_dataframe(df)
    basic_eda(df)

    X, y, encoders = prepare_ml_data(df)

    # Defensive check: if prepare_ml_data filtered out all rows, give clear instruction
    if X.shape[0] == 0:
        print("ERROR: after filtering for Gold/Silver/Bronze no rows remain. Check dataset.", file=sys.stderr)
        sys.exit(4)

    model = train_and_evaluate(X, y, encoders)
    print("\nAll outputs (plots, model) saved to './outputs/'.")
    print("Script finished.")


if __name__ == "__main__":
    main()
