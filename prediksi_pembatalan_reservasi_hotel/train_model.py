import os
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# Letakkan file hotel_bookings.csv di folder yang sama dengan file ini.
DATA_FILE = "hotel_bookings.csv"
MODEL_FILE = "hotel_cancellation_model.pkl"

FEATURES = [
    "lead_time",
    "adults",
    "children",
    "meal",
    "market_segment",
    "deposit_type",
    "customer_type",
    "previous_cancellations",
    "booking_changes",
    "total_of_special_requests",
]
TARGET = "is_canceled"

def main():
    if not os.path.exists(DATA_FILE):
        raise FileNotFoundError(
            "File hotel_bookings.csv tidak ditemukan. Unduh dataset Hotel Booking Demand "
            "dan letakkan file CSV tersebut di folder proyek ini."
        )

    df = pd.read_csv(DATA_FILE)
    required = FEATURES + [TARGET]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Kolom berikut tidak ditemukan di dataset: {missing}")

    df = df[required].copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)

    numeric_features = [
        "lead_time", "adults", "children", "previous_cancellations",
        "booking_changes", "total_of_special_requests"
    ]
    categorical_features = [
        "meal", "market_segment", "deposit_type", "customer_type"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        ))
    ])

    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print("Akurasi:", round(accuracy_score(y_test, predictions), 4))
    print("\nLaporan klasifikasi:")
    print(classification_report(y_test, predictions, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump({"model": model, "features": FEATURES}, MODEL_FILE)
    print(f"\nModel berhasil disimpan sebagai: {MODEL_FILE}")

if __name__ == "__main__":
    main()
