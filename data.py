
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ─── فیچرها ─────────────────────────────────────
FEATURES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]
TARGET = "Machine failure"
URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"

def load_data():
    df = pd.read_csv(URL)
    return df

def prepare_data(df):
    X = df[FEATURES]
    y = df[TARGET]

    # تقسیم داده
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE
    smote = SMOTE(random_state=42)
    X_train_bal, y_train_bal = smote.fit_resample(X_train, y_train)

    # نرمال‌سازی
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_bal)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train_bal, y_test, scaler

if name == "__main__":
    df = load_data()
    print("شکل داده:", df.shape)
    print("توزیع کلاس‌ها:")
    print(df[TARGET].value_counts())
    X_train, X_test, y_train, y_test, scaler = prepare_data(df)
    print("\nبعد از SMOTE:")
    print("Train size:", X_train.shape)
    print("Test size:", X_test.shape)
