
import pandas as pd
from pathlib import Path

# =====================================
# 1. MEMBACA DATASET TRAINING
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "raw" / "adult.data"

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]

df = pd.read_csv(
    DATA_FILE,
    names=columns,
    skipinitialspace=True,
    na_values="?"
)

# =====================================
# 2. STATISTIK DESKRIPTIF NUMERIK
# =====================================

print("\n========== STATISTIK NUMERIK ==========")

numeric_df = df.select_dtypes(include="number")

print(numeric_df.describe().round(2))

# =====================================
# 3. STATISTIK DATA KATEGORIKAL
# =====================================

print("\n========== STATISTIK KATEGORIKAL ==========")

categorical_df = df.select_dtypes(
    include=["str", "object"]
)

for column in categorical_df.columns:
    print(f"\nKolom: {column}")
    print("Jumlah kategori:", df[column].nunique())
    print(df[column].value_counts(dropna=False).head(10))

# =====================================
# 4. DISTRIBUSI TARGET INCOME
# =====================================

print("\n========== DISTRIBUSI INCOME ==========")

income_counts = df["income"].value_counts()

income_percentage = (
    df["income"].value_counts(normalize=True) * 100
)

income_summary = pd.DataFrame({
    "Jumlah": income_counts,
    "Persentase": income_percentage.round(2)
})

print(income_summary)

# =====================================
# 5. PERSENTASE MISSING VALUE
# =====================================

print("\n========== MISSING VALUE ==========")

missing_summary = pd.DataFrame({
    "Jumlah Missing": df.isnull().sum(),
    "Persentase (%)": (
        df.isnull().mean() * 100
    ).round(2)
})

print(missing_summary[missing_summary["Jumlah Missing"] > 0])

# =====================================
# 6. KORELASI ANTARVARIABEL NUMERIK
# =====================================

print("\n========== KORELASI NUMERIK ==========")

correlation = numeric_df.corr()

print(correlation.round(2))

print("\n========== EDA DESKRIPTIF SELESAI ==========")
