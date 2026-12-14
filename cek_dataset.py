
import pandas as pd
from pathlib import Path

# =====================================
# 1. MENENTUKAN LOKASI DATASET
# =====================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "raw"

TRAIN_FILE = DATA_DIR / "adult.data"
TEST_FILE = DATA_DIR / "adult.test"

# =====================================
# 2. NAMA KOLOM DATASET
# =====================================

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

# =====================================
# 3. MEMBACA DATA TRAINING
# =====================================

train_df = pd.read_csv(
    TRAIN_FILE,
    names=columns,
    skipinitialspace=True,
    na_values="?"
)

# =====================================
# 4. MEMBACA DATA TESTING
# =====================================

test_df = pd.read_csv(
    TEST_FILE,
    names=columns,
    skipinitialspace=True,
    na_values="?",
    comment="|"
)

# Menghapus tanda titik pada label income
test_df["income"] = test_df["income"].str.strip().str.rstrip(".")

# =====================================
# 5. MENAMPILKAN INFORMASI DATASET
# =====================================

print("\n========== DATA TRAINING ==========")

print("Jumlah baris dan kolom:", train_df.shape)

print("\nNama kolom:")
print(train_df.columns.tolist())

print("\nLima data pertama:")
print(train_df.head())

print("\nInformasi tipe data:")
train_df.info()

print("\nJumlah missing value:")
print(train_df.isnull().sum())

print("\nJumlah data duplikat:")
print(train_df.duplicated().sum())

print("\n========== DATA TESTING ==========")

print("Jumlah baris dan kolom:", test_df.shape)

print("\nLima data pertama:")
print(test_df.head())

print("\nJumlah missing value:")
print(test_df.isnull().sum())

print("\nJumlah data duplikat:")
print(test_df.duplicated().sum())

print("\n========== PEMERIKSAAN SELESAI ==========")
