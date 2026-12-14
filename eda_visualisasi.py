
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# ==========================================
# 1. PERSIAPAN DATASET DAN FOLDER
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "raw" / "adult.data"
OUTPUT_DIR = BASE_DIR / "visualizations"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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

# Mengatur tampilan grafik
sns.set_theme(style="whitegrid", palette="Set2")

print("Dataset berhasil dimuat.")
print("Jumlah data:", df.shape)
print("Folder penyimpanan:", OUTPUT_DIR)

# ==========================================
# 2. DISTRIBUSI KELAS PENDAPATAN
# ==========================================

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="income",
    order=["<=50K", ">50K"]
)

plt.title("Distribusi Kelas Pendapatan")
plt.xlabel("Kategori Pendapatan")
plt.ylabel("Jumlah Data")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "01_distribusi_income.png", dpi=300)
plt.show()

# ==========================================
# 3. DISTRIBUSI USIA
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="age",
    bins=30,
    kde=True
)

plt.title("Distribusi Usia")
plt.xlabel("Usia")
plt.ylabel("Frekuensi")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "02_distribusi_usia.png", dpi=300)
plt.show()

# ==========================================
# 4. DISTRIBUSI JAM KERJA
# ==========================================

plt.figure(figsize=(9, 5))

sns.histplot(
    data=df,
    x="hours_per_week",
    bins=30,
    kde=True
)

plt.title("Distribusi Jam Kerja per Minggu")
plt.xlabel("Jam Kerja per Minggu")
plt.ylabel("Frekuensi")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "03_distribusi_jam_kerja.png", dpi=300)
plt.show()

# ==========================================
# 5. DISTRIBUSI TINGKAT PENDIDIKAN
# ==========================================

education_order = (
    df.groupby("education")["education_num"]
    .mean()
    .sort_values()
    .index
)

plt.figure(figsize=(11, 6))

sns.countplot(
    data=df,
    y="education",
    order=education_order
)

plt.title("Distribusi Tingkat Pendidikan")
plt.xlabel("Jumlah Data")
plt.ylabel("Pendidikan")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "04_distribusi_pendidikan.png", dpi=300)
plt.show()

# ==========================================
# 6. HUBUNGAN PENDIDIKAN DENGAN PENDAPATAN
# ==========================================

education_income = pd.crosstab(
    df["education"],
    df["income"],
    normalize="index"
) * 100

education_income = education_income.reindex(education_order)

education_income.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Persentase Pendapatan Berdasarkan Pendidikan")
plt.xlabel("Tingkat Pendidikan")
plt.ylabel("Persentase (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Pendapatan")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "05_pendidikan_vs_income.png", dpi=300)
plt.show()

# ==========================================
# 7. HUBUNGAN PEKERJAAN DENGAN PENDAPATAN
# ==========================================

workclass_income = pd.crosstab(
    df["workclass"],
    df["income"],
    normalize="index"
) * 100

workclass_income.plot(
    kind="bar",
    stacked=True,
    figsize=(12, 6)
)

plt.title("Persentase Pendapatan Berdasarkan Jenis Pekerjaan")
plt.xlabel("Jenis Pekerjaan")
plt.ylabel("Persentase (%)")
plt.xticks(rotation=45, ha="right")
plt.legend(title="Pendapatan")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "06_pekerjaan_vs_income.png", dpi=300)
plt.show()

# ==========================================
# 8. HUBUNGAN USIA DENGAN PENDAPATAN
# ==========================================

plt.figure(figsize=(9, 5))

sns.boxplot(
    data=df,
    x="income",
    y="age",
    order=["<=50K", ">50K"]
)

plt.title("Hubungan Usia dengan Kategori Pendapatan")
plt.xlabel("Kategori Pendapatan")
plt.ylabel("Usia")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "07_usia_vs_income.png", dpi=300)
plt.show()

# ==========================================
# 9. KORELASI ANTARVARIABEL NUMERIK
# ==========================================

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

plt.figure(figsize=(11, 8))

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f",
    linewidths=0.5
)

plt.title("Heatmap Korelasi Antarvariabel Numerik")
plt.tight_layout()

plt.savefig(OUTPUT_DIR / "08_heatmap_korelasi.png", dpi=300)
plt.show()

# ==========================================
# 10. MENAMPILKAN RINGKASAN
# ==========================================

print("\n========== EDA VISUALISASI SELESAI ==========")

print("\nDaftar grafik yang berhasil disimpan:")

for file in sorted(OUTPUT_DIR.glob("*.png")):
    print("-", file.name)

print("\nSemua grafik disimpan di folder visualizations.")