
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BASE_DIR / "dataset" / "processed" / "customer_rfm.csv"
RESULT_DIR = BASE_DIR / "results"
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("ANALISIS DISTRIBUSI FITUR RFM")
print("=" * 60)

# Membaca dataset RFM
df = pd.read_csv(INPUT_PATH)

features = ["Recency", "Frequency", "Monetary"]

# Statistik deskriptif
summary = df[features].describe().T
summary["skewness"] = df[features].skew()
summary["variance"] = df[features].var()

print("\n1. STATISTIK DESKRIPTIF")
print(summary.round(3).to_string())

print("\n2. INTERPRETASI SKEWNESS")
for feature in features:
    value = df[feature].skew()

    if value > 1:
        interpretation = "Menceng ke kanan kuat"
    elif value > 0.5:
        interpretation = "Menceng ke kanan sedang"
    elif value < -0.5:
        interpretation = "Menceng ke kiri"
    else:
        interpretation = "Relatif simetris"

    print(f"{feature}: {value:.3f} - {interpretation}")

# Membuat histogram distribusi
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for ax, feature in zip(axes, features):
    ax.hist(df[feature], bins=40, edgecolor="black")
    ax.set_title(f"Distribusi {feature}")
    ax.set_xlabel(feature)
    ax.set_ylabel("Jumlah pelanggan")

plt.tight_layout()

plot_path = RESULT_DIR / "rfm_distribution.png"
plt.savefig(plot_path, dpi=300)
plt.close()

# Menyimpan ringkasan statistik
summary_path = RESULT_DIR / "rfm_distribution_summary.csv"
summary.to_csv(summary_path)

print("\n3. FILE HASIL")
print(plot_path)
print(summary_path)

print("\nANALISIS DISTRIBUSI SELESAI")
