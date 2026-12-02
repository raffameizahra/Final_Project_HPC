
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BASE_DIR / "dataset" / "processed" / "customer_rfm.csv"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
RESULT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("TRANSFORMASI DAN SCALING FITUR RFM")
print("=" * 60)

# 1. Membaca data RFM
df = pd.read_csv(INPUT_PATH)

features = ["Recency", "Frequency", "Monetary"]

print("\nJumlah pelanggan:", len(df))

# 2. Log transformation
log_data = np.log1p(df[features])

print("\n1. LOG TRANSFORMATION BERHASIL")
print(log_data.describe().round(3))

# 3. StandardScaler
scaler = StandardScaler()
scaled_values = scaler.fit_transform(log_data)

scaled_df = pd.DataFrame(
    scaled_values,
    columns=features
)

# 4. Memeriksa nilai hasil scaling
print("\n2. STATISTIK SETELAH SCALING")
print(scaled_df.describe().round(3))

# 5. Memastikan tidak ada nilai invalid
print("\n3. VALIDASI")
print("Nilai kosong:", scaled_df.isna().sum().sum())
print("Nilai infinite:", np.isinf(scaled_df.to_numpy()).sum())

# 6. Mempertahankan CustomerID
output_df = pd.concat(
    [df[["CustomerID"]], scaled_df],
    axis=1
)

# 7. Menyimpan hasil
output_path = OUTPUT_DIR / "customer_rfm_scaled.csv"
output_df.to_csv(output_path, index=False)

# 8. Menyimpan parameter scaler
scaler_summary = pd.DataFrame({
    "Feature": features,
    "Mean": scaler.mean_,
    "Scale": scaler.scale_
})

scaler_summary.to_csv(
    RESULT_DIR / "scaler_parameters.csv",
    index=False
)

print("\n4. HASIL AKHIR")
print("Jumlah pelanggan:", len(output_df))
print("Jumlah fitur:", len(features))
print("File hasil:", output_path)
print("Parameter scaler:", RESULT_DIR / "scaler_parameters.csv")

print("\nTRANSFORMASI DAN SCALING SELESAI")
