
from pathlib import Path
import pandas as pd

# 1. Menentukan lokasi file
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR / "dataset" / "processed"
    / "online_retail_clean.csv"
)

OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
RESULT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("PEMBENTUKAN FITUR RFM")
print("=" * 60)

# 2. Membaca dataset hasil cleaning
df = pd.read_csv(INPUT_PATH)

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print(f"\nJumlah transaksi: {len(df):,}")
print(f"Jumlah pelanggan: {df['CustomerID'].nunique():,}")

# 3. Menentukan tanggal referensi
reference_date = df["InvoiceDate"].max().normalize() + pd.Timedelta(days=1)

print(f"\nTanggal transaksi terakhir: {df['InvoiceDate'].max()}")
print(f"Tanggal referensi RFM: {reference_date}")

# 4. Menghitung RFM per pelanggan
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x:
             (reference_date - x.max().normalize()).days),

    Frequency=("InvoiceNo", "nunique"),

    Monetary=("TotalAmount", "sum")
).reset_index()

# 5. Menghitung AOV sebagai statistik tambahan
rfm["AOV"] = rfm["Monetary"] / rfm["Frequency"]

# 6. Menyimpan hasil RFM
output_file = OUTPUT_DIR / "customer_rfm.csv"
rfm.to_csv(output_file, index=False)

# 7. Membuat ringkasan statistik
summary = rfm[["Recency", "Frequency", "Monetary", "AOV"]].describe()

summary.to_csv(RESULT_DIR / "rfm_summary.csv")

# 8. Menampilkan hasil
print("\nLIMA DATA RFM PERTAMA")
print(rfm.head().to_string(index=False))

print("\nRINGKASAN STATISTIK RFM")
print(summary)

print("\nINFORMASI DATA RFM")
print(f"Jumlah pelanggan : {len(rfm):,}")
print(f"Recency minimum  : {rfm['Recency'].min()} hari")
print(f"Recency maksimum : {rfm['Recency'].max()} hari")
print(f"Frequency minimum: {rfm['Frequency'].min()}")
print(f"Frequency maksimum: {rfm['Frequency'].max()}")

print("\nFile tersimpan:")
print(output_file)
print(RESULT_DIR / "rfm_summary.csv")

print("\nPEMBENTUKAN RFM SELESAI")
