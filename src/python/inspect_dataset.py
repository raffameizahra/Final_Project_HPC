
from pathlib import Path
import pandas as pd

# Lokasi proyek dan dataset
BASE_DIR = Path(__file__).resolve().parents[2]
DATASET_PATH = BASE_DIR / "dataset" / "raw" / "online_retail.xlsx"

print("=" * 60)
print("INSPEKSI DATASET ONLINE RETAIL")
print("=" * 60)

# Membaca dataset
df = pd.read_excel(DATASET_PATH)

# Informasi dasar
print("\n1. UKURAN DATASET")
print(f"Jumlah baris   : {df.shape[0]:,}")
print(f"Jumlah kolom   : {df.shape[1]}")

print("\n2. NAMA DAN TIPE KOLOM")
print(df.dtypes)

print("\n3. LIMA BARIS PERTAMA")
print(df.head())

print("\n4. DATA KOSONG")
print(df.isnull().sum())

print("\n5. JUMLAH DUPLIKAT")
print(df.duplicated().sum())

print("\n6. JUMLAH CUSTOMER DAN INVOICE")
print(f"Customer unik  : {df['CustomerID'].nunique():,}")
print(f"Invoice unik   : {df['InvoiceNo'].nunique():,}")

print("\n7. RENTANG TANGGAL")
print(f"Mulai          : {df['InvoiceDate'].min()}")
print(f"Sampai         : {df['InvoiceDate'].max()}")

print("\n8. NILAI QUANTITY DAN UNIT PRICE")
print(f"Quantity <= 0  : {(df['Quantity'] <= 0).sum():,}")
print(f"UnitPrice <= 0 : {(df['UnitPrice'] <= 0).sum():,}")

print("\n9. INVOICE PEMBATALAN")
cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
print(f"Baris invoice pembatalan: {cancelled.sum():,}")

# Simpan ringkasan inspeksi
output_dir = BASE_DIR / "results"
output_dir.mkdir(exist_ok=True)

summary = pd.DataFrame({
    "column": df.columns,
    "dtype": [str(dtype) for dtype in df.dtypes],
    "missing_values": df.isnull().sum().values
})

summary.to_csv(output_dir / "dataset_inspection.csv", index=False)

print("\nRingkasan tersimpan di results/dataset_inspection.csv")
print("\nINSPEKSI SELESAI")
