
from pathlib import Path
import pandas as pd

# Lokasi proyek
BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = BASE_DIR / "dataset" / "raw" / "online_retail.xlsx"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"
RESULT_DIR = BASE_DIR / "results"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DATA CLEANING - ONLINE RETAIL")
print("=" * 60)

# 1. Membaca data asli
df = pd.read_excel(INPUT_PATH)
initial_rows = len(df)

print(f"\nJumlah data awal: {initial_rows:,}")

# 2. Menghapus duplikat identik
df = df.drop_duplicates().copy()
after_duplicates = len(df)

# 3. Memisahkan baris tanpa CustomerID
missing_customer = df["CustomerID"].isna().sum()
df = df.dropna(subset=["CustomerID"]).copy()

# 4. Memisahkan invoice pembatalan
cancelled_mask = (
    df["InvoiceNo"].astype(str).str.startswith("C")
)
cancelled_count = cancelled_mask.sum()
df = df.loc[~cancelled_mask].copy()

# 5. Mengecualikan Quantity tidak positif
nonpositive_quantity = (df["Quantity"] <= 0).sum()
df = df.loc[df["Quantity"] > 0].copy()

# 6. Mengecualikan UnitPrice tidak positif
nonpositive_price = (df["UnitPrice"] <= 0).sum()
df = df.loc[df["UnitPrice"] > 0].copy()

# 7. Mengubah CustomerID menjadi integer
df["CustomerID"] = df["CustomerID"].astype("int64")

# 8. Menghitung nilai transaksi
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

# 9. Menyimpan hasil cleaning
output_file = OUTPUT_DIR / "online_retail_clean.csv"
df.to_csv(output_file, index=False)

# 10. Menyimpan ringkasan cleaning
summary = pd.DataFrame({
    "Tahapan": [
        "Data awal",
        "Setelah menghapus duplikat",
        "Baris tanpa CustomerID",
        "Invoice pembatalan",
        "Quantity tidak positif",
        "UnitPrice tidak positif",
        "Data akhir"
    ],
    "Jumlah": [
        initial_rows,
        after_duplicates,
        missing_customer,
        cancelled_count,
        nonpositive_quantity,
        nonpositive_price,
        len(df)
    ]
})

summary.to_csv(
    RESULT_DIR / "cleaning_summary.csv",
    index=False
)

print("\nRINGKASAN CLEANING")
print(summary.to_string(index=False))

print("\nHASIL AKHIR")
print(f"Jumlah baris bersih : {len(df):,}")
print(f"Customer unik       : {df['CustomerID'].nunique():,}")
print(f"Invoice unik        : {df['InvoiceNo'].nunique():,}")
print(f"TotalAmount         : {df['TotalAmount'].sum():,.2f}")

print("\nFile tersimpan:")
print(output_file)
print(RESULT_DIR / "cleaning_summary.csv")

print("\nDATA CLEANING SELESAI")
