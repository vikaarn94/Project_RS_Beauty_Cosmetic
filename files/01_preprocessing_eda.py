import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import os

warnings.filterwarnings('ignore')

# ── Konfigurasi visual ────────────────────────────────────────────────────────
sns.set_theme(style="whitegrid", palette="pastel")
plt.rcParams['figure.dpi'] = 120
plt.rcParams['font.family'] = 'DejaVu Sans'
os.makedirs("output", exist_ok=True)

# =============================================================================
# 1. LOAD DATASET
# =============================================================================
print("=" * 65)
print("  SISTEM REKOMENDASI PRODUK KOSMETIK - Content-Based Filtering")
print("=" * 65)

df = pd.read_csv("cosmetics.csv")

print(f"\n[INFO] Dataset berhasil dimuat.")
print(f"       Jumlah produk  : {df.shape[0]:,}")
print(f"       Jumlah kolom   : {df.shape[1]}")
print(f"\n[INFO] Kolom tersedia  : {list(df.columns)}")

# =============================================================================
# 2. PRE-PROCESSING
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 1 — PRE-PROCESSING")
print("─" * 65)

# 2a. Cek Missing Values
print("\n[2a] Cek Missing Values:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "     ✓ Tidak ada missing value.")

# 2b. Cek Duplikasi
print(f"\n[2b] Cek Data Duplikat:")
dup = df.duplicated().sum()
print(f"     ✓ Jumlah duplikat  : {dup}")
if dup > 0:
    df.drop_duplicates(inplace=True)
    print(f"     ✓ Duplikat dihapus. Sisa data: {df.shape[0]:,} baris.")

# 2c. Normalisasi Teks
print("\n[2c] Normalisasi Teks (Label, Brand, Name, Ingredients)...")
df['Label']       = df['Label'].str.strip().str.title()
df['Brand']       = df['Brand'].str.strip().str.upper()
df['Name']        = df['Name'].str.strip()
df['Ingredients'] = df['Ingredients'].str.strip().str.lower()

# 2d. Kolom skin_type: daftar jenis kulit yang didukung tiap produk
skin_cols = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
skin_map  = {
    'Combination': 'combination',
    'Dry'        : 'dry',
    'Normal'     : 'normal',
    'Oily'       : 'oily',
    'Sensitive'  : 'sensitive',
}

def get_skin_types(row):
    return ' '.join([skin_map[c] for c in skin_cols if row[c] == 1])

df['skin_type'] = df.apply(get_skin_types, axis=1)

print("     ✓ Normalisasi selesai.")
print(f"\n[INFO] Contoh data setelah pre-processing:")
print(df[['Label', 'Brand', 'Name', 'Price', 'Rank', 'skin_type']].head(3).to_string(index=False))

# Simpan hasil pre-processing
df.to_csv("output/cosmetics_clean.csv", index=False)
print("\n     ✓ Dataset bersih disimpan → output/cosmetics_clean.csv")

# =============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 2 — EXPLORATORY DATA ANALYSIS (EDA)")
print("─" * 65)

# ── Statistik Deskriptif ──────────────────────────────────────────────────────
print("\n[3a] Statistik Deskriptif (Price & Rank):")
print(df[['Price', 'Rank']].describe().round(2).to_string())

# ── Warna tiap kategori ───────────────────────────────────────────────────────
label_colors = {
    'Moisturizer': '#A8D8EA', 'Cleanser': '#A8E6CF',
    'Treatment'  : '#FFD3B6', 'Face Mask': '#FFAAA5',
    'Eye Cream'  : '#D4A5A5', 'Sun Protect': '#FFF9C4',
}

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
fig.suptitle(
    "Exploratory Data Analysis\nSistem Rekomendasi Produk Kosmetik",
    fontsize=15, fontweight='bold', y=1.01
)

# Plot 1: Distribusi Kategori Produk
ax = axes[0, 0]
label_counts = df['Label'].value_counts()
bars = ax.bar(label_counts.index,
              label_counts.values,
              color=[label_colors.get(l, '#cccccc') for l in label_counts.index],
              edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, label_counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            str(val), ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_title("Distribusi Kategori Produk", fontweight='bold')
ax.set_xlabel("Kategori"); ax.set_ylabel("Jumlah Produk")
ax.tick_params(axis='x', rotation=30)

# Plot 2: Top 10 Brand
ax = axes[0, 1]
top_brands = df['Brand'].value_counts().head(10)
ax.barh(top_brands.index[::-1], top_brands.values[::-1],
        color='#B2D8D8', edgecolor='white', linewidth=1.2)
for i, val in enumerate(top_brands.values[::-1]):
    ax.text(val + 0.5, i, str(val), va='center', fontsize=8.5)
ax.set_title("Top 10 Brand Terbanyak", fontweight='bold')
ax.set_xlabel("Jumlah Produk")

# Plot 3: Distribusi Jenis Kulit
ax = axes[0, 2]
skin_support = df[skin_cols].sum().sort_values(ascending=False)
skin_labels  = [s.replace('Combination', 'Combo') for s in skin_support.index]
palette = ['#FFB3BA', '#FFDFBA', '#FFFFBA', '#BAFFC9', '#BAE1FF']
bars = ax.bar(skin_labels, skin_support.values, color=palette,
              edgecolor='white', linewidth=1.5)
for bar, val in zip(bars, skin_support.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3,
            str(val), ha='center', va='bottom', fontsize=9, fontweight='bold')
ax.set_title("Jumlah Produk per Jenis Kulit", fontweight='bold')
ax.set_xlabel("Jenis Kulit"); ax.set_ylabel("Jumlah Produk")

# Plot 4: Distribusi Harga
ax = axes[1, 0]
ax.hist(df['Price'], bins=40, color='#C9B1FF', edgecolor='white', linewidth=0.8)
ax.axvline(df['Price'].mean(),   color='#7c3aed', linestyle='--', linewidth=1.5,
           label=f"Mean: ${df['Price'].mean():.0f}")
ax.axvline(df['Price'].median(), color='#db2777', linestyle='-.',  linewidth=1.5,
           label=f"Median: ${df['Price'].median():.0f}")
ax.set_title("Distribusi Harga Produk", fontweight='bold')
ax.set_xlabel("Harga (USD)"); ax.set_ylabel("Frekuensi")
ax.legend(fontsize=8)

# Plot 5: Distribusi Rating (Rank)
ax = axes[1, 1]
ax.hist(df['Rank'][df['Rank'] > 0], bins=30, color='#FFD580',
        edgecolor='white', linewidth=0.8)
ax.axvline(df['Rank'].mean(), color='#d97706', linestyle='--', linewidth=1.5,
           label=f"Mean: {df['Rank'].mean():.2f}")
ax.set_title("Distribusi Rating Produk", fontweight='bold')
ax.set_xlabel("Rating (0–5)"); ax.set_ylabel("Frekuensi")
ax.legend(fontsize=8)

# Plot 6: Heatmap Dukungan Jenis Kulit per Kategori
ax = axes[1, 2]
pivot = df.groupby('Label')[skin_cols].sum()
sns.heatmap(pivot, annot=True, fmt='d', cmap='YlOrRd',
            linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title("Dukungan Jenis Kulit per Kategori", fontweight='bold')
ax.set_xlabel("Jenis Kulit"); ax.set_ylabel("Kategori")
ax.tick_params(axis='x', rotation=30)

plt.tight_layout()
plt.savefig("output/eda_dashboard.png", bbox_inches='tight')
plt.close()
print("\n     ✓ Visualisasi EDA disimpan → output/eda_dashboard.png")

# ── Ringkasan EDA ─────────────────────────────────────────────────────────────
print("\n[INFO] Ringkasan EDA:")
print(f"       • Kategori terbanyak : {label_counts.index[0]} ({label_counts.iloc[0]} produk)")
print(f"       • Brand terbanyak    : {top_brands.index[0]} ({top_brands.iloc[0]} produk)")
print(f"       • Harga rata-rata    : ${df['Price'].mean():.0f} (min ${df['Price'].min()} – maks ${df['Price'].max()})")
print(f"       • Rating rata-rata   : {df['Rank'].mean():.2f} / 5.00")
print(f"       • Kulit paling umum  : {skin_support.index[0]} ({skin_support.iloc[0]} produk)")

print("\n✓ Pre-processing & EDA selesai.\n")
