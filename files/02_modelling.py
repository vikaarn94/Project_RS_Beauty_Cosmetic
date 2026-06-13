# =============================================================================
# SISTEM REKOMENDASI PRODUK KOSMETIK BERDASARKAN JENIS KULIT
# MENGGUNAKAN CONTENT-BASED FILTERING
# Nama  : Syavikarani Cahya Putri | NRP: 3325600054
# Mata Kuliah: Sistem Rekomendasi - Semester Genap TA. 2025/2026
# =============================================================================
# FILE 2: FEATURE ENGINEERING & MODELLING (TF-IDF + COSINE SIMILARITY)
# =============================================================================

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pickle
import os
import warnings

warnings.filterwarnings('ignore')
os.makedirs("output", exist_ok=True)

# =============================================================================
# 1. LOAD DATASET BERSIH
# =============================================================================
print("=" * 65)
print("  FEATURE ENGINEERING & MODELLING")
print("=" * 65)

# Gunakan dataset bersih dari file 01, atau load ulang jika belum ada
if os.path.exists("output/cosmetics_clean.csv"):
    df = pd.read_csv("output/cosmetics_clean.csv")
    print(f"\n[INFO] Dataset bersih dimuat dari output/cosmetics_clean.csv")
else:
    df = pd.read_csv("cosmetics.csv")
    skin_cols = ['Combination', 'Dry', 'Normal', 'Oily', 'Sensitive']
    skin_map  = {'Combination': 'combination', 'Dry': 'dry',
                 'Normal': 'normal', 'Oily': 'oily', 'Sensitive': 'sensitive'}
    df['Label']       = df['Label'].str.strip().str.title()
    df['Brand']       = df['Brand'].str.strip().str.upper()
    df['Name']        = df['Name'].str.strip()
    df['Ingredients'] = df['Ingredients'].str.strip().str.lower()
    df['skin_type']   = df.apply(
        lambda r: ' '.join([skin_map[c] for c in skin_cols if r[c] == 1]), axis=1
    )
    print(f"\n[INFO] Dataset dimuat ulang dari cosmetics.csv")

print(f"       Jumlah produk: {df.shape[0]:,}")

# =============================================================================
# 2. FEATURE ENGINEERING — combined_features
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 3 — FEATURE ENGINEERING")
print("─" * 65)

# Gabungkan: Label + Brand + Name + skin_type + Ingredients
# Bobot diberikan dengan pengulangan teks (Label & skin_type diulang agar lebih dominan)
def build_combined_features(row):
    label_clean       = row['Label'].lower().replace(' ', '_')
    brand_clean       = row['Brand'].lower().replace(' ', '_').replace("'", '')
    name_clean        = row['Name'].lower().replace(' ', '_')
    skin_clean        = row['skin_type']                      # sudah lowercase
    ingredients_clean = row['Ingredients']                    # sudah lowercase

    # Label & skin_type diulang 2x → bobot lebih besar dalam TF-IDF
    return f"{label_clean} {label_clean} {brand_clean} {name_clean} " \
           f"{skin_clean} {skin_clean} {ingredients_clean}"

df['combined_features'] = df.apply(build_combined_features, axis=1)

print("\n[INFO] combined_features berhasil dibuat.")
print(f"       Contoh (produk ke-0):")
sample = df['combined_features'].iloc[0]
print(f"       {sample[:200]}...")

# =============================================================================
# 3. MODELLING — TF-IDF VECTORIZER
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 4 — MODELLING: TF-IDF VECTORIZER")
print("─" * 65)

tfidf = TfidfVectorizer(
    analyzer    = 'word',
    ngram_range = (1, 2),      # unigram & bigram → tangkap frasa bahan
    min_df      = 2,           # abaikan term yang muncul < 2 dokumen
    max_df      = 0.95,        # abaikan term terlalu umum (>95% dokumen)
    sublinear_tf= True,        # log normalisasi TF
    strip_accents='unicode',
)

print("\n[INFO] Menghitung TF-IDF matrix...")
tfidf_matrix = tfidf.fit_transform(df['combined_features'])

print(f"       ✓ Shape TF-IDF matrix : {tfidf_matrix.shape}")
print(f"       ✓ Jumlah fitur (vocab): {len(tfidf.vocabulary_):,}")

# =============================================================================
# 4. MODELLING — COSINE SIMILARITY
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 4 — MODELLING: COSINE SIMILARITY")
print("─" * 65)

print("\n[INFO] Menghitung Cosine Similarity matrix...")
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
print(f"       ✓ Shape Cosine Similarity : {cosine_sim.shape}")

# Index produk berdasarkan nama (untuk lookup cepat)
indices = pd.Series(df.index, index=df['Name']).drop_duplicates()

# =============================================================================
# 5. FUNGSI REKOMENDASI
# =============================================================================
print("\n" + "─" * 65)
print("  TAHAP 5 — FUNGSI REKOMENDASI")
print("─" * 65)

def get_recommendations(product_name: str,
                         skin_type    : str = None,
                         category     : str = None,
                         top_n        : int = 10) -> pd.DataFrame:
    """
    Mengembalikan rekomendasi produk kosmetik berdasarkan Content-Based Filtering.

    Parameters
    ----------
    product_name : str   Nama produk referensi (harus ada di dataset)
    skin_type    : str   Filter jenis kulit: 'combination', 'dry', 'normal',
                                             'oily', 'sensitive'  (opsional)
    category     : str   Filter kategori: 'Moisturizer', 'Cleanser', dll. (opsional)
    top_n        : int   Jumlah rekomendasi yang dikembalikan (default 10)

    Returns
    -------
    pd.DataFrame  Tabel rekomendasi beserta skor kemiripan
    """
    if product_name not in indices:
        # Fuzzy fallback: cari nama yang mengandung kata kunci
        matches = df[df['Name'].str.contains(product_name, case=False, na=False)]
        if matches.empty:
            print(f"[ERROR] Produk '{product_name}' tidak ditemukan di dataset.")
            return pd.DataFrame()
        product_name = matches.iloc[0]['Name']
        print(f"[INFO] Produk terdekat yang ditemukan: '{product_name}'")

    idx        = indices[product_name]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:]               # hapus produk itu sendiri

    # Ambil kandidat lebih banyak dulu sebelum filter
    candidates = [i[0] for i in sim_scores[:top_n * 5]]
    sim_vals   = [i[1] for i in sim_scores[:top_n * 5]]

    result = df.iloc[candidates][
        ['Name', 'Brand', 'Label', 'Price', 'Rank', 'skin_type']
    ].copy()
    result['similarity_score'] = [round(s, 4) for s in sim_vals]

    # Filter jenis kulit
    if skin_type:
        result = result[result['skin_type'].str.contains(skin_type.lower(), na=False)]

    # Filter kategori
    if category:
        result = result[result['Label'].str.lower() == category.lower()]

    result = result.head(top_n).reset_index(drop=True)
    result.index += 1
    return result


def get_recommendations_by_skin(skin_type: str,
                                 category : str = None,
                                 min_rank : float = 3.5,
                                 top_n    : int = 10) -> pd.DataFrame:
    """
    Rekomendasi produk langsung berdasarkan jenis kulit (tanpa produk referensi).
    Diurutkan berdasarkan Rank (rating tertinggi).

    Parameters
    ----------
    skin_type : str    Jenis kulit: 'combination', 'dry', 'normal', 'oily', 'sensitive'
    category  : str    Filter kategori produk (opsional)
    min_rank  : float  Rating minimum (default 3.5)
    top_n     : int    Jumlah hasil (default 10)
    """
    valid_skins = ['combination', 'dry', 'normal', 'oily', 'sensitive']
    if skin_type.lower() not in valid_skins:
        print(f"[ERROR] Jenis kulit tidak valid. Pilih: {valid_skins}")
        return pd.DataFrame()

    filtered = df[df['skin_type'].str.contains(skin_type.lower(), na=False)].copy()

    if category:
        filtered = filtered[filtered['Label'].str.lower() == category.lower()]

    filtered = filtered[filtered['Rank'] >= min_rank]
    filtered = filtered.sort_values('Rank', ascending=False)
    result   = filtered[['Name', 'Brand', 'Label', 'Price', 'Rank', 'skin_type']
                        ].head(top_n).reset_index(drop=True)
    result.index += 1
    return result

# =============================================================================
# 6. SIMPAN MODEL
# =============================================================================
print("\n[INFO] Menyimpan model dan artefak...")

with open("output/tfidf_vectorizer.pkl", "wb") as f:
    pickle.dump(tfidf, f)

np.save("output/cosine_sim_matrix.npy", cosine_sim)
df.to_csv("output/cosmetics_clean.csv", index=False)
indices.to_csv("output/product_indices.csv", header=True)

print("     ✓ TF-IDF vectorizer     → output/tfidf_vectorizer.pkl")
print("     ✓ Cosine similarity mat → output/cosine_sim_matrix.npy")
print("     ✓ Dataset bersih        → output/cosmetics_clean.csv")

# =============================================================================
# 7. DEMO PENGUJIAN REKOMENDASI
# =============================================================================
print("\n" + "─" * 65)
print("  DEMO — UJI COBA REKOMENDASI")
print("─" * 65)

# Demo 1: Rekomendasi berdasarkan produk referensi
test_product = "Crème de la Mer"
print(f"\n[Demo 1] Rekomendasi mirip produk: '{test_product}' (filter kulit: normal)")
rec1 = get_recommendations(test_product, skin_type='normal', top_n=5)
if not rec1.empty:
    print(rec1.to_string())

# Demo 2: Rekomendasi berdasarkan jenis kulit saja
print(f"\n[Demo 2] Rekomendasi untuk kulit OILY, kategori Cleanser (rating ≥ 4.0)")
rec2 = get_recommendations_by_skin('oily', category='cleanser', min_rank=4.0, top_n=5)
if not rec2.empty:
    print(rec2.to_string())

print("\n✓ Modelling selesai. Model siap digunakan di Streamlit dashboard.\n")
