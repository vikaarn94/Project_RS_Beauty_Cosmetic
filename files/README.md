# 💄 Sistem Rekomendasi Produk Kosmetik
### Content-Based Filtering | TF-IDF + Cosine Similarity
**Syavikarani Cahya Putri · NRP 3325600054**
Mata Kuliah Sistem Rekomendasi · Semester Genap TA. 2025/2026

---

## 📁 Struktur File

```
├── cosmetics.csv               ← Dataset utama (letakkan di sini)
├── 01_preprocessing_eda.py     ← Pre-processing & Visualisasi EDA
├── 02_modelling.py             ← Feature Engineering + TF-IDF + Cosine Similarity
├── 03_dashboard.py             ← Dashboard Interaktif (Streamlit)
├── requirements.txt            ← Daftar library
└── output/                     ← Hasil generate otomatis
    ├── cosmetics_clean.csv
    ├── eda_dashboard.png
    ├── tfidf_vectorizer.pkl
    └── cosine_sim_matrix.npy
```

---

## ⚙️ Cara Menjalankan

### 1. Install library
```bash
pip install -r requirements.txt
```

### 2. Jalankan Pre-processing & EDA
```bash
python 01_preprocessing_eda.py
```

### 3. Jalankan Modelling
```bash
python 02_modelling.py
```

### 4. Jalankan Dashboard Streamlit
```bash
streamlit run 03_dashboard.py
```

---

## 🔄 Alur Metodologi

```
Dataset Kosmetik (1.472 produk)
        │
        ▼
┌──────────────────┐
│  Pre-processing  │  → Missing value, duplikat, normalisasi teks
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│      EDA         │  → Distribusi kategori, brand, harga, jenis kulit
└────────┬─────────┘
         │
         ▼
┌──────────────────────────┐
│  Feature Engineering     │  → combined_features
│  (Label + Brand + Name   │     (Label×2 + Brand + Name +
│   + SkinType + Ingr.)    │      SkinType×2 + Ingredients)
└────────┬─────────────────┘
         │
         ▼
┌──────────────────┐
│  TF-IDF          │  → Representasi numerik teks
│  Vectorizer      │     (ngram 1-2, sublinear_tf)
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Cosine Similarity│  → Matriks kemiripan antar produk (1472×1472)
└────────┬─────────┘
         │
         ▼
┌──────────────────────────┐
│  Sistem Rekomendasi      │
│  Mode 1: by Produk       │  → Input nama produk → top-N mirip
│  Mode 2: by Jenis Kulit  │  → Input skin type → top-N terbaik
└────────┬─────────────────┘
         │
         ▼
┌──────────────────┐
│ Streamlit        │  → Dashboard interaktif (visualisasi + rekomendasi)
│ Dashboard        │
└──────────────────┘
```

---

## 📊 Dataset
- **Sumber**: [Kaggle - Cosmetics Dataset](https://www.kaggle.com/datasets/kingabzpro/cosmetics-datasets)
- **Jumlah**: 1.472 produk, 11 kolom
- **Kategori**: Moisturizer, Cleanser, Treatment, Face Mask, Eye Cream, Sun Protect
- **Jenis Kulit**: Combination, Dry, Normal, Oily, Sensitive
