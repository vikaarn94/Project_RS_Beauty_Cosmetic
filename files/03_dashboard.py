# =============================================================================
# SISTEM REKOMENDASI PRODUK KOSMETIK BERDASARKAN JENIS KULIT
# MENGGUNAKAN CONTENT-BASED FILTERING
# Nama  : Syavikarani Cahya Putri | NRP: 3325600054
# Mata Kuliah: Sistem Rekomendasi - Semester Genap TA. 2025/2026
# =============================================================================
# Jalankan: streamlit run 03_dashboard.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import pickle, os, warnings
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

warnings.filterwarnings('ignore')

# Deteksi versi matplotlib untuk kompatibilitas
_MPL_VERSION = tuple(int(x) for x in matplotlib.__version__.split('.')[:2])

def _boxplot_labels_kwarg(labels):
    """Return correct keyword arg for boxplot labels depending on matplotlib version."""
    if _MPL_VERSION >= (3, 9):
        return {'tick_labels': labels}
    else:
        return {'labels': labels}

def _get_cmap(name):
    """Compatible cmap getter for all matplotlib versions."""
    try:
        return matplotlib.colormaps[name]
    except AttributeError:
        return plt.cm.get_cmap(name)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="BeautyRec · Kosmetik Recommender",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
# GLOBAL CSS — Aesthetic: Luxury Editorial / Rose-Noir
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,300;0,400;0,600;1,300;1,400&family=DM+Sans:wght@300;400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}
.stApp {
    background: #0f0c0e;
    color: #f0ebe8;
}
section[data-testid="stSidebar"] {
    background: #18131a !important;
    border-right: 1px solid #2e1e2e;
}
section[data-testid="stSidebar"] * { color: #e8dde6 !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #18131a; }
::-webkit-scrollbar-thumb { background: #8b3a62; border-radius: 10px; }

/* ── Hero Banner ── */
.hero-wrap {
    background: linear-gradient(135deg, #1a0a12 0%, #2d0e22 40%, #1a0a12 100%);
    border: 1px solid #3d1a2e;
    border-radius: 20px;
    padding: 3rem 3.5rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-wrap::before {
    content: '';
    position: absolute; inset: 0;
    background: radial-gradient(ellipse at 80% 50%, rgba(180,60,100,0.18) 0%, transparent 65%),
                radial-gradient(ellipse at 20% 80%, rgba(120,30,80,0.12) 0%, transparent 55%);
    pointer-events: none;
}
.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 3.2rem; font-weight: 300; letter-spacing: 0.02em;
    color: #f5e6ef; margin: 0; line-height: 1.1;
}
.hero-title span { color: #d4688e; font-style: italic; }
.hero-sub {
    font-size: 0.88rem; color: #9c7a8a; letter-spacing: 0.12em;
    text-transform: uppercase; margin-top: 0.6rem;
}
.hero-badge {
    display: inline-block; background: rgba(180,60,100,0.15);
    border: 1px solid rgba(180,60,100,0.35); border-radius: 999px;
    padding: 4px 14px; font-size: 0.75rem; color: #d4688e;
    letter-spacing: 0.08em; margin-top: 1rem;
}

/* ── Section Header ── */
.section-head {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.7rem; font-weight: 400; color: #f0e0e8;
    border-bottom: 1px solid #3d1a2e; padding-bottom: 0.5rem;
    margin: 2rem 0 1.2rem;
}
.section-head em { color: #d4688e; font-style: italic; }

/* ── Metric Cards ── */
.metric-row { display: flex; gap: 1rem; margin-bottom: 1.5rem; flex-wrap: wrap; }
.metric-card {
    flex: 1; min-width: 130px;
    background: linear-gradient(135deg, #1e1018, #261220);
    border: 1px solid #3a1828; border-radius: 14px;
    padding: 1.1rem 1.3rem; position: relative; overflow: hidden;
}
.metric-card::after {
    content: ''; position: absolute; bottom: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #8b3a62, #d4688e, #8b3a62);
}
.metric-label { font-size: 0.72rem; color: #9c7a8a; text-transform: uppercase; letter-spacing: 0.1em; }
.metric-value { font-family: 'Cormorant Garamond', serif; font-size: 1.95rem;
                font-weight: 300; color: #f5e6ef; line-height: 1.1; margin-top: 2px; }
.metric-sub { font-size: 0.75rem; color: #7a5a6a; margin-top: 2px; }

/* ── Product Cards ── */
.prod-card {
    background: linear-gradient(135deg, #1a0f14, #220e1a);
    border: 1px solid #2e1520; border-radius: 14px;
    padding: 1.2rem 1.4rem; margin-bottom: 0.85rem;
    transition: border-color 0.25s, transform 0.2s;
    position: relative; overflow: hidden;
}
.prod-card:hover { border-color: #8b3a62; transform: translateX(3px); }
.prod-rank {
    position: absolute; top: 1rem; right: 1.2rem;
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.8rem; font-weight: 300; color: rgba(212,104,142,0.2);
}
.prod-name {
    font-family: 'Cormorant Garamond', serif;
    font-size: 1.2rem; font-weight: 400; color: #f5e6ef;
    margin-bottom: 3px;
}
.prod-brand { font-size: 0.78rem; color: #d4688e; text-transform: uppercase;
              letter-spacing: 0.1em; margin-bottom: 8px; }
.prod-meta { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-bottom: 8px; }
.tag {
    display: inline-block; padding: 3px 10px; border-radius: 999px;
    font-size: 0.72rem; letter-spacing: 0.06em;
}
.tag-cat  { background: rgba(139,58,98,0.2);  border: 1px solid rgba(139,58,98,0.4);  color: #d4688e; }
.tag-skin { background: rgba(80,120,160,0.15); border: 1px solid rgba(80,120,160,0.3); color: #8ab4d4; }
.tag-price{ background: rgba(80,160,100,0.12); border: 1px solid rgba(80,160,100,0.3); color: #80c494; }
.tag-star { background: rgba(220,180,60,0.12); border: 1px solid rgba(220,180,60,0.3); color: #e0c060; }

/* Similarity bar */
.sim-wrap { margin-top: 8px; }
.sim-label { font-size: 0.72rem; color: #6a4a5a; margin-bottom: 3px; }
.sim-track { background: #2e1520; border-radius: 3px; height: 4px; }
.sim-fill  { height: 4px; border-radius: 3px;
             background: linear-gradient(90deg, #8b3a62, #d4688e); }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    background: #18131a; border-bottom: 1px solid #2e1520;
    gap: 0; padding: 0 1rem;
}
.stTabs [data-baseweb="tab"] {
    color: #7a5a6a !important; font-size: 0.85rem;
    letter-spacing: 0.06em; padding: 0.8rem 1.4rem;
    border-bottom: 2px solid transparent;
}
.stTabs [aria-selected="true"] {
    color: #d4688e !important;
    border-bottom: 2px solid #d4688e !important;
    background: transparent !important;
}

/* ── Buttons ── */
.stButton > button {
    background: linear-gradient(135deg, #8b3a62, #d4688e) !important;
    color: #fff !important; border: none !important;
    border-radius: 10px !important; padding: 0.65rem 2rem !important;
    font-family: 'DM Sans', sans-serif !important; font-size: 0.88rem !important;
    letter-spacing: 0.06em !important; font-weight: 500 !important;
    transition: opacity 0.2s !important; width: 100%;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ── Selectbox / Slider ── */
.stSelectbox label, .stSlider label, .stRadio label { color: #9c7a8a !important; font-size: 0.82rem !important; }
.stSelectbox > div > div {
    background: #1e1018 !important; border-color: #3a1828 !important;
    color: #f0e0e8 !important; border-radius: 10px !important;
}

/* ── Info box ── */
.info-box {
    background: rgba(139,58,98,0.1); border: 1px solid rgba(139,58,98,0.25);
    border-radius: 12px; padding: 1rem 1.3rem; font-size: 0.85rem;
    color: #c09090; margin-bottom: 1rem;
}
.info-box b { color: #d4688e; }

/* ── Divider ── */
hr { border-color: #2e1520 !important; }

/* ── Matplotlib dark bg ── */
.element-container img { border-radius: 12px; }

/* ── Table ── */
.stDataFrame { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# DATA & MODEL LOADING
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    path = "output/cosmetics_clean.csv" if os.path.exists("output/cosmetics_clean.csv") \
           else "cosmetics.csv"
    df = pd.read_csv(path)
    skin_cols = ['Combination','Dry','Normal','Oily','Sensitive']
    skin_map  = {'Combination':'combination','Dry':'dry',
                 'Normal':'normal','Oily':'oily','Sensitive':'sensitive'}
    if 'skin_type' not in df.columns:
        df['skin_type'] = df.apply(
            lambda r: ' '.join([skin_map[c] for c in skin_cols if r[c]==1]), axis=1)
    df['Label'] = df['Label'].str.strip().str.title()
    df['Brand'] = df['Brand'].str.strip().str.upper()
    df['Name']  = df['Name'].str.strip()
    df['Ingredients'] = df['Ingredients'].fillna('').str.lower()
    return df

@st.cache_resource
def build_model(df):
    def combined(row):
        lb = row['Label'].lower().replace(' ','_')
        br = row['Brand'].lower().replace(' ','_').replace("'",'')
        nm = row['Name'].lower().replace(' ','_')
        sk = row['skin_type']
        ig = row['Ingredients']
        return f"{lb} {lb} {br} {nm} {sk} {sk} {ig}"

    df2 = df.copy()
    if 'combined_features' not in df2.columns:
        df2['combined_features'] = df2.apply(combined, axis=1)

    if os.path.exists("output/tfidf_vectorizer.pkl") and \
       os.path.exists("output/cosine_sim_matrix.npy"):
        with open("output/tfidf_vectorizer.pkl","rb") as f:
            tfidf = pickle.load(f)
        cosine_sim = np.load("output/cosine_sim_matrix.npy")
    else:
        tfidf = TfidfVectorizer(analyzer='word', ngram_range=(1,2),
                                min_df=2, max_df=0.95, sublinear_tf=True)
        mat   = tfidf.fit_transform(df2['combined_features'])
        cosine_sim = cosine_similarity(mat, mat)

    indices = pd.Series(df2.index, index=df2['Name']).drop_duplicates()
    return tfidf, cosine_sim, indices, df2

df = load_data()
tfidf, cosine_sim, indices, df_model = build_model(df)
skin_cols = ['Combination','Dry','Normal','Oily','Sensitive']

SKIN_OPTIONS = {
    "🔵 Combination (Kombinasi)" : "combination",
    "🟤 Dry (Kering)"            : "dry",
    "🟢 Normal"                  : "normal",
    "🔴 Oily (Berminyak)"        : "oily",
    "🟣 Sensitive (Sensitif)"    : "sensitive",
}
CATEGORIES = ["Semua"] + sorted(df['Label'].unique().tolist())

# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════
def get_rec_by_product(product_name, skin_type=None, category=None, top_n=10):
    if product_name not in indices:
        matches = df[df['Name'].str.contains(product_name, case=False, na=False)]
        if matches.empty: return pd.DataFrame()
        product_name = matches.iloc[0]['Name']
    idx   = indices[product_name]
    sims  = sorted(enumerate(cosine_sim[idx]), key=lambda x: x[1], reverse=True)[1:]
    cands = [i[0] for i in sims[:top_n*6]]
    vals  = [i[1] for i in sims[:top_n*6]]
    res   = df.iloc[cands][['Name','Brand','Label','Price','Rank','skin_type']].copy()
    res['Similarity'] = [round(s,4) for s in vals]
    if skin_type:
        res = res[res['skin_type'].str.contains(skin_type, na=False)]
    if category and category != "Semua":
        res = res[res['Label'] == category]
    return res.head(top_n).reset_index(drop=True)

def get_rec_by_skin(skin_type, category=None, min_rank=3.5, top_n=10):
    f = df[df['skin_type'].str.contains(skin_type, na=False)].copy()
    if category and category != "Semua":
        f = f[f['Label'] == category]
    f = f[f['Rank'] >= min_rank].sort_values('Rank', ascending=False)
    res = f[['Name','Brand','Label','Price','Rank','skin_type']].head(top_n).reset_index(drop=True)
    res['Similarity'] = None
    return res

# ══════════════════════════════════════════════════════════════════════════════
# MATPLOTLIB DARK STYLE
# ══════════════════════════════════════════════════════════════════════════════
DARK_BG   = "#0f0c0e"
CARD_BG   = "#1a0f14"
ACCENT    = "#d4688e"
ACCENT2   = "#8b3a62"
TEXT_MAIN = "#f0e0e8"
TEXT_MUTE = "#7a5a6a"
GRID_CLR  = "#2e1520"
PALETTE   = ["#d4688e","#e8a0b8","#8b3a62","#f0c8d8","#5c2040","#c46080"]
SKIN_CLR  = ["#d4688e","#8ab4d4","#80c494","#e0c060","#b08ad4"]

def apply_dark(ax, title="", xlabel="", ylabel=""):
    ax.set_facecolor(CARD_BG)
    ax.figure.patch.set_facecolor(DARK_BG)
    for spine in ax.spines.values():
        spine.set_edgecolor(GRID_CLR)
    ax.tick_params(colors=TEXT_MUTE, labelsize=9)
    ax.xaxis.label.set_color(TEXT_MUTE)
    ax.yaxis.label.set_color(TEXT_MUTE)
    ax.grid(color=GRID_CLR, linewidth=0.5, alpha=0.7)
    if title:   ax.set_title(title,   color=TEXT_MAIN, fontsize=11, fontweight='bold', pad=10)
    if xlabel:  ax.set_xlabel(xlabel, color=TEXT_MUTE,  fontsize=9)
    if ylabel:  ax.set_ylabel(ylabel, color=TEXT_MUTE,  fontsize=9)

# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='text-align:center;padding:1.5rem 0 1rem'>
        <div style='font-size:2.8rem'>🌸</div>
        <div style='font-family:"Cormorant Garamond",serif;font-size:1.4rem;
                    color:#f5e6ef;font-weight:300;letter-spacing:0.05em'>BeautyRec</div>
        <div style='font-size:0.72rem;color:#7a5a6a;letter-spacing:0.12em;
                    text-transform:uppercase;margin-top:3px'>Content-Based Filtering</div>
    </div>
    <hr style='border-color:#2e1520;margin:0.5rem 0 1.2rem'>
    """, unsafe_allow_html=True)

    mode = st.radio("**Mode Rekomendasi**",
                    ["🔍 Berdasarkan Produk", "🌿 Berdasarkan Jenis Kulit"],
                    label_visibility="visible")

    st.markdown("<div style='height:0.8rem'></div>", unsafe_allow_html=True)
    st.markdown("**Filter**")

    skin_label = st.selectbox("Jenis Kulit", list(SKIN_OPTIONS.keys()))
    skin_val   = SKIN_OPTIONS[skin_label]
    category   = st.selectbox("Kategori", CATEGORIES)
    top_n      = st.slider("Jumlah Rekomendasi", 5, 20, 10)

    if mode == "🌿 Berdasarkan Jenis Kulit":
        min_rank = st.slider("Rating Minimum ⭐", 0.0, 5.0, 3.5, 0.1)
    else:
        min_rank = 0.0

    st.markdown("""
    <hr style='border-color:#2e1520;margin:1.2rem 0 0.8rem'>
    <div style='font-size:0.75rem;color:#4a3040;text-align:center;line-height:1.7'>
        Syavikarani Cahya Putri<br>NRP 3324600054<br>
        Sistem Rekomendasi · 2025/2026
    </div>
    """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# HERO
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero-wrap">
    <div class="hero-title">Sistem Rekomendasi<br><span>Produk Kosmetik</span></div>
    <div class="hero-sub">Content-Based Filtering · TF-IDF Vectorizer · Cosine Similarity</div>
    <div class="hero-badge">🌸 1.472 Produk · 6 Kategori · 5 Jenis Kulit</div>
</div>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯  Rekomendasi",
    "📊  EDA Dataset",
    "🔬  Analisis Model",
    "ℹ️   Tentang"
])

# ─────────────────────────────────────────────────────────────────────────────
# TAB 1 — REKOMENDASI
# ─────────────────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section-head">Cari <em>Rekomendasi</em></div>', unsafe_allow_html=True)

    if mode == "🔍 Berdasarkan Produk":
        st.markdown(f"""<div class="info-box">
            Mode ini mencari produk yang paling mirip dengan produk referensi menggunakan
            <b>Cosine Similarity</b>. Filter jenis kulit: <b>{skin_label}</b>.
        </div>""", unsafe_allow_html=True)

        product_list     = sorted(df['Name'].tolist())
        selected_product = st.selectbox("Pilih Produk Referensi", product_list,
                                        label_visibility="visible")

        col_btn, _ = st.columns([1,2])
        with col_btn:
            run = st.button("✦ Cari Rekomendasi", type="primary")

        if run:
            with st.spinner("Menghitung kemiripan..."):
                results = get_rec_by_product(
                    selected_product, skin_val,
                    category if category != "Semua" else None,
                    top_n
                )

            if results.empty:
                st.warning("Tidak ada rekomendasi yang sesuai filter.")
            else:
                ref = df[df['Name'] == selected_product].iloc[0]
                ref_skins = [s.capitalize() for s in ref['skin_type'].split()]

                st.markdown('<div class="section-head" style="font-size:1.1rem">Produk <em>Referensi</em></div>',
                            unsafe_allow_html=True)
                st.markdown(f"""
                <div class="prod-card" style="border-color:#8b3a62;margin-bottom:1.5rem">
                    <div class="prod-name" style="font-size:1.4rem">{ref['Name']}</div>
                    <div class="prod-brand">{ref['Brand']}</div>
                    <div class="prod-meta">
                        <span class="tag tag-cat">{ref['Label']}</span>
                        <span class="tag tag-price">💵 ${ref['Price']}</span>
                        <span class="tag tag-star">⭐ {ref['Rank']}</span>
                        {''.join([f'<span class="tag tag-skin">{s}</span>' for s in ref_skins])}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown(f'<div class="section-head" style="font-size:1.1rem">Top {len(results)} <em>Rekomendasi</em></div>',
                            unsafe_allow_html=True)

                c_left, c_right = st.columns([3,2])

                with c_left:
                    for i, row in results.iterrows():
                        skins = [s.capitalize() for s in str(row['skin_type']).split()]
                        sim   = row['Similarity'] if row['Similarity'] else 0
                        w     = int(sim * 100)
                        st.markdown(f"""
                        <div class="prod-card">
                            <div class="prod-rank">#{i+1}</div>
                            <div class="prod-name">{row['Name']}</div>
                            <div class="prod-brand">{row['Brand']}</div>
                            <div class="prod-meta">
                                <span class="tag tag-cat">{row['Label']}</span>
                                <span class="tag tag-price">💵 ${row['Price']}</span>
                                <span class="tag tag-star">⭐ {row['Rank']}</span>
                                {''.join([f'<span class="tag tag-skin">{s}</span>' for s in skins])}
                            </div>
                            <div class="sim-wrap">
                                <div class="sim-label">Similarity: {sim:.4f}</div>
                                <div class="sim-track"><div class="sim-fill" style="width:{w}%"></div></div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                with c_right:
                    fig, ax = plt.subplots(figsize=(5, max(3, len(results)*0.45)))
                    fig.patch.set_facecolor(DARK_BG)
                    ax.set_facecolor(CARD_BG)

                    names_short = [n[:28]+"…" if len(n)>28 else n for n in results['Name']]
                    sims_vals   = results['Similarity'].fillna(0).values
                    cmap        = _get_cmap('RdPu')
                    colors      = [cmap(0.35 + 0.6*s/max(sims_vals+1e-9)) for s in sims_vals]

                    bars = ax.barh(range(len(names_short))[::-1], sims_vals,
                                   color=colors, edgecolor='none', height=0.65)
                    ax.set_yticks(range(len(names_short)))
                    ax.set_yticklabels(names_short[::-1], fontsize=8, color=TEXT_MUTE)
                    for bar, val in zip(bars, sims_vals[::-1]):
                        ax.text(bar.get_width()+0.003, bar.get_y()+bar.get_height()/2,
                                f"{val:.4f}", va='center', fontsize=8, color=ACCENT)
                    ax.set_xlim(0, max(sims_vals)*1.25 if max(sims_vals)>0 else 1)
                    apply_dark(ax, "Cosine Similarity Score", "Score")
                    for sp in ax.spines.values(): sp.set_visible(False)
                    plt.tight_layout()
                    st.pyplot(fig); plt.close()

                    fig2, ax2 = plt.subplots(figsize=(5, 3.5))
                    fig2.patch.set_facecolor(DARK_BG)
                    ax2.set_facecolor(CARD_BG)
                    sc = ax2.scatter(results['Price'], results['Rank'],
                                     c=results['Similarity'].fillna(0),
                                     cmap='RdPu', s=90, alpha=0.9, edgecolors='none')
                    cbar = plt.colorbar(sc, ax=ax2)
                    cbar.ax.tick_params(colors=TEXT_MUTE, labelsize=7)
                    cbar.set_label("Similarity", color=TEXT_MUTE, fontsize=8)
                    apply_dark(ax2, "Harga vs Rating Rekomendasi", "Harga (USD)", "Rating")
                    for sp in ax2.spines.values(): sp.set_edgecolor(GRID_CLR)
                    plt.tight_layout()
                    st.pyplot(fig2); plt.close()

    else:
        st.markdown(f"""<div class="info-box">
            Mode ini menampilkan produk <b>terbaik (rating tertinggi)</b> yang cocok
            untuk kulit <b>{skin_label}</b>. Tidak menggunakan cosine similarity.
        </div>""", unsafe_allow_html=True)

        col_btn, _ = st.columns([1,2])
        with col_btn:
            run2 = st.button("✦ Tampilkan Rekomendasi", type="primary")

        if run2:
            with st.spinner("Memfilter produk..."):
                results2 = get_rec_by_skin(skin_val,
                                           category if category != "Semua" else None,
                                           min_rank, top_n)

            if results2.empty:
                st.warning("Tidak ada produk yang sesuai. Coba turunkan rating minimum.")
            else:
                st.markdown(f'<div class="section-head" style="font-size:1.1rem">Top {len(results2)} Produk untuk <em>{skin_label}</em></div>',
                            unsafe_allow_html=True)

                c_left2, c_right2 = st.columns([3,2])

                with c_left2:
                    for i, row in results2.iterrows():
                        skins = [s.capitalize() for s in str(row['skin_type']).split()]
                        st.markdown(f"""
                        <div class="prod-card">
                            <div class="prod-rank">#{i+1}</div>
                            <div class="prod-name">{row['Name']}</div>
                            <div class="prod-brand">{row['Brand']}</div>
                            <div class="prod-meta">
                                <span class="tag tag-cat">{row['Label']}</span>
                                <span class="tag tag-price">💵 ${row['Price']}</span>
                                <span class="tag tag-star">⭐ {row['Rank']}</span>
                                {''.join([f'<span class="tag tag-skin">{s}</span>' for s in skins])}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)

                with c_right2:
                    fig, axes = plt.subplots(2, 1, figsize=(5, 7))
                    fig.patch.set_facecolor(DARK_BG)

                    names_s = [n[:25]+"…" if len(n)>25 else n for n in results2['Name']]

                    axes[0].set_facecolor(CARD_BG)
                    cmap_r = _get_cmap('RdPu')
                    rank_n = (results2['Rank'] - results2['Rank'].min()) / \
                             (results2['Rank'].max() - results2['Rank'].min() + 1e-9)
                    colors_r = [cmap_r(0.3 + 0.6*v) for v in rank_n]
                    axes[0].barh(range(len(names_s))[::-1], results2['Rank'].values,
                                 color=colors_r, edgecolor='none', height=0.65)
                    axes[0].set_yticks(range(len(names_s)))
                    axes[0].set_yticklabels(names_s[::-1], fontsize=7.5, color=TEXT_MUTE)
                    axes[0].set_xlim(0, 5.5)
                    for sp in axes[0].spines.values(): sp.set_visible(False)
                    apply_dark(axes[0], "Rating Produk ⭐", "Rating (0–5)")

                    axes[1].set_facecolor(CARD_BG)
                    colors_p = [SKIN_CLR[i % len(SKIN_CLR)] for i in range(len(results2))]
                    axes[1].barh(range(len(names_s))[::-1], results2['Price'].values,
                                 color=colors_p, edgecolor='none', height=0.65)
                    axes[1].set_yticks(range(len(names_s)))
                    axes[1].set_yticklabels(names_s[::-1], fontsize=7.5, color=TEXT_MUTE)
                    for sp in axes[1].spines.values(): sp.set_visible(False)
                    apply_dark(axes[1], "Harga Produk 💵", "Harga (USD)")

                    plt.tight_layout(h_pad=2.5)
                    st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 2 — EDA
# ─────────────────────────────────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section-head">Exploratory Data <em>Analysis</em></div>',
                unsafe_allow_html=True)

    total_prod   = df.shape[0]
    total_brand  = df['Brand'].nunique()
    avg_price    = df['Price'].mean()
    avg_rank     = df['Rank'].mean()
    top_cat      = df['Label'].value_counts().index[0]
    top_brand    = df['Brand'].value_counts().index[0]

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-label">Total Produk</div>
            <div class="metric-value">{total_prod:,}</div>
            <div class="metric-sub">dari Kaggle</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Jumlah Brand</div>
            <div class="metric-value">{total_brand}</div>
            <div class="metric-sub">brand unik</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Harga Rata-rata</div>
            <div class="metric-value">${avg_price:.0f}</div>
            <div class="metric-sub">USD</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Rating Rata-rata</div>
            <div class="metric-value">{avg_rank:.2f}</div>
            <div class="metric-sub">dari 5.0</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Kategori Terbanyak</div>
            <div class="metric-value" style="font-size:1.2rem;margin-top:6px">{top_cat}</div>
            <div class="metric-sub">{df['Label'].value_counts().iloc[0]} produk</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Brand Terbanyak</div>
            <div class="metric-value" style="font-size:1rem;margin-top:8px">{top_brand}</div>
            <div class="metric-sub">{df['Brand'].value_counts().iloc[0]} produk</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        lc = df['Label'].value_counts()
        bars = ax.bar(lc.index, lc.values, color=PALETTE[:len(lc)], edgecolor='none', width=0.6)
        for bar, val in zip(bars, lc.values):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
                    str(val), ha='center', fontsize=9, color=TEXT_MAIN, fontweight='bold')
        apply_dark(ax, "Distribusi Kategori Produk", "Kategori", "Jumlah")
        ax.tick_params(axis='x', rotation=20, labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col2:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        tb = df['Brand'].value_counts().head(10)
        colors_b = [PALETTE[i % len(PALETTE)] for i in range(len(tb))]
        ax.barh(tb.index[::-1], tb.values[::-1], color=colors_b[::-1], edgecolor='none', height=0.65)
        for i, val in enumerate(tb.values[::-1]):
            ax.text(val+0.3, i, str(val), va='center', fontsize=8.5, color=ACCENT)
        apply_dark(ax, "Top 10 Brand Terbanyak", "Jumlah Produk")
        ax.tick_params(axis='y', labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    col3, col4 = st.columns(2)

    with col3:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        ss = df[skin_cols].sum().sort_values(ascending=False)
        ax.bar(ss.index, ss.values, color=SKIN_CLR, edgecolor='none', width=0.6)
        for i, (idx, val) in enumerate(ss.items()):
            ax.text(i, val+3, str(val), ha='center', fontsize=9,
                    color=TEXT_MAIN, fontweight='bold')
        apply_dark(ax, "Jumlah Produk per Jenis Kulit", "Jenis Kulit", "Jumlah")
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col4:
        fig, axes = plt.subplots(1, 2, figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG)
        for ax in axes: ax.set_facecolor(CARD_BG)

        axes[0].hist(df['Price'], bins=35, color=ACCENT2, edgecolor='none', alpha=0.9)
        axes[0].axvline(df['Price'].mean(), color=ACCENT, ls='--', lw=1.5,
                        label=f"Mean ${df['Price'].mean():.0f}")
        axes[0].legend(fontsize=7.5, facecolor=CARD_BG, edgecolor=GRID_CLR,
                       labelcolor=TEXT_MUTE)
        apply_dark(axes[0], "Harga (USD)", "USD", "Freq")
        for sp in axes[0].spines.values(): sp.set_visible(False)

        axes[1].hist(df[df['Rank']>0]['Rank'], bins=25,
                     color="#e0c060", edgecolor='none', alpha=0.9)
        axes[1].axvline(df['Rank'].mean(), color='#f0d080', ls='--', lw=1.5,
                        label=f"Mean {df['Rank'].mean():.2f}")
        axes[1].legend(fontsize=7.5, facecolor=CARD_BG, edgecolor=GRID_CLR,
                       labelcolor=TEXT_MUTE)
        apply_dark(axes[1], "Rating (0–5)", "Rating", "Freq")
        for sp in axes[1].spines.values(): sp.set_visible(False)

        plt.tight_layout(); st.pyplot(fig); plt.close()

    col5, col6 = st.columns(2)

    with col5:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        pivot = df.groupby('Label')[skin_cols].sum()
        sns.heatmap(pivot, annot=True, fmt='d', cmap='RdPu',
                    linewidths=0.4, linecolor=DARK_BG,
                    ax=ax, cbar_kws={'shrink':0.8})
        ax.set_title("Dukungan Jenis Kulit per Kategori",
                     color=TEXT_MAIN, fontsize=11, fontweight='bold', pad=10)
        ax.tick_params(colors=TEXT_MUTE, labelsize=8)
        ax.tick_params(axis='x', rotation=25)
        ax.set_xlabel(""); ax.set_ylabel("")
        ax.figure.patch.set_facecolor(DARK_BG)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col6:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        order = df.groupby('Label')['Price'].median().sort_values(ascending=False).index
        bp = ax.boxplot(
            [df[df['Label']==l]['Price'].values for l in order],
            patch_artist=True,
            medianprops=dict(color=ACCENT, linewidth=2),
            whiskerprops=dict(color=TEXT_MUTE), capprops=dict(color=TEXT_MUTE),
            flierprops=dict(marker='o', color=ACCENT2, alpha=0.4, markersize=3),
            **_boxplot_labels_kwarg(list(order))
        )
        for patch, col in zip(bp['boxes'], PALETTE):
            patch.set_facecolor(col); patch.set_alpha(0.6)
        apply_dark(ax, "Distribusi Harga per Kategori", "Kategori", "Harga (USD)")
        ax.tick_params(axis='x', rotation=20, labelsize=8)
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="section-head" style="font-size:1.1rem">Preview <em>Dataset</em></div>',
                unsafe_allow_html=True)
    with st.expander("📋 Tampilkan 100 baris pertama"):
        st.dataframe(
            df[['Name','Brand','Label','Price','Rank','skin_type']].head(100),
            use_container_width=True, height=320
        )

# ─────────────────────────────────────────────────────────────────────────────
# TAB 3 — ANALISIS MODEL
# ─────────────────────────────────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section-head">Analisis <em>Model</em></div>',
                unsafe_allow_html=True)

    st.markdown(f"""
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-label">TF-IDF Features</div>
            <div class="metric-value">{len(tfidf.vocabulary_):,}</div>
            <div class="metric-sub">vocab size</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Matrix Shape</div>
            <div class="metric-value" style="font-size:1.2rem;margin-top:8px">{cosine_sim.shape[0]}×{cosine_sim.shape[1]}</div>
            <div class="metric-sub">cosine sim</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">N-gram Range</div>
            <div class="metric-value">(1, 2)</div>
            <div class="metric-sub">unigram & bigram</div>
        </div>
        <div class="metric-card">
            <div class="metric-label">Similarity Rata-rata</div>
            <div class="metric-value">{np.mean(cosine_sim[cosine_sim < 1.0]):.4f}</div>
            <div class="metric-sub">antar produk</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col_a, col_b = st.columns(2)

    with col_a:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        sim_flat = cosine_sim[cosine_sim < 1.0].flatten()
        sim_sample = np.random.choice(sim_flat, size=min(50000, len(sim_flat)), replace=False)
        ax.hist(sim_sample, bins=60, color=ACCENT2, edgecolor='none', alpha=0.9)
        ax.axvline(sim_sample.mean(), color=ACCENT, ls='--', lw=1.5,
                   label=f"Mean: {sim_sample.mean():.4f}")
        ax.legend(fontsize=8, facecolor=CARD_BG, edgecolor=GRID_CLR, labelcolor=TEXT_MUTE)
        apply_dark(ax, "Distribusi Cosine Similarity Score", "Score", "Frekuensi")
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    with col_b:
        fig, ax = plt.subplots(figsize=(6.5, 4))
        fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
        feature_names = tfidf.get_feature_names_out()
        # Gunakan combined_features dari df_model yang sudah pasti ada kolomnya
        tfidf_sum = np.asarray(
            tfidf.transform(df_model['combined_features']).sum(axis=0)
        ).flatten()
        top_idx   = tfidf_sum.argsort()[-20:][::-1]
        top_terms = [feature_names[i] for i in top_idx]
        top_vals  = [tfidf_sum[i] for i in top_idx]
        colors_t  = [PALETTE[i % len(PALETTE)] for i in range(20)]
        ax.barh(top_terms[::-1], top_vals[::-1], color=colors_t[::-1], edgecolor='none', height=0.65)
        apply_dark(ax, "Top 20 TF-IDF Terms", "TF-IDF Score")
        ax.tick_params(axis='y', labelsize=7.5)
        for sp in ax.spines.values(): sp.set_visible(False)
        plt.tight_layout(); st.pyplot(fig); plt.close()

    st.markdown('<div class="section-head" style="font-size:1.1rem">Sample <em>Similarity Matrix</em> (10×10)</div>',
                unsafe_allow_html=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor(DARK_BG); ax.set_facecolor(CARD_BG)
    sample_idx = list(range(10))
    sample_names = [df['Name'].iloc[i][:18]+"…" if len(df['Name'].iloc[i])>18
                    else df['Name'].iloc[i] for i in sample_idx]
    sns.heatmap(cosine_sim[np.ix_(sample_idx, sample_idx)],
                annot=True, fmt='.2f', cmap='RdPu',
                xticklabels=sample_names, yticklabels=sample_names,
                linewidths=0.4, linecolor=DARK_BG, ax=ax,
                cbar_kws={'shrink':0.6})
    ax.tick_params(colors=TEXT_MUTE, labelsize=7.5, rotation=30)
    ax.set_title("Cosine Similarity Matrix — Sample 10 Produk Pertama",
                 color=TEXT_MAIN, fontsize=11, fontweight='bold', pad=10)
    ax.figure.patch.set_facecolor(DARK_BG)
    plt.tight_layout(); st.pyplot(fig); plt.close()

# ─────────────────────────────────────────────────────────────────────────────
# TAB 4 — TENTANG
# ─────────────────────────────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section-head">Tentang <em>Sistem</em></div>',
                unsafe_allow_html=True)

    col_i, col_j = st.columns(2)

    with col_i:
        st.markdown("""
        <div class="prod-card" style="border-color:#8b3a62">
            <div class="prod-name" style="font-size:1.1rem;margin-bottom:0.8rem">🎓 Informasi Proyek</div>
            <table style="width:100%;font-size:0.85rem;color:#c09090;border-collapse:collapse">
                <tr><td style="padding:5px 0;color:#7a5a6a;width:40%">Nama</td>
                    <td style="color:#f0e0e8">Syavikarani Cahya Putri</td></tr>
                <tr><td style="color:#7a5a6a">NRP</td>
                    <td style="color:#f0e0e8">3325600054</td></tr>
                <tr><td style="color:#7a5a6a">Mata Kuliah</td>
                    <td style="color:#f0e0e8">Sistem Rekomendasi</td></tr>
                <tr><td style="color:#7a5a6a">Semester</td>
                    <td style="color:#f0e0e8">Genap TA. 2025/2026</td></tr>
                <tr><td style="color:#7a5a6a">Topik</td>
                    <td style="color:#f0e0e8">Bisnis</td></tr>
            </table>
        </div>

        <div class="prod-card" style="margin-top:1rem">
            <div class="prod-name" style="font-size:1.1rem;margin-bottom:0.8rem">📦 Dataset</div>
            <div style="font-size:0.85rem;color:#c09090;line-height:1.8">
                <b style="color:#d4688e">Sumber:</b> Kaggle — Cosmetics Dataset<br>
                <b style="color:#d4688e">Produk:</b> 1.472 produk kosmetik<br>
                <b style="color:#d4688e">Kategori:</b> Moisturizer, Cleanser, Treatment,
                Face Mask, Eye Cream, Sun Protect<br>
                <b style="color:#d4688e">Fitur:</b> Label, Brand, Name, Price, Rank,
                Ingredients, Skin Type
            </div>
        </div>
        """, unsafe_allow_html=True)

    with col_j:
        st.markdown("""
        <div class="prod-card">
            <div class="prod-name" style="font-size:1.1rem;margin-bottom:1rem">⚙️ Alur Metodologi</div>
            <div style="font-size:0.83rem;color:#c09090;line-height:2">
                <span style="color:#d4688e;font-weight:500">① Pre-processing</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                Missing value, duplikat, normalisasi teks, skin_type<br>

                <span style="color:#d4688e;font-weight:500">② EDA</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                Distribusi data, brand, harga, rating, heatmap<br>

                <span style="color:#d4688e;font-weight:500">③ Feature Engineering</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                combined_features (Label×2 + Brand + Name + SkinType×2 + Ingredients)<br>

                <span style="color:#d4688e;font-weight:500">④ Modelling</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                TF-IDF Vectorizer (ngram 1–2) + Cosine Similarity<br>

                <span style="color:#d4688e;font-weight:500">⑤ Implementasi</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                Rekomendasi by produk & by jenis kulit<br>

                <span style="color:#d4688e;font-weight:500">⑥ Visualisasi</span><br>
                <span style="color:#5a3a4a;padding-left:1rem">→</span>
                Dashboard Streamlit interaktif
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="prod-card" style="margin-top:1rem;text-align:center;border-color:#2e1520">
        <div style="font-size:0.78rem;color:#4a3040;letter-spacing:0.08em">
            SISTEM REKOMENDASI PRODUK KOSMETIK · CONTENT-BASED FILTERING<br>
            TF-IDF VECTORIZER + COSINE SIMILARITY · TA. 2025/2026
        </div>
    </div>
    """, unsafe_allow_html=True)