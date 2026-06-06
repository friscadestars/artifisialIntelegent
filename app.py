"""
🏭 Klasifikasi Risiko Overproduction — Random Forest
Streamlit App — jalankan dengan: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
import pickle
import os

warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, accuracy_score,
    precision_score, recall_score, f1_score,
)

# ── Konstanta warna tema gelap ────────────────────────────────────────────────
BG   = "#1e293b"
DARK = "#0f172a"
GOLD = "#f59e0b"
RED  = "#ef4444"
GREEN= "#22c55e"
BLUE = "#3b82f6"
GRAY = "#94a3b8"

plt.rcParams["figure.facecolor"] = DARK
plt.rcParams["text.color"]       = "white"

# ── Konfigurasi halaman ───────────────────────────────────────────────────────
st.set_page_config(
    page_title="Overproduction Risk Classifier",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Fungsi helper ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="📂 Memuat & memproses dataset…")
def load_and_process(uploaded_bytes: bytes):
    """Muat CSV, bersihkan, buat label, dan kembalikan df_clean beserta threshold."""
    import io
    df = pd.read_csv(io.BytesIO(uploaded_bytes), on_bad_lines="skip")

    required = {"gender", "masterCategory", "subCategory", "articleType",
                "baseColour", "season", "usage", "year"}
    missing = required - set(df.columns)
    if missing:
        st.error(f"Kolom tidak ditemukan: {missing}")
        st.stop()

    df_clean = df.dropna(subset=["usage", "year", "baseColour", "season"]).copy()
    df_clean = df_clean[df_clean["year"] >= 2010].reset_index(drop=True)

    vol = df_clean.groupby(["articleType", "year"]).size().reset_index(name="vol")
    df_clean = df_clean.merge(vol, on=["articleType", "year"], how="left")

    vol_threshold   = df_clean["vol"].quantile(0.70)
    niche_threshold = df_clean["vol"].quantile(0.20)

    df_clean["overproduction_risk"] = 0
    mask_mass = (
        (df_clean["vol"] >= vol_threshold) &
        (df_clean["masterCategory"] == "Apparel") &
        (df_clean["usage"] == "Casual")
    )
    mask_niche = (
        (df_clean["vol"] <= niche_threshold) &
        (df_clean["masterCategory"].isin(["Free Items", "Sporting Goods"]))
    )
    df_clean.loc[mask_mass,  "overproduction_risk"] = 1
    df_clean.loc[mask_niche, "overproduction_risk"] = 1

    return df_clean, vol_threshold, niche_threshold


@st.cache_resource(show_spinner="🌲 Melatih model Random Forest…")
def train_model(_df_clean):
    """Encode fitur, latih RF, kembalikan model + encoder + split data."""
    FEATURE_COLS = ["gender", "masterCategory", "subCategory", "articleType",
                    "baseColour", "season", "usage"]
    NUMERIC_COLS = ["year", "vol"]
    TARGET_COL   = "overproduction_risk"
    ALL_FEATURES = FEATURE_COLS + NUMERIC_COLS

    le_dict = {}
    df_enc  = _df_clean.copy()
    for col in FEATURE_COLS:
        le_dict[col] = LabelEncoder()
        df_enc[col]  = le_dict[col].fit_transform(df_enc[col].astype(str))
    df_enc["year"] = df_enc["year"].astype(int)

    X = df_enc[ALL_FEATURES]
    y = df_enc[TARGET_COL]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    rf = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        min_samples_leaf=5, class_weight="balanced",
        random_state=42, n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred  = rf.predict(X_test)
    y_proba = rf.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "auc":       roc_auc_score(y_test, y_proba),
        "precision": precision_score(y_test, y_pred),
        "recall":    recall_score(y_test, y_pred),
        "f1":        f1_score(y_test, y_pred),
    }

    cv_scores = cross_val_score(rf, X, y, cv=5, scoring="roc_auc", n_jobs=-1)
    metrics["cv_mean"] = cv_scores.mean()
    metrics["cv_std"]  = cv_scores.std()

    report = classification_report(
        y_test, y_pred,
        target_names=["Low Risk (0)", "High Risk (1)"],
        output_dict=True,
    )

    return rf, le_dict, ALL_FEATURES, FEATURE_COLS, X, y, X_test, y_test, y_pred, y_proba, metrics, report


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏭 Overproduction\nRisk Classifier")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "📂 Upload Dataset (styles.csv)",
        type=["csv"],
        help="Upload file styles.csv dari Kaggle Fashion Product Styles.",
    )

    st.markdown("---")
    st.markdown("### ℹ️ Tentang App")
    st.markdown(
        "Aplikasi ini mengklasifikasikan produk fashion ke dalam **High-Risk** "
        "atau **Low-Risk** overproduction menggunakan **Random Forest**."
    )
    st.markdown(
        "**Dataset:** [Fashion Product Styles](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset)"
    )

# ── Halaman utama ─────────────────────────────────────────────────────────────
st.title("🏭 Klasifikasi Risiko Overproduction")
st.markdown("**Prediksi High-Risk / Low-Risk Overproduction menggunakan Random Forest**")

if uploaded_file is None:
    st.info("👈 Silakan upload file **styles.csv** melalui sidebar untuk memulai.")
    st.markdown("""
    ### 📋 Cara Penggunaan
    1. Upload file `styles.csv` melalui sidebar kiri.
    2. Aplikasi akan otomatis memproses data dan melatih model.
    3. Jelajahi hasil EDA, evaluasi model, dan analisis bisnis melalui tab di atas.
    4. Gunakan tab **Prediksi Baru** untuk memprediksi risiko produk baru.

    ### 📦 Kolom yang dibutuhkan dalam CSV
    | Kolom | Deskripsi |
    |---|---|
    | `id` | ID produk |
    | `gender` | Target gender |
    | `masterCategory` | Kategori utama |
    | `subCategory` | Sub-kategori |
    | `articleType` | Tipe artikel |
    | `baseColour` | Warna dasar |
    | `season` | Musim |
    | `year` | Tahun |
    | `usage` | Penggunaan |
    """)
    st.stop()

# ── Proses data & latih model ─────────────────────────────────────────────────
raw_bytes = uploaded_file.read()
df_clean, vol_threshold, niche_threshold = load_and_process(raw_bytes)

(rf_model, le_dict, ALL_FEATURES, FEATURE_COLS,
 X, y, X_test, y_test, y_pred, y_proba,
 metrics, report) = train_model(df_clean)

# Tambahkan kolom prediksi ke df_clean
df_clean["pred_risk"]  = rf_model.predict(X)
df_clean["risk_proba"] = rf_model.predict_proba(X)[:, 1]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_eda, tab_model, tab_bisnis, tab_prediksi = st.tabs([
    "📊 Eksplorasi Data",
    "🌲 Evaluasi Model",
    "📈 Analisis Bisnis",
    "🔮 Prediksi Produk Baru",
])

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — EDA
# ═══════════════════════════════════════════════════════════════════════════════
with tab_eda:
    st.subheader("📂 Info Dataset")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Baris",   f"{len(df_clean):,}")
    c2.metric("Total Kolom",   df_clean.shape[1])
    c3.metric("High Risk",     f"{df_clean['overproduction_risk'].sum():,}")
    c4.metric("Low Risk",      f"{(df_clean['overproduction_risk']==0).sum():,}")

    st.markdown("---")
    st.subheader("📋 Sampel Data (5 baris pertama)")
    st.dataframe(df_clean.head(), use_container_width=True)

    st.markdown("---")
    st.subheader("📊 Distribusi Fitur Kategoris")

    cat_cols    = ["gender", "masterCategory", "subCategory", "usage", "season"]
    colors_list = [BLUE, GOLD, GREEN, RED, "#a78bfa", "#06b6d4"]

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.patch.set_facecolor(DARK)
    axes = axes.flatten()

    for i, col in enumerate(cat_cols):
        ax = axes[i]
        ax.set_facecolor(BG)
        vc   = df_clean[col].value_counts().head(10)
        bars = ax.barh(vc.index[::-1], vc.values[::-1],
                       color=colors_list[i], edgecolor="none", alpha=0.85)
        ax.set_title(col, color="white", fontsize=12, fontweight="bold")
        ax.tick_params(colors="white")
        ax.spines[:].set_visible(False)
        for bar, val in zip(bars, vc.values[::-1]):
            ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                    f"{val:,}", va="center", color=GRAY, fontsize=8)

    ax = axes[5]
    ax.set_facecolor(BG)
    year_counts = df_clean["year"].value_counts().sort_index()
    ax.bar(year_counts.index.astype(str), year_counts.values,
           color=GOLD, edgecolor="none", alpha=0.85)
    ax.set_title("Distribusi Tahun", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white", axis="x", rotation=45)
    ax.tick_params(colors="white", axis="y")
    ax.spines[:].set_visible(False)

    plt.suptitle("Distribusi Fitur Kategoris", color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")
    st.subheader("🏷️ Distribusi Label Overproduction Risk")
    label_counts = df_clean["overproduction_risk"].value_counts()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.patch.set_facecolor(DARK)

    ax = axes[0]
    ax.set_facecolor(BG)
    sizes   = [label_counts[0], label_counts[1]]
    labels  = ["Low Risk", "High Risk"]
    colors  = [GREEN, RED]
    explode = (0, 0.08)
    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        explode=explode, startangle=90,
        textprops={"color": "white", "fontsize": 12},
    )
    for at in autotexts:
        at.set_fontsize(11); at.set_fontweight("bold")
    ax.set_title("Distribusi Label Risiko Overproduction",
                 color="white", fontsize=13, fontweight="bold")

    ax = axes[1]
    ax.set_facecolor(BG)
    risk_cat   = df_clean.groupby("masterCategory")["overproduction_risk"].mean().sort_values()
    bar_colors = [RED if v > 0.15 else BLUE for v in risk_cat.values]
    bars = ax.barh(risk_cat.index, risk_cat.values, color=bar_colors, edgecolor="none")
    ax.set_title("Proporsi High-Risk per Kategori Utama",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Proporsi High-Risk", color=GRAY)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))
    for bar, val in zip(bars, risk_cat.values):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.1%}", va="center", color=GRAY, fontsize=9)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown(f"""
    **Threshold yang digunakan:**
    - Volume tinggi (top 30%) : **{vol_threshold:.0f}** produk
    - Volume niche (bottom 20%) : **{niche_threshold:.0f}** produk
    """)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — EVALUASI MODEL
# ═══════════════════════════════════════════════════════════════════════════════
with tab_model:
    st.subheader("📈 Performa Model Random Forest")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy",  f"{metrics['accuracy']:.2%}")
    c2.metric("ROC-AUC",   f"{metrics['auc']:.4f}")
    c3.metric("Precision", f"{metrics['precision']:.4f}")
    c4.metric("Recall",    f"{metrics['recall']:.4f}")
    c5.metric("F1-Score",  f"{metrics['f1']:.4f}")

    st.markdown(f"**Cross-Validation AUC (5-fold):** `{metrics['cv_mean']:.4f} ± {metrics['cv_std']:.4f}`")

    st.markdown("---")
    st.subheader("📋 Classification Report")
    report_df = pd.DataFrame(report).transpose().round(4)
    st.dataframe(report_df, use_container_width=True)

    st.markdown("---")
    st.subheader("🔍 Visualisasi Evaluasi")

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor(DARK)

    # Feature Importance
    ax = axes[0]; ax.set_facecolor(BG)
    fi = pd.Series(rf_model.feature_importances_, index=ALL_FEATURES).sort_values()
    fi_colors = [GOLD if fi.idxmax() == i else BLUE for i in fi.index]
    ax.barh(fi.index, fi.values, color=fi_colors, edgecolor="none")
    ax.set_title("Feature Importances", color="white", fontsize=13, fontweight="bold", pad=12)
    ax.tick_params(colors="white")
    ax.spines[:].set_visible(False)
    ax.set_xlabel("Importance", color=GRAY)
    for idx, val in zip(fi.index, fi.values):
        ax.text(val + 0.002, list(fi.index).index(idx), f"{val:.3f}",
                va="center", color=GRAY, fontsize=9)

    # Confusion Matrix
    ax = axes[1]; ax.set_facecolor(BG)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="YlOrRd",
                xticklabels=["Low Risk", "High Risk"],
                yticklabels=["Low Risk", "High Risk"],
                ax=ax, cbar=False, annot_kws={"size": 14, "weight": "bold"})
    ax.set_title("Confusion Matrix", color="white", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Actual", color=GRAY)
    ax.set_xlabel("Predicted", color=GRAY)
    ax.tick_params(colors="white")

    # ROC Curve
    ax = axes[2]; ax.set_facecolor(BG)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    ax.plot(fpr, tpr, color=GOLD, lw=2.5, label=f"AUC = {metrics['auc']:.3f}")
    ax.plot([0, 1], [0, 1], color=GRAY, lw=1.2, linestyle="--", alpha=0.7)
    ax.fill_between(fpr, tpr, alpha=0.12, color=GOLD)
    ax.set_title("ROC Curve", color="white", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("False Positive Rate", color=GRAY)
    ax.set_ylabel("True Positive Rate", color=GRAY)
    ax.tick_params(colors="white")
    ax.legend(facecolor=BG, edgecolor=GRAY, labelcolor="white", fontsize=11)
    ax.spines[:].set_color("#334155")
    ax.text(0.6, 0.15, f"Accuracy\n{metrics['accuracy']:.2%}", color=GREEN, fontsize=11,
            fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="#14532d", edgecolor=GREEN, alpha=0.8))

    plt.suptitle("Klasifikasi Risiko Overproduction — Random Forest",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 3 — ANALISIS BISNIS
# ═══════════════════════════════════════════════════════════════════════════════
with tab_bisnis:
    st.subheader("📊 Analisis Bisnis — Hasil Prediksi")

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.patch.set_facecolor(DARK)

    # 1. Risk rate per masterCategory
    ax = axes[0, 0]; ax.set_facecolor(BG)
    rc = df_clean.groupby("masterCategory")["pred_risk"].mean().sort_values(ascending=True)
    colors_rc = [RED if v > 0.15 else BLUE for v in rc.values]
    ax.barh(rc.index, rc.values, color=colors_rc, edgecolor="none")
    ax.set_title("Risk Rate per Kategori Utama", color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_visible(False)
    ax.set_xlabel("Proporsi High-Risk", color=GRAY)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    # 2. Tren risiko per tahun
    ax = axes[0, 1]; ax.set_facecolor(BG)
    yr = (df_clean.groupby("year")["pred_risk"]
          .agg(["mean", "count"]).reset_index()
          .query("count >= 100"))
    ax.fill_between(yr["year"], yr["mean"], alpha=0.25, color=GOLD)
    ax.plot(yr["year"], yr["mean"], color=GOLD, lw=2.5, marker="o", ms=6)
    ax.set_title("Tren Risiko Overproduction per Tahun",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_color("#334155")
    ax.set_xlabel("Tahun", color=GRAY)
    ax.set_ylabel("Risk Rate", color=GRAY)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    # 3. Top 10 articleType high-risk
    ax = axes[1, 0]; ax.set_facecolor(BG)
    top_risk = (df_clean.groupby("articleType")["pred_risk"]
                .agg(["mean", "count"])
                .query("count >= 50")
                .sort_values("mean", ascending=True)
                .tail(10))
    colors_tr = [RED if v >= 0.5 else GOLD for v in top_risk["mean"].values]
    ax.barh(top_risk.index, top_risk["mean"].values, color=colors_tr, edgecolor="none")
    ax.set_title("Top 10 ArticleType – Risiko Overproduction",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white"); ax.spines[:].set_visible(False)
    ax.set_xlabel("Proporsi High-Risk", color=GRAY)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}"))

    # 4. Heatmap usage × season
    ax = axes[1, 1]; ax.set_facecolor(BG)
    pivot = df_clean.groupby(["usage", "season"])["pred_risk"].mean().unstack(fill_value=0)
    sns.heatmap(pivot, ax=ax, cmap="YlOrRd", annot=True, fmt=".0%",
                annot_kws={"size": 10}, linewidths=0.5, cbar=True)
    ax.set_title("Risiko: Penggunaan × Musim",
                 color="white", fontsize=12, fontweight="bold")
    ax.tick_params(colors="white")
    ax.set_xlabel("Season", color=GRAY)
    ax.set_ylabel("Usage", color=GRAY)

    plt.suptitle("Analisis Bisnis – Klasifikasi Overproduction (Random Forest)",
                 color="white", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.markdown("---")
    st.subheader("🚨 Top 10 Produk High-Risk")
    hi_risk = (
        df_clean[df_clean["pred_risk"] == 1]
        [["articleType", "masterCategory", "subCategory", "usage", "year", "vol", "risk_proba"]]
        .sort_values("risk_proba", ascending=False)
        .drop_duplicates(subset=["articleType", "usage", "year"])
        .head(10)
        .reset_index(drop=True)
    )
    hi_risk["risk_proba"] = hi_risk["risk_proba"].map("{:.2%}".format)
    st.dataframe(hi_risk, use_container_width=True)

    st.markdown("---")
    st.subheader("📋 Ringkasan Risiko per Article Type (min. 50 produk)")
    risk_summary = (
        df_clean.groupby("articleType")["pred_risk"]
        .agg(["mean", "count", "sum"])
        .rename(columns={"mean": "risk_rate", "count": "total_produk", "sum": "jumlah_high_risk"})
        .query("total_produk >= 50")
        .sort_values("risk_rate", ascending=False)
        .head(15)
        .reset_index()
    )
    risk_summary["risk_rate"] = risk_summary["risk_rate"].map("{:.1%}".format)
    st.dataframe(risk_summary, use_container_width=True)

    st.markdown("---")
    st.subheader("💡 Rekomendasi Bisnis")
    st.markdown("""
    | Prioritas | Rekomendasi |
    |---|---|
    | 🔴 Tinggi | **Batasi produksi T-shirt dan Shirt Casual** di luar musim puncak |
    | 🟡 Sedang | **Monitor volume** per kategori secara real-time |
    | 🟢 Aman   | **Fokus pada Accessories dan Footwear** yang memiliki risiko rendah |
    | 📊 Tools  | **Gunakan halaman Prediksi** sebelum keputusan produksi massal |
    """)

# ═══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PREDIKSI PRODUK BARU
# ═══════════════════════════════════════════════════════════════════════════════
with tab_prediksi:
    st.subheader("🔮 Prediksi Risiko Overproduction Produk Baru")
    st.markdown("Isi form di bawah untuk memprediksi apakah produk berisiko overproduction.")

    # Kumpulkan nilai unik dari data
    def options(col):
        return sorted(df_clean[col].dropna().astype(str).unique().tolist())

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            gender         = st.selectbox("Gender",         options("gender"))
            master_cat     = st.selectbox("Master Category",options("masterCategory"))
            sub_cat        = st.selectbox("Sub Category",   options("subCategory"))
            article_type   = st.selectbox("Article Type",   options("articleType"))

        with col2:
            base_colour    = st.selectbox("Base Colour",    options("baseColour"))
            season         = st.selectbox("Season",         options("season"))
            usage          = st.selectbox("Usage",          options("usage"))
            year           = st.number_input("Tahun Produksi", min_value=2010,
                                              max_value=2030, value=2024, step=1)
            exp_volume     = st.number_input("Estimasi Volume Produksi (unit)",
                                              min_value=1, max_value=100000, value=500, step=100)

        submitted = st.form_submit_button("🔍 Prediksi Sekarang", use_container_width=True)

    if submitted:
        data_new = {
            "gender": gender, "masterCategory": master_cat,
            "subCategory": sub_cat, "articleType": article_type,
            "baseColour": base_colour, "season": season,
            "usage": usage, "year": int(year), "vol": int(exp_volume),
        }
        df_new = pd.DataFrame([data_new])

        for col in FEATURE_COLS:
            val = df_new[col][0]
            if str(val) in le_dict[col].classes_:
                df_new[col] = le_dict[col].transform(df_new[col].astype(str))
            else:
                df_new[col] = -1  # nilai tidak dikenal

        df_new["year"] = int(year)

        pred  = rf_model.predict(df_new[ALL_FEATURES])[0]
        proba = rf_model.predict_proba(df_new[ALL_FEATURES])[0][1]

        st.markdown("---")
        if pred == 1:
            st.error(f"### 🚨 HIGH RISK — Probabilitas: {proba:.2%}")
            st.warning(
                "⚠️ **Rekomendasi:** Pertimbangkan mengurangi volume produksi. "
                "Produk ini berisiko tidak terserap pasar."
            )
        else:
            st.success(f"### ✅ LOW RISK — Probabilitas High-Risk: {proba:.2%}")
            st.info(
                "💡 **Rekomendasi:** Volume produksi relatif aman. "
                "Pantau terus tren pasar."
            )

        st.markdown("#### 📋 Detail Produk")
        detail = {
            "Produk"        : f"{article_type} | {gender} | {usage}",
            "Kategori"      : f"{master_cat} > {sub_cat}",
            "Warna / Musim" : f"{base_colour} / {season}",
            "Tahun Produksi": year,
            "Volume Plan"   : f"{exp_volume:,} unit",
            "Prediksi"      : "High Risk 🚨" if pred == 1 else "Low Risk ✅",
            "Probabilitas"  : f"{proba:.2%}",
        }
        st.table(pd.DataFrame(detail.items(), columns=["Atribut", "Nilai"]))

    st.markdown("---")
    st.subheader("💾 Export Model")
    col_a, col_b = st.columns(2)

    with col_a:
        model_bytes = pickle.dumps(rf_model)
        st.download_button(
            label="⬇️ Download Model (.pkl)",
            data=model_bytes,
            file_name="rf_overproduction_model.pkl",
            mime="application/octet-stream",
        )

    with col_b:
        encoder_bytes = pickle.dumps(le_dict)
        st.download_button(
            label="⬇️ Download Encoders (.pkl)",
            data=encoder_bytes,
            file_name="rf_label_encoders.pkl",
            mime="application/octet-stream",
        )

    # Export prediksi CSV
    output_cols = ["gender", "masterCategory", "subCategory", "articleType",
                   "baseColour", "season", "year", "usage", "vol",
                   "overproduction_risk", "pred_risk", "risk_proba"]
    if "id" in df_clean.columns:
        output_cols = ["id"] + output_cols
    output_df = df_clean[output_cols].copy()
    output_df["risk_label"] = output_df["pred_risk"].map({0: "Low Risk", 1: "High Risk"})
    csv_data = output_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇️ Download Hasil Prediksi (.csv)",
        data=csv_data,
        file_name="overproduction_predictions.csv",
        mime="text/csv",
        use_container_width=True,
    )
