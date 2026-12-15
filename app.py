from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from preprocessing import PreprocessingConfig, clean_string_columns, load_datasets


MODELS_DIR = Path("models")
EVAL_DIR = Path("evaluations")
VIS_DIR = Path("visualizations")

JUDUL_PROYEK = "Klasifikasi Pendapatan (Adult Census Income)"
SUBJUDUL_SINGKAT = (
    "Tugas Machine Learning: EDA, Preprocessing bebas data leakage, "
    "perbandingan model klasifikasi (<=50K vs >50K), evaluasi metrik, dan aplikasi web interaktif."
)
PENYUSUN: List[str] = [
    "Nuriyandi Darmawan (241011402413)",
    "Dudi (241011401778)",
]

PRESETS: Dict[str, Dict[str, object]] = {
    "Custom / Default": {
        "age": 39,
        "education_num": 10,
        "hours_per_week": 40,
        "capital_gain": 0,
        "capital_loss": 0,
        "workclass": "Private",
        "education": "Some-college",
        "marital_status": "Married-civ-spouse",
        "occupation": "Craft-repair",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "native_country": "United-States",
    },
    "Contoh Profil Cenderung >50K": {
        "age": 48,
        "education_num": 14,
        "hours_per_week": 50,
        "capital_gain": 7688,
        "capital_loss": 0,
        "workclass": "Private",
        "education": "Masters",
        "marital_status": "Married-civ-spouse",
        "occupation": "Exec-managerial",
        "relationship": "Husband",
        "race": "White",
        "sex": "Male",
        "native_country": "United-States",
    },
    "Contoh Profil Cenderung <=50K": {
        "age": 23,
        "education_num": 9,
        "hours_per_week": 35,
        "capital_gain": 0,
        "capital_loss": 0,
        "workclass": "Private",
        "education": "HS-grad",
        "marital_status": "Never-married",
        "occupation": "Other-service",
        "relationship": "Own-child",
        "race": "White",
        "sex": "Female",
        "native_country": "United-States",
    },
}

NAV_ITEMS = [
    ("Pengantar", "Beranda"),
    ("Pengantar", "EDA & Preprocessing"),
    ("Model & Evaluasi", "Pemodelan & Evaluasi"),
    ("Penerapan", "Prediksi Pendapatan"),
]


st.set_page_config(
    page_title="Klasifikasi Pendapatan • Streamlit",
    page_icon="💹",
    layout="wide",
    initial_sidebar_state="expanded",
)


def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
            /* Background utama gradasi mint -> soft teal -> warm amber */
            [data-testid="stAppViewContainer"] {
                background:
                    radial-gradient(circle at 8% 10%, rgba(16, 185, 129, 0.20) 0%, transparent 42%),
                    radial-gradient(circle at 92% 14%, rgba(245, 158, 11, 0.20) 0%, transparent 42%),
                    linear-gradient(135deg, #ecfdf5 0%, #f3fbf8 50%, #fffbeb 100%);
                color: #0f172a !important;
            }

            /* Navbar / header atas: bersih tanpa kotak hijau */
            [data-testid="stHeader"] {
                background: linear-gradient(90deg, rgba(209, 250, 229, 0.88) 0%, rgba(240, 253, 250, 0.88) 52%, rgba(254, 243, 199, 0.88) 100%) !important;
                backdrop-filter: blur(8px);
                border-bottom: 1px solid rgba(5, 150, 105, 0.14);
            }

            [data-testid="stHeader"] a,
            [data-testid="stHeader"] span,
            [data-testid="stHeader"] div {
                color: #047857 !important;
                -webkit-text-fill-color: #047857 !important;
            }

            /* Tombol titik tiga (main menu) & toolbar agar tampil polos sebagai ikon, bukan kotak hijau */
            [data-testid="stMainMenu"],
            [data-testid="stMainMenu"] button,
            [data-testid="stToolbar"] button,
            [data-testid="stHeader"] [data-testid="stToolbar"] button {
                background: transparent !important;
                background-color: transparent !important;
                border: none !important;
                box-shadow: none !important;
                color: #047857 !important;
            }

            [data-testid="stMainMenu"] button:hover,
            [data-testid="stToolbar"] button:hover {
                background: rgba(5, 150, 105, 0.10) !important;
                border-radius: 8px !important;
            }

            [data-testid="stMainMenu"] svg,
            [data-testid="stMainMenu"] path,
            [data-testid="stToolbar"] svg,
            [data-testid="stToolbar"] path,
            [data-testid="stHeader"] svg,
            [data-testid="stHeader"] path {
                fill: #047857 !important;
                stroke: #047857 !important;
                color: #047857 !important;
            }

            /* Panah pengatur sidebar (buka saat collapsed & tutup di dalam sidebar) */
            [data-testid="stSidebarCollapsedControl"],
            [data-testid="stSidebarCollapsedControl"] button,
            [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {
                background: transparent !important;
                background-color: transparent !important;
                color: #047857 !important;
                border: none !important;
                box-shadow: none !important;
            }

            [data-testid="stSidebarCollapsedControl"] button:hover,
            [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {
                background: rgba(5, 150, 105, 0.12) !important;
                border-radius: 8px !important;
            }

            [data-testid="stSidebarCollapsedControl"] *,
            [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] * {
                color: #047857 !important;
                -webkit-text-fill-color: #047857 !important;
                fill: #047857 !important;
            }

            [data-testid="stSidebarCollapsedControl"] svg,
            [data-testid="stSidebarCollapsedControl"] path,
            [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg,
            [data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] path {
                fill: #047857 !important;
                stroke: #047857 !important;
                color: #047857 !important;
            }

            /* Label widget & teks umum hitam pekat */
            [data-testid="stWidgetLabel"] p,
            [data-testid="stWidgetLabel"] label,
            [data-testid="stMarkdownContainer"] p,
            [data-testid="stMarkdownContainer"] li {
                color: #0f172a !important;
            }

            [data-testid="stWidgetLabel"] code {
                background-color: #e2e8f0 !important;
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
                padding: 0.1rem 0.35rem;
                border-radius: 5px;
            }

            /* Sidebar gradasi emerald-mint ke warm sand */
            [data-testid="stSidebar"] {
                background: linear-gradient(180deg, #d1fae5 0%, #e7f6f0 52%, #fef3c7 100%) !important;
                border-right: 1px solid rgba(5, 150, 105, 0.22);
            }

            [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
            [data-testid="stSidebar"] .stCaption {
                color: #0f172a !important;
            }

            /* Tombol navigasi sidebar */
            [data-testid="stSidebar"] .stButton > button {
                background: linear-gradient(180deg, #ffffff 0%, #f0fdf9 100%) !important;
                color: #0f172a !important;
                border: 1px solid rgba(13, 148, 136, 0.28) !important;
                border-radius: 10px !important;
                font-weight: 500;
            }

            [data-testid="stSidebar"] .stButton > button:hover {
                background: linear-gradient(180deg, #ffffff 0%, #d1fae5 100%) !important;
                color: #047857 !important;
                border-color: #059669 !important;
            }

            [data-testid="stSidebar"] .stButton > button[kind="primary"],
            [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
                background: linear-gradient(120deg, #047857 0%, #0d9488 60%, #d97706 100%) !important;
                color: #ffffff !important;
                border-color: rgba(255, 255, 255, 0.6) !important;
                font-weight: 600;
            }

            /* Samakan semua selectbox persis seperti kotak input angka (terang bersih + teks hitam pekat) */
            [data-testid="stSelectbox"] > div > div,
            [data-testid="stSelectbox"] [data-baseweb="select"],
            [data-testid="stSelectbox"] [data-baseweb="select"] > div,
            [data-baseweb="select"] > div {
                background-color: #ffffff !important;
                background-image: none !important;
                border: 1px solid rgba(15, 23, 42, 0.18) !important;
                border-radius: 8px !important;
                color: #0f172a !important;
                box-shadow: none !important;
            }

            [data-testid="stSelectbox"] [data-baseweb="select"] > div:hover,
            [data-baseweb="select"] > div:hover {
                border-color: #059669 !important;
            }

            [data-testid="stSelectbox"] *,
            [data-baseweb="select"] * {
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
                font-weight: 500;
            }

            [data-testid="stSelectbox"] svg,
            [data-baseweb="select"] svg {
                fill: #0f172a !important;
                color: #0f172a !important;
            }

            /* Menu opsi dropdown yang terbuka */
            [data-baseweb="popover"] > div,
            [data-baseweb="popover"] ul,
            [data-baseweb="popover"] [role="listbox"] {
                background-color: #ffffff !important;
                border: 1px solid rgba(15, 23, 42, 0.16) !important;
                border-radius: 8px !important;
            }

            [data-baseweb="popover"] [role="option"] {
                background-color: #ffffff !important;
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
            }

            [data-baseweb="popover"] [role="option"]:hover,
            [data-baseweb="popover"] [aria-selected="true"] {
                background-color: #ecfdf5 !important;
                color: #064e3b !important;
                -webkit-text-fill-color: #064e3b !important;
            }

            /* Number input terang bersih */
            [data-testid="stNumberInput"] > div > div,
            [data-testid="stNumberInput"] [data-baseweb="input"] {
                background-color: #ffffff !important;
                border: 1px solid rgba(15, 23, 42, 0.18) !important;
                border-radius: 8px !important;
            }

            [data-testid="stNumberInput"] input {
                background-color: #ffffff !important;
                color: #0f172a !important;
                -webkit-text-fill-color: #0f172a !important;
                font-weight: 500;
            }

            [data-testid="stNumberInput"] button {
                background-color: #f8fafc !important;
                color: #0f172a !important;
                border-left: 1px solid rgba(15, 23, 42, 0.14) !important;
            }

            [data-testid="stNumberInput"] button:hover {
                background-color: #ecfdf5 !important;
                color: #047857 !important;
            }

            [data-testid="stNumberInput"] button svg {
                fill: #0f172a !important;
                color: #0f172a !important;
            }

            /* Slider di sidebar */
            [data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {
                background-color: #059669 !important;
                border-color: #ffffff !important;
            }

            /* Banner hero gradasi Emerald -> Teal -> Amber Gold */
            .hero-banner {
                background:
                    radial-gradient(circle at 12% 20%, rgba(167, 243, 208, 0.26) 0%, transparent 40%),
                    radial-gradient(circle at 92% 80%, rgba(253, 230, 138, 0.30) 0%, transparent 45%),
                    linear-gradient(115deg, #047857 0%, #0d9488 52%, #d97706 100%);
                border: 1px solid rgba(255, 255, 255, 0.55);
                padding: 1.8rem 2.15rem;
                border-radius: 16px;
                color: #ffffff;
                margin-bottom: 0.85rem;
                box-shadow: 0 12px 28px rgba(13, 148, 136, 0.20);
            }
            .hero-tag {
                display: inline-block;
                background: rgba(255, 255, 255, 0.22);
                border: 1px solid rgba(255, 255, 255, 0.50);
                color: #ffffff;
                font-size: 0.75rem;
                font-weight: 700;
                padding: 0.22rem 0.72rem;
                border-radius: 999px;
                margin-bottom: 0.7rem;
                letter-spacing: 0.04em;
            }
            .hero-banner h1 {
                margin: 0 0 0.45rem 0;
                font-size: 2.08rem;
                font-weight: 700;
                color: #ffffff !important;
            }
            .hero-banner p {
                margin: 0;
                font-size: 0.96rem;
                color: #f0fdf4 !important;
                line-height: 1.55;
            }
            .credit-line {
                font-size: 0.86rem;
                color: #334155;
                margin-bottom: 1.15rem;
                padding-left: 0.2rem;
            }

            /* Kartu KPI dengan gradasi lembut */
            [data-testid="stMetric"] {
                background: linear-gradient(145deg, rgba(255, 255, 255, 0.96) 0%, rgba(236, 253, 245, 0.90) 100%);
                border: 1px solid rgba(16, 185, 129, 0.24);
                border-radius: 14px;
                padding: 0.95rem 1.1rem;
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
            }
            [data-testid="stMetricLabel"] {
                color: #475569 !important;
            }
            [data-testid="stMetricValue"] {
                color: #064e3b !important;
            }

            /* Kartu alur proyek */
            .info-card {
                background: linear-gradient(150deg, rgba(255, 255, 255, 0.96) 0%, rgba(209, 250, 229, 0.55) 65%, rgba(254, 243, 199, 0.55) 100%);
                border: 1px solid rgba(13, 148, 136, 0.26);
                border-radius: 14px;
                padding: 1.05rem 1.2rem;
                height: 100%;
                box-shadow: 0 6px 18px rgba(15, 23, 42, 0.06);
            }
            .info-card h4 {
                margin: 0 0 0.45rem 0;
                font-size: 1rem;
                color: #047857 !important;
            }
            .info-card p {
                margin: 0;
                font-size: 0.88rem;
                color: #1e293b !important;
                line-height: 1.5;
            }

            /* Kotak tantangan dataset */
            .alert-box {
                background: linear-gradient(110deg, rgba(254, 243, 199, 0.94) 0%, rgba(255, 251, 235, 0.94) 55%, rgba(236, 253, 245, 0.88) 100%);
                border: 1px solid rgba(217, 119, 6, 0.34);
                border-left: 5px solid #d97706;
                border-radius: 14px;
                padding: 1.15rem 1.4rem;
                margin: 1rem 0 1.45rem 0;
            }
            .alert-box .alert-title {
                font-size: 0.78rem;
                font-weight: 700;
                letter-spacing: 0.06em;
                text-transform: uppercase;
                color: #b45309 !important;
                margin-bottom: 0.4rem;
            }
            .alert-box p {
                margin: 0;
                font-size: 0.95rem;
                color: #0f172a !important;
                line-height: 1.55;
            }

            /* Tombol aksi utama di halaman */
            .stButton > button[kind="primary"] {
                background: linear-gradient(120deg, #047857 0%, #0d9488 60%, #d97706 100%) !important;
                border: 1px solid rgba(255, 255, 255, 0.5) !important;
                color: #ffffff !important;
                -webkit-text-fill-color: #ffffff !important;
                font-weight: 600;
                border-radius: 10px !important;
            }

            /* Footer penyusun di bagian kiri bawah sidebar */
            .sidebar-footer {
                margin-top: 1.5rem;
                padding-top: 1rem;
                border-top: 1px solid rgba(5, 150, 105, 0.24);
                font-size: 0.82rem;
                color: #334155 !important;
                line-height: 1.45;
            }
            .sidebar-footer strong {
                color: #b45309 !important;
                display: block;
                margin-top: 0.45rem;
                margin-bottom: 0.2rem;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource
def load_artifacts():
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    metadata_path = MODELS_DIR / "metadata.joblib"
    if not preprocessor_path.exists() or not metadata_path.exists():
        return None, None, {}

    preprocessor = joblib.load(preprocessor_path)
    metadata = joblib.load(metadata_path)

    loaded_models: Dict[str, object] = {}
    for model_file in sorted(MODELS_DIR.glob("*.joblib")):
        if model_file.name in {"preprocessor.joblib", "metadata.joblib"}:
            continue
        loaded_models[model_file.stem] = joblib.load(model_file)

    return preprocessor, metadata, loaded_models


@st.cache_data
def load_reference_options(raw_columns: List[str]) -> Dict[str, List[str]]:
    options: Dict[str, List[str]] = {}
    try:
        train_df, _ = load_datasets(PreprocessingConfig())
        cleaned = clean_string_columns(train_df)
        for col in raw_columns:
            if col in cleaned.columns and cleaned[col].dtype == object:
                vals = sorted(cleaned[col].dropna().astype(str).unique().tolist())
                options[col] = vals
    except Exception:
        pass
    return options


@st.cache_data
def load_metrics_table() -> pd.DataFrame | None:
    metrics_csv = EVAL_DIR / "ringkasan_metrik.csv"
    if metrics_csv.exists():
        return pd.read_csv(metrics_csv)
    return None


def build_input_dataframe(raw_columns: List[str], values: Dict[str, object]) -> pd.DataFrame:
    row = {col: values.get(col, np.nan) for col in raw_columns}
    df = pd.DataFrame([row])
    return clean_string_columns(df)


def get_top_features(model: object, feature_names: List[str], top_n: int = 10) -> pd.DataFrame | None:
    if not feature_names:
        return None
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return None

    if len(importances) != len(feature_names):
        return None

    df_imp = pd.DataFrame({"feature": feature_names, "importance": importances})
    return df_imp.sort_values("importance", ascending=False).head(top_n).reset_index(drop=True)


def apply_preset(preset_name: str, options_map: Dict[str, List[str]]) -> None:
    vals = PRESETS[preset_name]
    st.session_state["inp_age"] = int(vals["age"])
    st.session_state["inp_education_num"] = int(vals["education_num"])
    st.session_state["inp_hours_per_week"] = int(vals["hours_per_week"])
    st.session_state["inp_capital_gain"] = int(vals["capital_gain"])
    st.session_state["inp_capital_loss"] = int(vals["capital_loss"])

    cat_keys = [
        ("inp_workclass", "workclass"),
        ("inp_education", "education"),
        ("inp_marital_status", "marital_status"),
        ("inp_occupation", "occupation"),
        ("inp_relationship", "relationship"),
        ("inp_race", "race"),
        ("inp_sex", "sex"),
        ("inp_native_country", "native_country"),
    ]
    for state_key, col_name in cat_keys:
        target_val = str(vals[col_name])
        choices = options_map.get(col_name)
        if choices:
            st.session_state[state_key] = target_val if target_val in choices else choices[0]
        else:
            st.session_state[state_key] = target_val


def ensure_session_initialized(options_map: Dict[str, List[str]]) -> None:
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Beranda"
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = "Custom / Default"
        apply_preset("Custom / Default", options_map)


def render_sidebar(models: Dict[str, object], options_map: Dict[str, List[str]]) -> tuple[str, float]:
    with st.sidebar:
        current_group = None
        for group_label, page_name in NAV_ITEMS:
            if group_label != current_group:
                st.caption(group_label)
                current_group = group_label
            is_selected = st.session_state["active_page"] == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if is_selected else "secondary",
            ):
                st.session_state["active_page"] = page_name
                st.rerun()

        st.divider()
        model_keys = list(models.keys()) if models else ["gradient_boosting"]
        default_idx = model_keys.index("gradient_boosting") if "gradient_boosting" in model_keys else 0
        selected_model_name = st.selectbox("Model Klasifikasi", options=model_keys, index=default_idx)
        threshold = st.slider(
            "Threshold Kelas >50K",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        if st.session_state["active_page"] == "Prediksi Pendapatan":
            st.selectbox(
                "Preset Profil Uji",
                options=list(PRESETS.keys()),
                key="active_preset",
                on_change=lambda: apply_preset(st.session_state["active_preset"], options_map),
            )

        penyusun_html = "<br>".join(PENYUSUN)
        st.markdown(
            f"""
            <div class="sidebar-footer">
                <div>Tugas Machine Learning<br>Klasifikasi Pendapatan — Dataset Adult Census Income</div>
                <strong>Disusun oleh</strong>
                <div>{penyusun_html}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_model_name, threshold


def render_hero(metrics_df: pd.DataFrame | None, num_features: int) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <div class="hero-tag">INCOME CLASSIFICATION • &lt;=50K VS &gt;50K</div>
            <h1>{JUDUL_PROYEK}</h1>
            <p>{SUBJUDUL_SINGKAT}</p>
        </div>
        <div class="credit-line">Disusun oleh: {", ".join(PENYUSUN)}</div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sampel Train (Bersih)", "32.537")
    k2.metric("Sampel Test Resmi", "16.281")
    k3.metric("Fitur Terproses", f"{num_features}")
    if metrics_df is not None and not metrics_df.empty:
        best = metrics_df.iloc[0]
        k4.metric("F1 / AUC Terbaik", f"{best['f1_score']:.4f} / {best['roc_auc']:.4f}")
    else:
        k4.metric("Rasio Kelas Train", "75,9% : 24,1%")


def render_beranda(metrics_df: pd.DataFrame | None, num_features: int) -> None:
    render_hero(metrics_df, num_features)

    st.subheader("Tentang Proyek")
    st.write(
        "Aplikasi ini merangkum alur pengerjaan Machine Learning pada dataset **Adult Census Income** "
        "mulai dari eksplorasi data (EDA), pembersihan & transformasi fitur tanpa *data leakage* "
        "menggunakan `Pipeline` dan `ColumnTransformer`, perbandingan model klasifikasi (`<=50K` vs `>50K`), "
        "evaluasi metrik, hingga simulasi prediksi interaktif."
    )

    st.markdown(
        """
        <div class="alert-box">
            <div class="alert-title">Tantangan Utama Dataset</div>
            <p>
                Distribusi kelas pada dataset tidak seimbang (<strong>&lt;=50K</strong> sekitar 75,92% dan
                <strong>&gt;50K</strong> sekitar 24,08%), disertai nilai ekstrem pada <code>capital_gain</code>
                (maksimum 99.999) dan <code>capital_loss</code> (maksimum 4.356). Karena itu, evaluasi tidak
                cukup mengandalkan akurasi saja, melainkan mempertimbangkan <strong>F1-score, Precision, Recall,
                Confusion Matrix, dan ROC-AUC</strong>.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Alur Proyek")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(
            """
            <div class="info-card">
                <h4>1. Dataset & EDA</h4>
                <p>Pemeriksaan struktur data, statistik deskriptif, distribusi kelas, missing value, dan 8 grafik eksplorasi.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="info-card">
                <h4>2. Preprocessing</h4>
                <p>Pembersihan duplikat train, imputasi median/modus, scaling, dan one-hot encoding tanpa data leakage.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="info-card">
                <h4>3. Pemodelan & Evaluasi</h4>
                <p>Pelatihan Logistic Regression, Decision Tree, Random Forest, dan Gradient Boosting beserta metrik lengkap.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c4:
        st.markdown(
            """
            <div class="info-card">
                <h4>4. Aplikasi & Deploy</h4>
                <p>Antarmuka interaktif berbasis Streamlit yang terhubung ke GitHub dan Streamlit Community Cloud.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_eda_preprocessing() -> None:
    st.title("Eksplorasi Data (EDA) & Preprocessing")
    st.caption("Ringkasan temuan eksplorasi data, strategi penanganan data, dan visualisasi EDA")

    st.markdown(
        """
- **Ketidakseimbangan kelas:** Kelas `<=50K` (~75,92%) mendominasi dibanding `>50K` (~24,08%).
- **Nilai ekstrem (`outlier`):** `capital_gain` hingga `99.999` dan `capital_loss` hingga `4.356` dipertahankan tanpa penghapusan sembarangan serta diproses lewat `SimpleImputer(strategy="median")` dan `ColumnTransformer`.
- **Duplikat & pemisahan data:** Duplikat pada data *train* dibersihkan (`32.561` menjadi `32.537` baris), sementara data *test* (`16.281` baris) dipertahankan untuk evaluasi yang adil.
        """
    )

    st.subheader("Visualisasi EDA")
    if VIS_DIR.exists():
        images = sorted(VIS_DIR.glob("*.png"))
        if images:
            for i in range(0, len(images), 2):
                cols = st.columns(2)
                for j, img_path in enumerate(images[i : i + 2]):
                    with cols[j]:
                        st.image(str(img_path), caption=img_path.name, use_container_width=True)
        else:
            st.info("Belum ada file `.png` di folder `visualizations/`.")
    else:
        st.info("Folder `visualizations/` belum ditemukan.")


def render_evaluasi(models: Dict[str, object], feature_names: List[str], selected_model_name: str) -> None:
    st.title("Pemodelan & Evaluasi Model")
    st.caption("Perbandingan kinerja model klasifikasi pada data uji (16.281 baris)")

    metrics_df = load_metrics_table()
    if metrics_df is not None:
        st.dataframe(metrics_df, use_container_width=True)
    else:
        st.info("File `evaluations/ringkasan_metrik.csv` belum ditemukan. Jalankan `python evaluasi.py`.")

    if selected_model_name in models:
        top_feat_df = get_top_features(models[selected_model_name], feature_names, top_n=10)
        if top_feat_df is not None:
            st.subheader(f"Top 10 Fitur Berpengaruh — `{selected_model_name}`")
            st.bar_chart(top_feat_df.set_index("feature")["importance"], color="#059669")

    img_cols = st.columns(2)
    cm_img = EVAL_DIR / "confusion_matrices.png"
    roc_img = EVAL_DIR / "roc_curves.png"
    if cm_img.exists():
        with img_cols[0]:
            st.image(str(cm_img), caption="Confusion Matrix", use_container_width=True)
    if roc_img.exists():
        with img_cols[1]:
            st.image(str(roc_img), caption="ROC Curve", use_container_width=True)

    report_txt = EVAL_DIR / "classification_report.txt"
    if report_txt.exists():
        with st.expander("Lihat Classification Report Lengkap"):
            st.code(report_txt.read_text(encoding="utf-8"), language="text")


def render_prediksi(
    preprocessor: object,
    models: Dict[str, object],
    raw_columns: List[str],
    options_map: Dict[str, List[str]],
    selected_model_name: str,
    threshold: float,
) -> None:
    st.title("Prediksi Pendapatan Individu")
    st.caption(f"Model aktif: `{selected_model_name}` | Threshold kelas `>50K`: `{threshold:.2f}`")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.number_input("Usia (age)", min_value=17, max_value=90, step=1, key="inp_age")
        st.number_input(
            "Lama Pendidikan (education_num)", min_value=1, max_value=16, step=1, key="inp_education_num"
        )
        st.number_input(
            "Jam Kerja / Minggu (hours_per_week)", min_value=1, max_value=99, step=1, key="inp_hours_per_week"
        )
        st.number_input(
            "Capital Gain (capital_gain)", min_value=0, max_value=99999, step=100, key="inp_capital_gain"
        )
        st.number_input(
            "Capital Loss (capital_loss)", min_value=0, max_value=4356, step=50, key="inp_capital_loss"
        )

    def cat_select(label: str, col_name: str, fallback: List[str], state_key: str):
        choices = options_map.get(col_name) or fallback
        if st.session_state.get(state_key) not in choices:
            st.session_state[state_key] = choices[0]
        return st.selectbox(label, options=choices, key=state_key)

    with col2:
        cat_select(
            "Jenis Pekerjaan (workclass)",
            "workclass",
            ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Self-emp-inc", "Federal-gov"],
            "inp_workclass",
        )
        cat_select(
            "Jenjang Pendidikan (education)",
            "education",
            ["HS-grad", "Some-college", "Bachelors", "Masters", "Assoc-voc", "Doctorate"],
            "inp_education",
        )
        cat_select(
            "Status Pernikahan (marital_status)",
            "marital_status",
            ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
            "inp_marital_status",
        )
        cat_select(
            "Bidang Pekerjaan (occupation)",
            "occupation",
            ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales", "Other-service"],
            "inp_occupation",
        )

    with col3:
        cat_select(
            "Hubungan Keluarga (relationship)",
            "relationship",
            ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife", "Other-relative"],
            "inp_relationship",
        )
        cat_select(
            "Ras (race)",
            "race",
            ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
            "inp_race",
        )
        cat_select(
            "Jenis Kelamin (sex)",
            "sex",
            ["Male", "Female"],
            "inp_sex",
        )
        cat_select(
            "Negara Asal (native_country)",
            "native_country",
            ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India"],
            "inp_native_country",
        )

    if st.button("Prediksi Pendapatan", type="primary"):
        input_values = {
            "age": st.session_state["inp_age"],
            "education_num": st.session_state["inp_education_num"],
            "hours_per_week": st.session_state["inp_hours_per_week"],
            "capital_gain": st.session_state["inp_capital_gain"],
            "capital_loss": st.session_state["inp_capital_loss"],
            "workclass": st.session_state["inp_workclass"],
            "education": st.session_state["inp_education"],
            "marital_status": st.session_state["inp_marital_status"],
            "occupation": st.session_state["inp_occupation"],
            "relationship": st.session_state["inp_relationship"],
            "race": st.session_state["inp_race"],
            "sex": st.session_state["inp_sex"],
            "native_country": st.session_state["inp_native_country"],
        }
        input_df = build_input_dataframe(raw_columns, input_values)
        X_proc = preprocessor.transform(input_df)
        model = models[selected_model_name]

        if hasattr(model, "predict_proba"):
            proba_pos = float(model.predict_proba(X_proc)[0, 1])
            pred_label = 1 if proba_pos >= threshold else 0
        else:
            pred_label = int(model.predict(X_proc)[0])
            proba_pos = float(pred_label)

        proba_neg = 1.0 - proba_pos
        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Hasil Prediksi", ">50K" if pred_label == 1 else "<=50K")
        r2.metric("Probabilitas `>50K`", f"{proba_pos * 100:.2f}%")
        r3.metric("Probabilitas `<=50K`", f"{proba_neg * 100:.2f}%")
        st.progress(
            min(max(proba_pos, 0.0), 1.0),
            text=f"Probabilitas `>50K`: {proba_pos * 100:.2f}% (Threshold: {threshold:.2f})",
        )


def main() -> None:
    inject_custom_css()

    preprocessor, metadata, models = load_artifacts()
    if preprocessor is None or metadata is None or not models:
        st.error(
            "Artefak model belum ditemukan di folder `models/`. "
            "Jalankan `python train.py` terlebih dahulu."
        )
        return

    raw_columns: List[str] = metadata.get("raw_columns", [])
    feature_names: List[str] = list(metadata.get("feature_names", []))
    options_map = load_reference_options(raw_columns)
    metrics_df = load_metrics_table()
    ensure_session_initialized(options_map)

    selected_model_name, threshold = render_sidebar(models, options_map)
    page = st.session_state["active_page"]

    if page == "Beranda":
        render_beranda(metrics_df, len(feature_names) or 104)
    elif page == "EDA & Preprocessing":
        render_eda_preprocessing()
    elif page == "Pemodelan & Evaluasi":
        render_evaluasi(models, feature_names, selected_model_name)
    elif page == "Prediksi Pendapatan":
        render_prediksi(
            preprocessor=preprocessor,
            models=models,
            raw_columns=raw_columns,
            options_map=options_map,
            selected_model_name=selected_model_name,
            threshold=threshold,
        )


if __name__ == "__main__":
    main()