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


st.set_page_config(
    page_title="Adult Census Income — Klasifikasi Pendapatan",
    page_icon="📊",
    layout="wide",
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


def build_input_dataframe(raw_columns: List[str], values: Dict[str, object]) -> pd.DataFrame:
    row = {col: values.get(col, np.nan) for col in raw_columns}
    df = pd.DataFrame([row])
    return clean_string_columns(df)


def main() -> None:
    st.title("📊 Klasifikasi Pendapatan Adult Census Income")
    st.caption("Aplikasi interaktif berbasis Machine Learning (`<=50K` vs `>50K`)")

    preprocessor, metadata, models = load_artifacts()
    if preprocessor is None or metadata is None or not models:
        st.error(
            "Artefak model belum ditemukan di folder `models/`. "
            "Jalankan `python train.py` terlebih dahulu."
        )
        return

    raw_columns: List[str] = metadata.get("raw_columns", [])
    options_map = load_reference_options(raw_columns)

    with st.sidebar:
        st.header("Pengaturan Model")
        model_keys = list(models.keys())
        default_idx = model_keys.index("gradient_boosting") if "gradient_boosting" in model_keys else 0
        selected_model_name = st.selectbox("Pilih Model", options=model_keys, index=default_idx)
        threshold = st.slider(
            "Threshold Probabilitas Kelas `>50K`",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

    tab_pred, tab_eval, tab_eda = st.tabs(
        ["🔮 Prediksi Pendapatan", "📈 Evaluasi Model", "🖼️ Visualisasi EDA"]
    )

    with tab_pred:
        st.subheader("Input Data Individu")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Usia (`age`)", min_value=17, max_value=90, value=39, step=1)
            education_num = st.number_input(
                "Lama Pendidikan (`education_num`)", min_value=1, max_value=16, value=10, step=1
            )
            hours_per_week = st.number_input(
                "Jam Kerja / Minggu (`hours_per_week`)", min_value=1, max_value=99, value=40, step=1
            )
            capital_gain = st.number_input(
                "Capital Gain (`capital_gain`)", min_value=0, max_value=99999, value=0, step=100
            )
            capital_loss = st.number_input(
                "Capital Loss (`capital_loss`)", min_value=0, max_value=4356, value=0, step=50
            )

        def cat_select(label: str, col_name: str, fallback: List[str], default_val: str | None = None):
            choices = options_map.get(col_name) or fallback
            idx = choices.index(default_val) if default_val in choices else 0
            return st.selectbox(label, options=choices, index=idx)

        with col2:
            workclass = cat_select(
                "Jenis Pekerjaan (`workclass`)",
                "workclass",
                ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Self-emp-inc", "Federal-gov"],
                "Private",
            )
            education = cat_select(
                "Jenjang Pendidikan (`education`)",
                "education",
                ["HS-grad", "Some-college", "Bachelors", "Masters", "Assoc-voc", "Doctorate"],
                "Bachelors",
            )
            marital_status = cat_select(
                "Status Pernikahan (`marital_status`)",
                "marital_status",
                ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
                "Married-civ-spouse",
            )
            occupation = cat_select(
                "Bidang Pekerjaan (`occupation`)",
                "occupation",
                ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales", "Other-service"],
                "Prof-specialty",
            )

        with col3:
            relationship = cat_select(
                "Hubungan Keluarga (`relationship`)",
                "relationship",
                ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife", "Other-relative"],
                "Husband",
            )
            race = cat_select(
                "Ras (`race`)",
                "race",
                ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
                "White",
            )
            sex = cat_select(
                "Jenis Kelamin (`sex`)",
                "sex",
                ["Male", "Female"],
                "Male",
            )
            native_country = cat_select(
                "Negara Asal (`native_country`)",
                "native_country",
                ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India"],
                "United-States",
            )

        if st.button("Prediksi Pendapatan", type="primary"):
            input_values = {
                "age": age,
                "education_num": education_num,
                "hours_per_week": hours_per_week,
                "capital_gain": capital_gain,
                "capital_loss": capital_loss,
                "workclass": workclass,
                "education": education,
                "marital_status": marital_status,
                "occupation": occupation,
                "relationship": relationship,
                "race": race,
                "sex": sex,
                "native_country": native_country,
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

            st.divider()
            res_col1, res_col2 = st.columns(2)
            label_text = ">50K (Pendapatan Tinggi)" if pred_label == 1 else "<=50K (Pendapatan Menengah/Rendah)"
            with res_col1:
                st.metric("Hasil Prediksi", label_text)
            with res_col2:
                st.metric("Probabilitas `>50K`", f"{proba_pos * 100:.2f}%")

    with tab_eval:
        st.subheader("Ringkasan Metrik Evaluasi")
        metrics_csv = EVAL_DIR / "ringkasan_metrik.csv"
        if metrics_csv.exists():
            st.dataframe(pd.read_csv(metrics_csv), use_container_width=True)
        else:
            st.info("File `evaluations/ringkasan_metrik.csv` belum ditemukan. Jalankan `python evaluasi.py`.")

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

    with tab_eda:
        st.subheader("Grafik Eksplorasi Data (EDA)")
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


if __name__ == "__main__":
    main()