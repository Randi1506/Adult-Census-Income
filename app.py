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


st.set_page_config(
    page_title="Adult Census Income — ML Dashboard",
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
    if "active_preset" not in st.session_state:
        st.session_state["active_preset"] = "Custom / Default"
        apply_preset("Custom / Default", options_map)


def main() -> None:
    st.title("📊 Klasifikasi Pendapatan Adult Census Income")
    st.caption(
        "Aplikasi web end-to-end (EDA, Preprocessing bebas data leakage, "
        "Pemodelan, Evaluasi Metrik, dan Prediksi Interaktif)"
    )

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

    kpi1, kpi2, kpi3, kpi4 = st.columns(4)
    kpi1.metric("Jumlah Model", f"{len(models)} Model")
    kpi2.metric("Fitur Terproses", f"{len(feature_names) or 104} Fitur")
    if metrics_df is not None and not metrics_df.empty:
        best_row = metrics_df.iloc[0]
        kpi3.metric("Model F1 Terbaik", str(best_row["model"]))
        kpi4.metric("F1 / ROC-AUC", f"{best_row['f1_score']:.4f} / {best_row['roc_auc']:.4f}")
    else:
        kpi3.metric("Model Default", "gradient_boosting")
        kpi4.metric("Evaluasi", "Jalankan evaluasi.py")

    with st.sidebar:
        st.header("Pengaturan Model")
        model_keys = list(models.keys())
        default_idx = model_keys.index("gradient_boosting") if "gradient_boosting" in model_keys else 0
        selected_model_name = st.selectbox("Pilih Model", options=model_keys, index=default_idx)
        threshold = st.slider(
            "Threshold Probabilitas Kelas >50K",
            min_value=0.10,
            max_value=0.90,
            value=0.50,
            step=0.05,
        )

        st.divider()
        st.subheader("Preset Profil Uji")
        chosen_preset = st.selectbox(
            "Pilih Skenario Input",
            options=list(PRESETS.keys()),
            key="active_preset",
            on_change=lambda: apply_preset(st.session_state["active_preset"], options_map),
        )
        if st.button("Terapkan Ulang Preset"):
            apply_preset(chosen_preset, options_map)
            st.rerun()

    tab_pred, tab_eval, tab_eda = st.tabs(
        ["🔮 Prediksi Pendapatan", "📈 Evaluasi Model", "🖼️ Visualisasi EDA"]
    )

    with tab_pred:
        st.subheader("Input Data Individu")
        col1, col2, col3 = st.columns(3)

        with col1:
            age = st.number_input("Usia (`age`)", min_value=17, max_value=90, step=1, key="inp_age")
            education_num = st.number_input(
                "Lama Pendidikan (`education_num`)", min_value=1, max_value=16, step=1, key="inp_education_num"
            )
            hours_per_week = st.number_input(
                "Jam Kerja / Minggu (`hours_per_week`)", min_value=1, max_value=99, step=1, key="inp_hours_per_week"
            )
            capital_gain = st.number_input(
                "Capital Gain (`capital_gain`)", min_value=0, max_value=99999, step=100, key="inp_capital_gain"
            )
            capital_loss = st.number_input(
                "Capital Loss (`capital_loss`)", min_value=0, max_value=4356, step=50, key="inp_capital_loss"
            )

        def cat_select(label: str, col_name: str, fallback: List[str], state_key: str):
            choices = options_map.get(col_name) or fallback
            if st.session_state.get(state_key) not in choices:
                st.session_state[state_key] = choices[0]
            return st.selectbox(label, options=choices, key=state_key)

        with col2:
            workclass = cat_select(
                "Jenis Pekerjaan (`workclass`)",
                "workclass",
                ["Private", "Self-emp-not-inc", "Local-gov", "State-gov", "Self-emp-inc", "Federal-gov"],
                "inp_workclass",
            )
            education = cat_select(
                "Jenjang Pendidikan (`education`)",
                "education",
                ["HS-grad", "Some-college", "Bachelors", "Masters", "Assoc-voc", "Doctorate"],
                "inp_education",
            )
            marital_status = cat_select(
                "Status Pernikahan (`marital_status`)",
                "marital_status",
                ["Married-civ-spouse", "Never-married", "Divorced", "Separated", "Widowed"],
                "inp_marital_status",
            )
            occupation = cat_select(
                "Bidang Pekerjaan (`occupation`)",
                "occupation",
                ["Prof-specialty", "Craft-repair", "Exec-managerial", "Adm-clerical", "Sales", "Other-service"],
                "inp_occupation",
            )

        with col3:
            relationship = cat_select(
                "Hubungan Keluarga (`relationship`)",
                "relationship",
                ["Husband", "Not-in-family", "Own-child", "Unmarried", "Wife", "Other-relative"],
                "inp_relationship",
            )
            race = cat_select(
                "Ras (`race`)",
                "race",
                ["White", "Black", "Asian-Pac-Islander", "Amer-Indian-Eskimo", "Other"],
                "inp_race",
            )
            sex = cat_select(
                "Jenis Kelamin (`sex`)",
                "sex",
                ["Male", "Female"],
                "inp_sex",
            )
            native_country = cat_select(
                "Negara Asal (`native_country`)",
                "native_country",
                ["United-States", "Mexico", "Philippines", "Germany", "Canada", "India"],
                "inp_native_country",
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

            proba_neg = 1.0 - proba_pos
            st.divider()
            res_col1, res_col2, res_col3 = st.columns(3)
            label_text = ">50K" if pred_label == 1 else "<=50K"
            with res_col1:
                st.metric("Hasil Prediksi", label_text)
            with res_col2:
                st.metric("Probabilitas `>50K`", f"{proba_pos * 100:.2f}%")
            with res_col3:
                st.metric("Probabilitas `<=50K`", f"{proba_neg * 100:.2f}%")

            st.progress(
                min(max(proba_pos, 0.0), 1.0),
                text=f"Probabilitas `>50K`: {proba_pos * 100:.2f}% (Threshold: {threshold:.2f})",
            )

            with st.expander("Ringkasan Input"):
                st.dataframe(pd.DataFrame([input_values]), use_container_width=True)

    with tab_eval:
        st.subheader("Ringkasan Metrik Evaluasi")
        if metrics_df is not None:
            st.dataframe(metrics_df, use_container_width=True)
        else:
            st.info("File `evaluations/ringkasan_metrik.csv` belum ditemukan. Jalankan `python evaluasi.py`.")

        top_feat_df = get_top_features(models[selected_model_name], feature_names, top_n=10)
        if top_feat_df is not None:
            st.subheader(f"Top 10 Fitur Berpengaruh — `{selected_model_name}`")
            st.bar_chart(top_feat_df.set_index("feature")["importance"])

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
        st.subheader("Catatan Utama EDA & Preprocessing")
        st.markdown(
            """
            * **Ketidakseimbangan kelas:** `<=50K` (~75,92%) vs `>50K` (~24,08%), sehingga evaluasi memprioritaskan F1-score, Precision, Recall, Confusion Matrix, dan ROC-AUC.
            * **Outlier:** Nilai ekstrem pada `capital_gain` (`99.999`) dan `capital_loss` (`4.356`) dipertahankan dan diproses lewat imputasi median serta `ColumnTransformer`.
            * **Duplikat:** Duplikat pada data *train* dihapus saat *preprocessing*, sementara data *test* resmi tetap dipertahankan.
            """
        )

        st.subheader("Grafik EDA")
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