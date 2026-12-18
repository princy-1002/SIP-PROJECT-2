"""
Part 4: Streamlit Web Application
Solar PV Fault Detection and Classification Dashboard
Reuses Part 3 feature engineering and saved Joblib model artifacts.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard_components import (  # noqa: E402
    GRAPHS_DIR,
    REPORTS_DIR,
    apply_custom_theme,
    check_required_artifacts,
    compute_signal_statistics,
    infer_required_raw_channels,
    load_model_artifacts,
    load_text_report,
    plot_signal_distributions,
    plot_time_series_signals,
    prepare_uploaded_dataframe,
    render_kpi_card,
    run_fault_prediction,
    validate_uploaded_dataframe,
)

st.set_page_config(
    page_title="Solar PV Fault Detection Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def init_session_state() -> None:
    """Initialize session state keys for uploaded CSV data and predictions."""
    defaults = {
        "uploaded_df": None,
        "uploaded_filename": None,
        "prediction_df": None,
        "prediction_summary": None,
        "uploader_key": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def reset_uploaded_data() -> None:
    """Clear uploaded dataset and prediction state cleanly."""
    st.session_state["uploaded_df"] = None
    st.session_state["uploaded_filename"] = None
    st.session_state["prediction_df"] = None
    st.session_state["prediction_summary"] = None
    st.session_state["uploader_key"] += 1


def render_sidebar(artifacts_ok: bool, missing_files: list[str]) -> str:
    """Render sidebar navigation, artifact status, and dataset reset button."""
    with st.sidebar:
        st.markdown("## ☀️ Solar PV Diagnostics")
        st.caption("Electrical Signal Analysis & ML Fault Detection")
        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Home / Overview",
                "Dataset Upload",
                "Electrical Signal Analysis",
                "AI Fault Detection",
                "Model Performance",
            ],
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("**System Status**")
        if artifacts_ok:
            st.success("Model Artifacts Ready")
        else:
            st.error("Missing Part 3 Artifacts")
            for mf in missing_files:
                st.caption(f"• {mf}")

        if st.session_state["uploaded_filename"]:
            st.info(f"Active File:\n`{st.session_state['uploaded_filename']}`")
            if st.button("Reset Uploaded Data", use_container_width=True):
                reset_uploaded_data()
                st.rerun()

        st.divider()
        st.caption("Stack: Python • SciPy • Scikit-learn • Joblib • Streamlit")

    return page


def render_home_page(artifacts_ok: bool, missing_files: list[str]) -> None:
    """Section A: Home / Overview."""
    st.markdown(
        """
        <div class="hero-banner">
            <h1>Machine Learning-Based Solar Photovoltaic Fault Detection & Classification</h1>
            <p>Software-driven electrical signal analysis and automated fault diagnosis for grid-connected PV systems.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not artifacts_ok:
        st.error(
            "Required Part 3 model files are missing. Run `python src/model_training.py` first before running predictions."
        )
        for mf in missing_files:
            st.write(f"- Missing: `{mf}`")

    col1, col2 = st.columns([1.2, 1.0], gap="large")
    with col1:
        st.subheader("Purpose of the System")
        st.write(
            "This application analyzes electrical measurements from solar photovoltaic (PV) arrays "
            "and inverters—such as PV voltage (`Vpv`), PV current (`Ipv`), derived DC power (`Ppv`), "
            "DC-link voltage (`Vdc`), and 3-phase AC signals—to distinguish normal operation from "
            "electrical, array, sensor, grid, and controller faults."
        )

        st.subheader("Fault Detection Workflow")
        st.markdown(
            """
            1. **Upload Electrical CSV:** Load time-series PV electrical measurements in **Dataset Upload**.
            2. **Schema Validation:** Verify that required electrical columns and numeric values exist.
            3. **Signal Analysis:** Inspect time-domain waveforms, RMS/mean/std metrics, and distributions.
            4. **Window Feature Extraction:** Apply the exact Part 3 sliding-window & SciPy FFT pipeline.
            5. **ML Classification:** Run the saved scikit-learn pipeline and export window-level CSV results.
            """
        )

    with col2:
        st.subheader("Available Model Information")
        if artifacts_ok:
            _, feature_cols, metadata = load_model_artifacts()
            train_cfg = metadata.get("training_config", {})
            class_labels = metadata.get("class_labels", [])

            c1, c2 = st.columns(2)
            with c1:
                render_kpi_card("Selected Model", str(metadata.get("best_model_name", "N/A")))
                render_kpi_card("Input Features", str(len(feature_cols)))
            with c2:
                render_kpi_card("Window Size", f"{train_cfg.get('window_size_samples', 'N/A')} samples")
                render_kpi_card("Fault Classes", str(len(class_labels)))

            st.markdown("**Supported Operating & Fault Classes:**")
            for lbl in class_labels:
                st.markdown(f"- `{lbl}`")
        else:
            st.info("Model metadata will appear here once `models/model_metadata.json` is generated in Part 3.")

    st.divider()
    st.subheader("How to Use This Application")
    st.markdown(
        "- Go to **Dataset Upload** and upload a raw GPVS-Faults CSV (e.g., `F0M.csv`, `F4M.csv`) or compatible test CSV.\n"
        "- Open **Electrical Signal Analysis** to explore voltage, current, and power waveforms and summary statistics.\n"
        "- Open **AI Fault Detection** to run the trained ML pipeline, view normal/faulty status, inspect window predictions, and download results.\n"
        "- Open **Model Performance** to review the saved unseen-test evaluation metrics, confusion matrix, and feature importances."
    )


def render_upload_page(artifacts_ok: bool) -> None:
    """Section B: Dataset Upload & Validation."""
    st.title("Dataset Upload & Validation")
    st.write("Upload a solar PV electrical CSV file for signal inspection and ML fault detection.")

    required_channels = []
    if artifacts_ok:
        _, feature_cols, _ = load_model_artifacts()
        required_channels = infer_required_raw_channels(feature_cols)
        with st.expander("Expected Input Electrical Columns (from Trained Model)", expanded=False):
            st.write(
                "Required measured columns (note: `Ppv` is automatically derived if `Vpv` and `Ipv` are present):"
            )
            st.code(", ".join(required_channels))

    uploaded_file = st.file_uploader(
        "Choose a PV electrical CSV file",
        type=["csv"],
        key=f"csv_uploader_{st.session_state['uploader_key']}",
    )

    if uploaded_file is not None:
        try:
            with st.spinner("Reading and validating CSV file..."):
                raw_df = pd.read_csv(uploaded_file)
                if raw_df.shape[1] == 1:
                    uploaded_file.seek(0)
                    for sep in [";", "\t"]:
                        alt_df = pd.read_csv(uploaded_file, sep=sep)
                        if alt_df.shape[1] > 1:
                            raw_df = alt_df
                            break
                        uploaded_file.seek(0)

                prepared_df = prepare_uploaded_dataframe(raw_df)
                is_valid, errors, warnings = validate_uploaded_dataframe(
                    prepared_df, required_channels=required_channels
                )

            if not is_valid:
                st.error("Uploaded CSV failed validation:")
                for err in errors:
                    st.write(f"• {err}")
                st.write(f"Columns found in file: `{list(prepared_df.columns)}`")
                return

            for warn in warnings:
                st.warning(warn)

            st.session_state["uploaded_df"] = prepared_df
            st.session_state["uploaded_filename"] = uploaded_file.name
            st.session_state["prediction_df"] = None
            st.session_state["prediction_summary"] = None
            st.success(f"Successfully loaded and validated `{uploaded_file.name}`.")

        except Exception as exc:
            st.error(f"Could not read CSV file: {exc}")
            return

    active_df = st.session_state.get("uploaded_df")
    if active_df is not None:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Rows", f"{len(active_df):,}")
        with c2:
            render_kpi_card("Columns", f"{active_df.shape[1]}")
        with c3:
            missing_cells = int(active_df.isna().sum().sum())
            render_kpi_card("Missing Values", f"{missing_cells:,}")
        with c4:
            if st.button("Clear / Reset File", use_container_width=True):
                reset_uploaded_data()
                st.rerun()

        st.subheader("Data Preview (First 50 Rows)")
        st.dataframe(active_df.head(50), use_container_width=True)
    else:
        st.info("No CSV file currently loaded. Upload a `.csv` file above to begin.")


def render_signal_analysis_page() -> None:
    """Section C: Electrical Signal Analysis."""
    st.title("Electrical Signal Analysis")
    df = st.session_state.get("uploaded_df")
    if df is None:
        st.warning("Please upload a valid CSV file in **Dataset Upload** first.")
        return

    with st.spinner("Computing electrical signal statistics and waveforms..."):
        stats_df, channel_groups = compute_signal_statistics(df)

    if stats_df.empty:
        st.error("No numerical electrical parameters were found in the uploaded dataset.")
        return

    st.subheader("Electrical Parameter Summary Statistics")
    st.dataframe(
        stats_df.style.format(
            {"Mean": "{:.4f}", "Std Dev": "{:.4f}", "Min": "{:.4f}", "Max": "{:.4f}", "RMS": "{:.4f}"}
        ),
        use_container_width=True,
    )

    tab_v, tab_i, tab_p, tab_dist = st.tabs(
        ["Voltage Analysis", "Current Analysis", "Power Analysis", "Distributions"]
    )

    with tab_v:
        v_cols = channel_groups["voltage"]
        if v_cols:
            fig_v = plot_time_series_signals(df, v_cols, "Voltage Waveforms", "Voltage (V)")
            st.pyplot(fig_v, use_container_width=True)
        else:
            st.info("No voltage columns detected in the uploaded dataset.")

    with tab_i:
        i_cols = channel_groups["current"]
        if i_cols:
            fig_i = plot_time_series_signals(df, i_cols, "Current Waveforms", "Current (A)")
            st.pyplot(fig_i, use_container_width=True)
        else:
            st.info("No current columns detected in the uploaded dataset.")

    with tab_p:
        p_cols = channel_groups["power"]
        if p_cols:
            fig_p = plot_time_series_signals(df, p_cols, "Power Signals", "Power (W)")
            st.pyplot(fig_p, use_container_width=True)
        else:
            st.info("No power columns available (requires `Ppv` or both `Vpv` and `Ipv`).")

    with tab_dist:
        all_primary = channel_groups["voltage"][:2] + channel_groups["current"][:2] + channel_groups["power"][:1]
        if all_primary:
            fig_d = plot_signal_distributions(df, all_primary)
            st.pyplot(fig_d, use_container_width=True)
        else:
            st.info("No primary channels available for distribution plots.")


def render_fault_detection_page(artifacts_ok: bool, missing_files: list[str]) -> None:
    """Section D: AI Fault Detection."""
    st.title("AI Fault Detection & Classification")

    if not artifacts_ok:
        st.error("Cannot run AI Fault Detection because Part 3 model artifacts are missing:")
        for mf in missing_files:
            st.write(f"- `{mf}`")
        return

    df = st.session_state.get("uploaded_df")
    if df is None:
        st.warning("Please upload a valid CSV file in **Dataset Upload** first.")
        return

    model, feature_cols, metadata = load_model_artifacts()
    window_size = int(metadata.get("training_config", {}).get("window_size_samples", 200))

    col_btn, col_info = st.columns([1, 2])
    with col_btn:
        run_clicked = st.button("Run Fault Detection", type="primary", use_container_width=True)
    with col_info:
        st.caption(
            f"Loaded model: `{metadata.get('best_model_name')}` | "
            f"Expected features: `{len(feature_cols)}` | Window size: `{window_size}` samples"
        )

    if run_clicked or st.session_state.get("prediction_df") is not None:
        if run_clicked:
            try:
                with st.spinner("Extracting window features and predicting fault classes..."):
                    pred_df, summary = run_fault_prediction(
                        df=df,
                        model=model,
                        feature_cols=feature_cols,
                        window_size=window_size,
                    )
                st.session_state["prediction_df"] = pred_df
                st.session_state["prediction_summary"] = summary
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
                return

        pred_df = st.session_state["prediction_df"]
        summary = st.session_state["prediction_summary"]

        if summary["overall_status"] == "Normal":
            st.success(
                f"NORMAL OPERATION DETECTED — Predicted Condition: `{summary['primary_class']}` "
                f"({summary['normal_windows']}/{summary['total_windows']} windows normal)"
            )
        else:
            st.warning(
                f"FAULT DETECTED — Predicted Fault Category: `{summary['primary_fault_class']}` "
                f"({summary['fault_windows']}/{summary['total_windows']} faulty windows detected)"
            )

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            render_kpi_card("Total Windows Analyzed", f"{summary['total_windows']}")
        with k2:
            render_kpi_card("Status", summary["overall_status"])
        with k3:
            render_kpi_card("Primary Diagnosis", summary["display_diagnosis"])
        with k4:
            conf_text = (
                f"{summary['mean_confidence'] * 100:.2f}%"
                if summary["mean_confidence"] is not None
                else "Not Supported"
            )
            render_kpi_card("Mean Confidence", conf_text)

        st.subheader("Window-Level Class Breakdown")
        breakdown_df = (
            pred_df["Predicted_Class"]
            .value_counts()
            .rename_axis("Fault Class")
            .reset_index(name="Window Count")
        )
        breakdown_df["Share (%)"] = (breakdown_df["Window Count"] / len(pred_df) * 100).round(2)
        st.dataframe(breakdown_df, use_container_width=True)

        st.subheader("Prediction Results Table")
        st.dataframe(pred_df, use_container_width=True, height=340)

        csv_bytes = pred_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            label="Download Prediction Results (CSV)",
            data=csv_bytes,
            file_name="pv_fault_predictions.csv",
            mime="text/csv",
            type="primary",
        )


def render_model_performance_page(artifacts_ok: bool, missing_files: list[str]) -> None:
    """Section E: Model Performance (strictly from saved Part 3 artifacts)."""
    st.title("Model Performance & Saved Evaluation Metrics")

    if not artifacts_ok:
        st.error("Saved evaluation metadata is unavailable because Part 3 artifacts are missing:")
        for mf in missing_files:
            st.write(f"- `{mf}`")
        return

    _, _, metadata = load_model_artifacts()
    best_name = metadata.get("best_model_name", "Unknown")
    test_metrics = metadata.get("test_evaluation_metrics", {})
    best_metrics = test_metrics.get(best_name, {})

    if not best_metrics:
        st.warning("No saved evaluation metrics found inside `models/model_metadata.json`.")
        return

    st.subheader(f"Selected Best Model: `{best_name}` (Unseen Test Set)")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card("Test Accuracy", f"{best_metrics['test_accuracy'] * 100:.2f}%")
    with c2:
        render_kpi_card("Precision (Macro)", f"{best_metrics['precision_macro'] * 100:.2f}%")
    with c3:
        render_kpi_card("Recall (Macro)", f"{best_metrics['recall_macro'] * 100:.2f}%")
    with c4:
        render_kpi_card("F1-Score (Macro)", f"{best_metrics['f1_macro'] * 100:.2f}%")

    st.subheader("All Evaluated Models Comparison (Saved Results)")
    rows = []
    cv_results = metadata.get("cv_results", {})
    for m_name, m_vals in test_metrics.items():
        cv_vals = cv_results.get(m_name, {})
        rows.append(
            {
                "Model": m_name,
                "Selected": "Yes" if m_name == best_name else "No",
                "CV Macro-F1 (Train)": cv_vals.get("cv_macro_f1_mean"),
                "Test Accuracy": m_vals.get("test_accuracy"),
                "Precision (Macro)": m_vals.get("precision_macro"),
                "Recall (Macro)": m_vals.get("recall_macro"),
                "F1-Score (Macro)": m_vals.get("f1_macro"),
                "F1-Score (Weighted)": m_vals.get("f1_weighted"),
            }
        )
    comp_df = pd.DataFrame(rows)
    st.dataframe(
        comp_df.style.format(
            {
                "CV Macro-F1 (Train)": "{:.4f}",
                "Test Accuracy": "{:.4f}",
                "Precision (Macro)": "{:.4f}",
                "Recall (Macro)": "{:.4f}",
                "F1-Score (Macro)": "{:.4f}",
                "F1-Score (Weighted)": "{:.4f}",
            },
            na_rep="N/A",
        ),
        use_container_width=True,
    )

    g1, g2 = st.columns(2)
    cm_img = GRAPHS_DIR / "confusion_matrix_heatmap.png"
    cmp_img = GRAPHS_DIR / "model_comparison.png"
    fi_img = GRAPHS_DIR / "random_forest_feature_importance.png"

    with g1:
        if cm_img.exists():
            st.image(str(cm_img), caption="Confusion Matrix (Saved Test Evaluation)", use_container_width=True)
        else:
            st.info(f"Missing graph: `{cm_img}`")

    with g2:
        if cmp_img.exists():
            st.image(str(cmp_img), caption="Model Comparison (Saved CV & Test Scores)", use_container_width=True)
        else:
            st.info(f"Missing graph: `{cmp_img}`")

    if fi_img.exists():
        st.image(str(fi_img), caption="Random Forest Feature Importance", use_container_width=True)

    report_path = REPORTS_DIR / "model_evaluation_report.txt"
    report_txt = load_text_report(report_path)
    if report_txt:
        with st.expander("Full Saved Classification Report", expanded=False):
            st.code(report_txt)


def main() -> None:
    init_session_state()
    apply_custom_theme()

    artifacts_ok, missing_files = check_required_artifacts()
    page = render_sidebar(artifacts_ok, missing_files)

    if page == "Home / Overview":
        render_home_page(artifacts_ok, missing_files)
    elif page == "Dataset Upload":
        render_upload_page(artifacts_ok)
    elif page == "Electrical Signal Analysis":
        render_signal_analysis_page()
    elif page == "AI Fault Detection":
        render_fault_detection_page(artifacts_ok, missing_files)
    elif page == "Model Performance":
        render_model_performance_page(artifacts_ok, missing_files)


if __name__ == "__main__":
    main()
