"""
Modular UI, validation, signal plotting, and inference components for app.py.
Reuses Part 2 column standardization and Part 3 feature engineering without
retraining models or duplicating feature extraction logic.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.data_loader import standardize_columns
from src.feature_engineering import build_features_from_dataframe
from src.signal_analysis import detect_electrical_columns, estimate_sampling_rate

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_PATH = MODELS_DIR / "solar_pv_fault_model.pkl"
FEATURES_PATH = MODELS_DIR / "feature_columns.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

FEATURE_STAT_SUFFIXES = (
    "_mean",
    "_std",
    "_min",
    "_max",
    "_rms",
    "_ptp",
    "_dom_freq",
    "_spec_energy",
)


def apply_custom_theme() -> None:
    """Apply clean white and navy-blue professional theme CSS."""
    st.markdown(
        """
        <style>
            .stApp {
                background-color: #ffffff;
                color: #0a2540;
            }
            section[data-testid="stSidebar"] {
                background-color: #0a2540;
            }
            section[data-testid="stSidebar"] * {
                color: #f8fafc !important;
            }
            section[data-testid="stSidebar"] .stButton > button {
                background-color: #1e3a8a;
                border: 1px solid #3b82f6;
                color: #ffffff !important;
            }
            .hero-banner {
                background: linear-gradient(135deg, #0a2540 0%, #1e3a8a 100%);
                color: #ffffff;
                padding: 1.5rem 1.75rem;
                border-radius: 10px;
                margin-bottom: 1.25rem;
            }
            .hero-banner h1 {
                color: #ffffff !important;
                font-size: 1.65rem;
                margin-bottom: 0.35rem;
            }
            .hero-banner p {
                color: #dbeafe !important;
                margin: 0;
                font-size: 1rem;
            }
            .kpi-card {
                background-color: #f8fafc;
                border: 1px solid #cbd5e1;
                border-left: 4px solid #1e3a8a;
                border-radius: 8px;
                padding: 0.85rem 1rem;
                margin-bottom: 0.75rem;
            }
            .kpi-label {
                font-size: 0.78rem;
                text-transform: uppercase;
                letter-spacing: 0.04em;
                color: #475569;
                margin-bottom: 0.25rem;
            }
            .kpi-value {
                font-size: 1.25rem;
                font-weight: 700;
                color: #0a2540;
                word-break: break-word;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str) -> None:
    """Render a styled navy-accent KPI card."""
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def check_required_artifacts() -> Tuple[bool, List[str]]:
    """Verify that all Part 3 model and metadata files exist on disk."""
    required = [MODEL_PATH, FEATURES_PATH, METADATA_PATH]
    missing = [str(p.relative_to(PROJECT_ROOT)) for p in required if not p.exists()]
    return len(missing) == 0, missing


@st.cache_resource(show_spinner=False)
def load_model_artifacts() -> Tuple[Any, List[str], Dict]:
    """Load saved Joblib model, feature column order, and evaluation metadata."""
    model = joblib.load(MODEL_PATH)
    feature_cols: List[str] = joblib.load(FEATURES_PATH)
    metadata: Dict = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, feature_cols, metadata


def load_text_report(path: Path) -> Optional[str]:
    """Safely read a saved text report if it exists."""
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


def infer_required_raw_channels(feature_cols: List[str]) -> List[str]:
    """Infer raw electrical channels required by the saved engineered feature list."""
    channels = []
    seen = set()
    for feat in feature_cols:
        base = feat
        for suffix in FEATURE_STAT_SUFFIXES:
            if feat.endswith(suffix):
                base = feat[: -len(suffix)]
                break
        if base not in seen:
            seen.add(base)
            channels.append(base)
    return channels


def prepare_uploaded_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names, coerce electrical strings safely, and derive Ppv."""
    clean_df = standardize_columns(df.copy())

    for col in clean_df.columns:
        if col in {"experiment_id", "scenario_code", "operation_mode", "source_file", "fault_code", "fault_name"}:
            continue
        if not pd.api.types.is_numeric_dtype(clean_df[col]):
            converted = pd.to_numeric(clean_df[col], errors="coerce")
            if converted.notna().sum() > 0:
                clean_df[col] = converted

    if "Ppv" not in clean_df.columns and {"Vpv", "Ipv"}.issubset(clean_df.columns):
        clean_df["Ppv"] = clean_df["Vpv"] * clean_df["Ipv"]

    return clean_df


def validate_uploaded_dataframe(
    df: pd.DataFrame,
    required_channels: Optional[List[str]] = None,
) -> Tuple[bool, List[str], List[str]]:
    """Validate uploaded CSV for emptiness, row count, and required electrical columns."""
    errors: List[str] = []
    warnings: List[str] = []

    if df.empty:
        errors.append("The uploaded CSV contains 0 rows.")
        return False, errors, warnings

    if len(df) < 10:
        errors.append(f"At least 10 rows are required for signal windowing (found {len(df)}).")

    electrical_cols = detect_electrical_columns(df)
    if not electrical_cols:
        errors.append("No numerical electrical measurement columns were detected.")

    if required_channels:
        missing = [
            ch for ch in required_channels
            if ch not in df.columns and not (ch == "Ppv" and {"Vpv", "Ipv"}.issubset(df.columns))
        ]
        if missing:
            errors.append(
                f"Missing required electrical columns expected by the trained model: {missing}"
            )

    if not errors and len(df) < 200:
        warnings.append(
            f"Uploaded file has {len(df)} rows (< 200). An adaptive smaller window will be used; "
            "for highest accuracy, upload recordings with at least 200 samples."
        )

    missing_ratio = float(df[electrical_cols].isna().mean().max()) if electrical_cols else 0.0
    if missing_ratio > 0.25:
        warnings.append(
            "One or more electrical columns contain >25% missing/non-numeric values; "
            "imputation will be applied automatically."
        )

    return len(errors) == 0, errors, warnings


def compute_signal_statistics(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, List[str]]]:
    """Compute Mean, Std Dev, Min, Max, and RMS for available electrical parameters."""
    electrical_cols = detect_electrical_columns(df)
    rows = []
    groups: Dict[str, List[str]] = {"voltage": [], "current": [], "power": [], "other": []}

    for col in electrical_cols:
        vals = df[col].replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=np.float64)
        if len(vals) == 0:
            continue

        rows.append(
            {
                "Parameter": col,
                "Mean": float(np.mean(vals)),
                "Std Dev": float(np.std(vals)),
                "Min": float(np.min(vals)),
                "Max": float(np.max(vals)),
                "RMS": float(np.sqrt(np.mean(vals ** 2))),
            }
        )

        cl = col.lower()
        if cl.startswith("v"):
            groups["voltage"].append(col)
        elif cl.startswith("i"):
            groups["current"].append(col)
        elif cl.startswith("p"):
            groups["power"].append(col)
        else:
            groups["other"].append(col)

    return pd.DataFrame(rows), groups


def plot_time_series_signals(
    df: pd.DataFrame,
    channels: List[str],
    title: str,
    ylabel: str,
    max_plot_points: int = 4000,
) -> plt.Figure:
    """Plot time-series waveforms with uniform display downsampling for responsiveness."""
    step = max(1, len(df) // max_plot_points)
    plot_df = df.iloc[::step].copy()

    x_col = "Time" if "Time" in plot_df.columns else None
    x_vals = plot_df[x_col].to_numpy() if x_col else np.arange(len(plot_df))

    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    palette = ["#0a2540", "#1d4ed8", "#0284c7", "#0f766e", "#64748b"]
    for idx, ch in enumerate(channels[:5]):
        ax.plot(x_vals, plot_df[ch].to_numpy(), label=ch, linewidth=1.15, color=palette[idx % len(palette)])

    ax.set_title(title, fontweight="bold", color="#0a2540")
    ax.set_xlabel("Time (s)" if x_col else "Sample Index")
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5, ncol=2)
    plt.tight_layout()
    return fig


def plot_signal_distributions(df: pd.DataFrame, channels: List[str]) -> plt.Figure:
    """Plot clean histograms for primary electrical signals."""
    sample_df = df.sample(n=min(len(df), 25000), random_state=42)
    n = len(channels)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8))
    if n == 1:
        axes = [axes]

    for ax, ch in zip(axes, channels):
        vals = sample_df[ch].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
        ax.hist(vals, bins=35, color="#1e3a8a", alpha=0.82, edgecolor="#ffffff")
        ax.set_title(f"{ch} Distribution", fontweight="bold", color="#0a2540")
        ax.set_xlabel(ch)
        ax.set_ylabel("Count")
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    plt.tight_layout()
    return fig


def _build_window_time_ranges(df: pd.DataFrame, n_windows: int, effective_win: int) -> List[Tuple[Optional[float], Optional[float]]]:
    """Extract start/end timestamps per window if Time is present."""
    if "Time" not in df.columns:
        return [(None, None)] * n_windows
    sorted_t = df["Time"].sort_values().to_numpy() if "experiment_id" not in df.columns else df["Time"].to_numpy()
    ranges = []
    for w in range(n_windows):
        s = w * effective_win
        e = min(len(sorted_t) - 1, s + effective_win - 1)
        ranges.append((float(sorted_t[s]), float(sorted_t[e])))
    return ranges


def run_fault_prediction(
    df: pd.DataFrame,
    model: Any,
    feature_cols: List[str],
    window_size: int = 200,
) -> Tuple[pd.DataFrame, Dict]:
    """Apply Part 3 window feature engineering and predict fault classes."""
    work_df = df.copy()
    if "experiment_id" in work_df.columns and work_df["experiment_id"].nunique() > 1:
        work_df = work_df.sort_values(["experiment_id", "Time"] if "Time" in work_df.columns else ["experiment_id"])
    elif "Time" in work_df.columns:
        work_df = work_df.sort_values("Time")

    fs = estimate_sampling_rate(work_df) or 10000.0
    electrical_cols = detect_electrical_columns(work_df)

    feat_df, _ = build_features_from_dataframe(
        work_df,
        electrical_cols=electrical_cols,
        target_col=None,
        window_size=window_size,
        fs=fs,
        expected_feature_columns=feature_cols,
    )

    X = feat_df[feature_cols]
    preds = model.predict(X)

    has_proba = hasattr(model, "predict_proba")
    confidences = model.predict_proba(X).max(axis=1) if has_proba else None

    results_df = pd.DataFrame(
        {
            "Window": feat_df["window_idx"] if "window_idx" in feat_df.columns else np.arange(len(preds)),
            "Predicted_Class": preds,
            "Status": ["Normal" if str(p).lower() == "normal" else "Faulty" for p in preds],
        }
    )

    if "experiment_id" in feat_df.columns and feat_df["experiment_id"].nunique() > 1:
        results_df.insert(0, "Experiment", feat_df["experiment_id"].values)
    elif "Time" in work_df.columns:
        eff_win = window_size if len(work_df) >= window_size else max(10, len(work_df))
        t_ranges = _build_window_time_ranges(work_df, len(results_df), eff_win)
        results_df.insert(1, "Time_Start_s", [round(r[0], 4) if r[0] is not None else None for r in t_ranges])
        results_df.insert(2, "Time_End_s", [round(r[1], 4) if r[1] is not None else None for r in t_ranges])

    if confidences is not None:
        results_df["Confidence (%)"] = np.round(confidences * 100.0, 2)

    normal_count = int((results_df["Status"] == "Normal").sum())
    fault_count = int((results_df["Status"] == "Faulty").sum())
    total_windows = len(results_df)

    if fault_count > 0:
        fault_series = results_df.loc[results_df["Status"] == "Faulty", "Predicted_Class"]
        primary_fault = str(fault_series.mode().iloc[0])
        overall_status = "Faulty"
        display_diagnosis = primary_fault
    else:
        primary_fault = None
        overall_status = "Normal"
        display_diagnosis = str(results_df["Predicted_Class"].mode().iloc[0])

    summary = {
        "total_windows": total_windows,
        "normal_windows": normal_count,
        "fault_windows": fault_count,
        "overall_status": overall_status,
        "primary_class": str(results_df["Predicted_Class"].mode().iloc[0]),
        "primary_fault_class": primary_fault,
        "display_diagnosis": display_diagnosis,
        "mean_confidence": float(np.mean(confidences)) if confidences is not None else None,
    }
    return results_df, summary
