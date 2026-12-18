"""
Part 3 - Task 3: Leakage-Free Feature Engineering.
Converts cleaned time-series electrical measurements into consistent
window-based statistical and spectral features for both training and inference.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.fft import rfft, rfftfreq

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.signal_analysis import (  # noqa: E402
    NON_FEATURE_COLUMNS,
    detect_electrical_columns,
    detect_target_column,
    estimate_sampling_rate,
)

PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "solar_pv_dataset.csv"
ENGINEERED_FEATURES_CSV = PROJECT_ROOT / "data" / "processed" / "engineered_features.csv"

DEFAULT_WINDOW_SIZE = 200
SPECTRAL_PREFERRED_CHANNELS = ["Vpv", "Ipv", "Ppv", "Vdc", "Vabc", "Iabc"]
METADATA_COLS_TO_KEEP = ["experiment_id", "operation_mode", "block_id", "window_idx"]


def _extract_window_stats(arr: np.ndarray) -> Tuple[float, float, float, float, float, float]:
    """Return mean, std, min, max, rms, peak-to-peak for a 1D window array."""
    mean_v = float(np.mean(arr))
    std_v = float(np.std(arr))
    min_v = float(np.min(arr))
    max_v = float(np.max(arr))
    rms_v = float(np.sqrt(np.mean(arr ** 2)))
    ptp_v = float(max_v - min_v)
    return mean_v, std_v, min_v, max_v, rms_v, ptp_v


def _extract_spectral_features(arr: np.ndarray, fs: float) -> Tuple[float, float]:
    """Return dominant AC-coupled frequency (Hz) and normalized spectral energy."""
    centered = arr - np.mean(arr)
    n = len(centered)
    if n < 16 or fs <= 0:
        return 0.0, 0.0
    freqs = rfftfreq(n, d=1.0 / fs)
    mags = (2.0 / n) * np.abs(rfft(centered))
    if len(mags) <= 1:
        return 0.0, 0.0
    ac_mags = mags[1:]
    ac_freqs = freqs[1:]
    dom_freq = float(ac_freqs[int(np.argmax(ac_mags))])
    spec_energy = float(np.sum(ac_mags ** 2))
    return dom_freq, spec_energy


def build_features_from_dataframe(
    df: pd.DataFrame,
    electrical_cols: Optional[List[str]] = None,
    target_col: Optional[str] = None,
    window_size: int = DEFAULT_WINDOW_SIZE,
    fs: Optional[float] = None,
    n_blocks_per_group: int = 5,
    expected_feature_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Build window-based features from electrical measurements.
    Used identically during training and prediction to avoid train/serve skew.
    """
    work_df = df.copy()

    if target_col is not None and target_col in work_df.columns:
        work_df = work_df.dropna(subset=[target_col]).copy()

    if electrical_cols is None:
        electrical_cols = detect_electrical_columns(work_df)
    if not electrical_cols:
        raise ValueError("No numerical electrical columns available for feature engineering.")

    work_df[electrical_cols] = work_df[electrical_cols].replace([np.inf, -np.inf], np.nan)
    work_df = work_df.dropna(subset=electrical_cols, how="all").copy()

    if "Ppv" not in work_df.columns and {"Vpv", "Ipv"}.issubset(work_df.columns):
        work_df["Ppv"] = work_df["Vpv"] * work_df["Ipv"]
        if "Ppv" not in electrical_cols:
            electrical_cols.append("Ppv")

    if fs is None:
        fs = estimate_sampling_rate(work_df) or 10000.0

    spectral_cols = [c for c in SPECTRAL_PREFERRED_CHANNELS if c in electrical_cols]
    if not spectral_cols:
        spectral_cols = electrical_cols[: min(4, len(electrical_cols))]

    group_cols: List[str] = []
    if "experiment_id" in work_df.columns:
        group_cols.append("experiment_id")
    if target_col is not None and target_col in work_df.columns:
        group_cols.append(target_col)

    if group_cols:
        groups = work_df.groupby(group_cols, sort=True)
    else:
        groups = [(("inference_stream",), work_df)]

    time_col = "Time" if "Time" in work_df.columns else ("time" if "time" in work_df.columns else None)
    feature_rows: List[Dict] = []

    for _, grp in groups:
        if time_col:
            grp = grp.sort_values(time_col)

        grp_vals = grp[electrical_cols].ffill().bfill()
        n_rows = len(grp_vals)

        effective_win = window_size if n_rows >= window_size else max(10, n_rows)
        n_windows = n_rows // effective_win
        if n_windows == 0:
            continue

        arr_2d = grp_vals.iloc[: n_windows * effective_win].to_numpy(dtype=np.float64)
        col_index = {c: idx for idx, c in enumerate(electrical_cols)}

        exp_id = str(grp["experiment_id"].iloc[0]) if "experiment_id" in grp.columns else "unknown"
        op_mode = str(grp["operation_mode"].iloc[0]) if "operation_mode" in grp.columns else "unknown"
        label_val = grp[target_col].iloc[0] if (target_col and target_col in grp.columns) else None

        for w_idx in range(n_windows):
            start = w_idx * effective_win
            end = start + effective_win
            win_slice = arr_2d[start:end]

            row_dict: Dict = {
                "experiment_id": exp_id,
                "operation_mode": op_mode,
                "window_idx": w_idx,
                "block_id": f"{exp_id}_b{min(n_blocks_per_group - 1, (w_idx * n_blocks_per_group) // n_windows)}",
            }
            if label_val is not None:
                row_dict[target_col] = label_val

            for col in electrical_cols:
                col_arr = win_slice[:, col_index[col]]
                mean_v, std_v, min_v, max_v, rms_v, ptp_v = _extract_window_stats(col_arr)
                row_dict[f"{col}_mean"] = mean_v
                row_dict[f"{col}_std"] = std_v
                row_dict[f"{col}_min"] = min_v
                row_dict[f"{col}_max"] = max_v
                row_dict[f"{col}_rms"] = rms_v
                row_dict[f"{col}_ptp"] = ptp_v

            for scol in spectral_cols:
                col_arr = win_slice[:, col_index[scol]]
                dom_freq, spec_energy = _extract_spectral_features(col_arr, fs)
                row_dict[f"{scol}_dom_freq"] = dom_freq
                row_dict[f"{scol}_spec_energy"] = spec_energy

            feature_rows.append(row_dict)

    if not feature_rows:
        raise ValueError(
            "No complete feature windows could be generated. Check input row counts and missing values."
        )

    feat_df = pd.DataFrame(feature_rows)

    excluded = set(METADATA_COLS_TO_KEEP) | NON_FEATURE_COLUMNS
    if target_col:
        excluded.add(target_col)
    generated_feature_cols = [c for c in feat_df.columns if c not in excluded]

    if expected_feature_columns is not None:
        missing_expected = [c for c in expected_feature_columns if c not in feat_df.columns]
        if missing_expected:
            raise ValueError(
                f"Inference data is missing expected engineered features: {missing_expected[:10]}"
            )
        ordered_meta = [c for c in METADATA_COLS_TO_KEEP if c in feat_df.columns]
        if target_col and target_col in feat_df.columns:
            ordered_meta.append(target_col)
        feat_df = feat_df[ordered_meta + expected_feature_columns]
        generated_feature_cols = list(expected_feature_columns)

    return feat_df, generated_feature_cols


def run_feature_engineering(
    input_csv: Path = PROCESSED_CSV,
    output_csv: Path = ENGINEERED_FEATURES_CSV,
    window_size: int = DEFAULT_WINDOW_SIZE,
) -> Tuple[pd.DataFrame, List[str]]:
    """Load processed dataset, engineer features, and save engineered_features.csv."""
    if not input_csv.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {input_csv}. Run Part 2 preprocessing first."
        )

    print(f"[INFO] Loading {input_csv} for feature engineering...")
    raw_df = pd.read_csv(input_csv)
    target_col = detect_target_column(raw_df)
    electrical_cols = detect_electrical_columns(raw_df)
    fs = estimate_sampling_rate(raw_df) or 10000.0

    if "experiment_id" in raw_df.columns:
        min_exp_len = int(raw_df.groupby("experiment_id").size().min())
        if min_exp_len < window_size * 10:
            window_size = max(20, min_exp_len // 15)
            print(f"[WARN] Small experiment size detected; adjusted window_size to {window_size}")

    feat_df, feature_cols = build_features_from_dataframe(
        raw_df,
        electrical_cols=electrical_cols,
        target_col=target_col,
        window_size=window_size,
        fs=fs,
    )

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    feat_df.to_csv(output_csv, index=False)

    print("\n" + "-" * 70)
    print("FEATURE ENGINEERING SUMMARY")
    print("-" * 70)
    print(f"Window size (samples) : {window_size}")
    print(f"Sampling rate (Hz)    : {fs:.2f}")
    print(f"Engineered shape      : {feat_df.shape}")
    print(f"Input feature count   : {len(feature_cols)}")
    print(f"Target column         : {target_col}")
    print("Window class counts:")
    print(feat_df[target_col].value_counts().sort_index())
    print(f"[OK] Saved engineered features: {output_csv}")
    return feat_df, feature_cols


if __name__ == "__main__":
    try:
        run_feature_engineering()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
