"""
Data cleaning, derived power computation, verified fault labeling, validation,
and processed dataset export for the GPVS-Faults dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_loader import (  # noqa: E402
    EXPECTED_COLUMNS,
    FAULT_SCENARIO_MAP,
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    inspect_and_load_all,
)

GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_CSV = PROCESSED_DATA_DIR / "solar_pv_dataset.csv"
SUMMARY_TXT = REPORTS_DIR / "dataset_summary.txt"
CLASS_DIST_PNG = GRAPHS_DIR / "class_distribution.png"

CORE_MONITOR_SIGNALS = ["Vpv", "Ipv", "Vdc", "Iabc", "Vabc"]


def clean_experiment_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """Clean missing, infinite, and duplicate rows while enforcing time order."""
    initial_rows = len(df)
    numeric_cols = [c for c in EXPECTED_COLUMNS if c in df.columns]

    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)
    nan_rows = int(df[numeric_cols].isna().any(axis=1).sum())
    df = df.dropna(subset=numeric_cols).copy()

    dup_count = int(df.duplicated(subset=["experiment_id", "Time"]).sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=["experiment_id", "Time"]).copy()

    df = df.sort_values(["experiment_id", "Time"]).reset_index(drop=True)

    if "Vpv" in df.columns and "Ipv" in df.columns:
        df["Ppv"] = (df["Vpv"] * df["Ipv"]).astype(np.float32)

    stats = {
        "initial_rows": initial_rows,
        "nan_or_inf_rows_removed": nan_rows,
        "duplicate_rows_removed": dup_count,
        "clean_rows": len(df),
    }
    return df, stats


def detect_fault_onset_time(
    exp_df: pd.DataFrame,
    z_threshold: float = 4.0,
    window_samples: int = 200,
) -> Tuple[float, str]:
    """Estimate fault injection onset time inside F1-F7 experiments."""
    times = exp_df["Time"].to_numpy()
    t_min, t_max = float(times[0]), float(times[-1])
    duration = t_max - t_min

    available_signals = [c for c in CORE_MONITOR_SIGNALS if c in exp_df.columns]
    n_rows = len(exp_df)
    baseline_end = max(int(0.20 * n_rows), window_samples)
    search_start = max(int(0.25 * n_rows), baseline_end)

    if duration <= 0 or n_rows < window_samples * 4 or not available_signals:
        return t_min + 0.55 * duration, "midpoint_fallback"

    z_scores = []
    for col in available_signals:
        series = exp_df[col].astype(np.float64)
        base = series.iloc[:baseline_end]
        mu = float(base.mean())
        sigma = max(float(base.std()), 1e-6)
        roll_mean = series.rolling(window=window_samples, min_periods=window_samples).mean()
        z = np.abs(roll_mean - mu) / sigma
        z_scores.append(z.to_numpy())

    max_z = np.nanmax(np.vstack(z_scores), axis=0)
    candidate_indices = np.where(max_z[search_start:] >= z_threshold)[0]

    if len(candidate_indices) > 0:
        onset_idx = search_start + int(candidate_indices[0])
        return float(times[onset_idx]), "change_point_detected"

    return t_min + 0.55 * duration, "midpoint_fallback"


def apply_verified_fault_labels(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[Dict]]:
    """Assign verified fault labels separating pre-fault segments in F1-F7."""
    labeled_parts: List[pd.DataFrame] = []
    onset_logs: List[Dict] = []

    for exp_id, group in df.groupby("experiment_id", sort=True):
        group = group.sort_values("Time").reset_index(drop=True)
        scenario_code = str(group["scenario_code"].iloc[0])
        fault_name = FAULT_SCENARIO_MAP[scenario_code]

        if scenario_code == "F0":
            group["fault_code"] = "F0"
            group["fault_name"] = "Normal"
            group["is_fault"] = 0
            labeled_parts.append(group)
            onset_logs.append(
                {
                    "experiment_id": exp_id,
                    "scenario_code": scenario_code,
                    "fault_name": "Normal",
                    "method": "full_normal_baseline",
                    "onset_time_s": float(group["Time"].iloc[0]),
                    "kept_rows": len(group),
                    "excluded_prefault_rows": 0,
                }
            )
        else:
            onset_time, method = detect_fault_onset_time(group)
            active_fault = group[group["Time"] >= (onset_time + 0.05)].copy()
            if active_fault.empty:
                active_fault = group[group["Time"] >= onset_time].copy()

            excluded_rows = len(group) - len(active_fault)
            active_fault["fault_code"] = scenario_code
            active_fault["fault_name"] = fault_name
            active_fault["is_fault"] = 1
            labeled_parts.append(active_fault)

            onset_logs.append(
                {
                    "experiment_id": exp_id,
                    "scenario_code": scenario_code,
                    "fault_name": fault_name,
                    "method": method,
                    "onset_time_s": round(onset_time, 4),
                    "kept_rows": len(active_fault),
                    "excluded_prefault_rows": excluded_rows,
                }
            )

    labeled_df = pd.concat(labeled_parts, ignore_index=True)
    return labeled_df, onset_logs


def validate_dataset(df: pd.DataFrame) -> Dict:
    """Run data validation checks on the cleaned, labeled dataset."""
    numeric_cols = [c for c in EXPECTED_COLUMNS + ["Ppv"] if c in df.columns]

    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated(subset=["experiment_id", "Time"]).sum())
    inf_total = int(np.isinf(df[numeric_cols].to_numpy()).sum())
    class_counts = df["fault_name"].value_counts().to_dict()

    ranges = {}
    for col in ["Vpv", "Ipv", "Ppv", "Vdc", "Vabc", "Iabc"]:
        if col in df.columns:
            ranges[col] = {
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "mean": float(df[col].mean()),
            }

    memory_mb = float(df.memory_usage(deep=True).sum() / (1024 ** 2))
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "memory_mb": round(memory_mb, 2),
        "missing_values": missing_total,
        "duplicate_rows": dup_total,
        "infinite_values": inf_total,
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "class_distribution": class_counts,
        "electrical_ranges": ranges,
    }


def save_class_distribution_plot(df: pd.DataFrame, out_path: Path = CLASS_DIST_PNG) -> None:
    """Plot and save the verified fault class distribution bar chart."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    counts = df["fault_name"].value_counts()

    fig, ax = plt.subplots(figsize=(10, 5.5))
    bars = ax.bar(counts.index, counts.values, color="#2b6cb0", edgecolor="#1a365d")
    ax.set_title("Solar PV Dataset Class Distribution (Verified GPVS-Faults)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Operating / Fault Class")
    ax.set_ylabel("Number of Samples")
    ax.tick_params(axis="x", rotation=30)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bar in bars:
        height = bar.get_height()
        ax.annotate(
            f"{int(height):,}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved class distribution plot: {out_path}")


def write_summary_report(
    clean_stats: Dict,
    onset_logs: List[Dict],
    validation: Dict,
    out_path: Path = SUMMARY_TXT,
) -> None:
    """Write dataset validation and labeling report to outputs/reports/dataset_summary.txt."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "======================================================================",
        "SOLAR PV FAULT DETECTION - PART 2 DATASET SUMMARY REPORT",
        "======================================================================",
        "Dataset Source: GPVS-Faults (https://data.mendeley.com/datasets/n76t439f65/1)",
        "",
        "1. CLEANING STATISTICS",
        f"   - Raw rows loaded           : {clean_stats['initial_rows']:,}",
        f"   - NaN/Inf rows removed      : {clean_stats['nan_or_inf_rows_removed']:,}",
        f"   - Duplicate rows removed    : {clean_stats['duplicate_rows_removed']:,}",
        f"   - Clean rows before labeling: {clean_stats['clean_rows']:,}",
        "",
        "2. FAULT ONSET & LABELING LOG",
    ]
    for entry in onset_logs:
        lines.append(
            f"   - {entry['experiment_id']} ({entry['fault_name']}): "
            f"method={entry['method']}, onset={entry['onset_time_s']}s, "
            f"kept={entry['kept_rows']:,}, excluded_prefault={entry['excluded_prefault_rows']:,}"
        )

    lines.extend([
        "",
        "3. FINAL PROCESSED DATASET VALIDATION",
        f"   - Final shape      : ({validation['rows']:,}, {validation['columns']})",
        f"   - In-memory size   : {validation['memory_mb']} MB",
        f"   - Missing values   : {validation['missing_values']}",
        f"   - Duplicate rows   : {validation['duplicate_rows']}",
        f"   - Infinite values  : {validation['infinite_values']}",
        "",
        "4. CLASS DISTRIBUTION (FINAL PROCESSED DATASET)",
    ])
    for cls_name, cnt in validation["class_distribution"].items():
        lines.append(f"   - {cls_name:<28}: {cnt:,}")

    lines.append("")
    lines.append("5. ELECTRICAL PARAMETER RANGES")
    for param, rng in validation["electrical_ranges"].items():
        lines.append(
            f"   - {param:<5}: min={rng['min']:.4f}, max={rng['max']:.4f}, mean={rng['mean']:.4f}"
        )

    lines.append("")
    lines.append("6. COLUMN DATA TYPES")
    for col, dtype in validation["dtypes"].items():
        lines.append(f"   - {col:<16}: {dtype}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved dataset summary report: {out_path}")


def run_preprocessing() -> pd.DataFrame:
    """Execute full Part 2 cleaning, labeling, validation, and output saving."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df, _ = inspect_and_load_all(RAW_DATA_DIR)
    clean_df, clean_stats = clean_experiment_dataframe(raw_df)
    labeled_df, onset_logs = apply_verified_fault_labels(clean_df)
    validation = validate_dataset(labeled_df)

    print("\n" + "-" * 70)
    print("FINAL VALIDATION CHECKS")
    print("-" * 70)
    print(f"Final shape: ({validation['rows']:,}, {validation['columns']})")
    print(f"Missing values: {validation['missing_values']} | Duplicates: {validation['duplicate_rows']} | Inf: {validation['infinite_values']}")
    print("Class distribution:")
    for k, v in validation["class_distribution"].items():
        print(f"  {k:<28}: {v:,}")

    labeled_df.to_csv(OUTPUT_CSV, index=False)
    print(f"[OK] Saved processed dataset: {OUTPUT_CSV}")

    save_class_distribution_plot(labeled_df, CLASS_DIST_PNG)
    write_summary_report(clean_stats, onset_logs, validation, SUMMARY_TXT)
    return labeled_df


if __name__ == "__main__":
    try:
        run_preprocessing()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
