"""
Part 3 - Task 2: Electrical Signal Analysis.
Inspects data/processed/solar_pv_dataset.csv dynamically, computes statistical
and RMS electrical metrics per class, runs SciPy spectral checks, and saves
4 diagnostic graphs to outputs/graphs/ plus a summary report to outputs/reports/.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.signal import welch
from scipy.stats import kurtosis, skew

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PROCESSED_CSV = PROJECT_ROOT / "data" / "processed" / "solar_pv_dataset.csv"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
SUMMARY_REPORT = REPORTS_DIR / "signal_analysis_summary.txt"

NON_FEATURE_COLUMNS = {
    "experiment_id",
    "scenario_code",
    "operation_mode",
    "source_file",
    "Time",
    "time",
    "fault_code",
    "fault_name",
    "fault_label",
    "is_fault",
    "label",
    "target",
    "class",
}
TARGET_CANDIDATES = ["fault_name", "fault_label", "label", "target", "class", "fault_code"]


def detect_target_column(df: pd.DataFrame) -> str:
    """Identify the verified target fault-class column without assuming its name."""
    for col in TARGET_CANDIDATES:
        if col in df.columns:
            return col
    raise ValueError(
        f"Could not find a target fault column among {TARGET_CANDIDATES}. "
        f"Available columns: {list(df.columns)}"
    )


def detect_electrical_columns(df: pd.DataFrame) -> List[str]:
    """Identify numerical electrical measurement columns dynamically."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in numeric_cols if c not in NON_FEATURE_COLUMNS]


def pick_channel(available: List[str], preferred: List[str], keyword: str) -> Optional[str]:
    """Pick a preferred column if present, or fall back to keyword match."""
    for cand in preferred:
        if cand in available:
            return cand
    for col in available:
        if keyword.lower() in col.lower():
            return col
    return None


def estimate_sampling_rate(df: pd.DataFrame) -> Optional[float]:
    """Estimate sampling frequency (Hz) from Time column if present."""
    time_col = "Time" if "Time" in df.columns else ("time" if "time" in df.columns else None)
    if time_col is None:
        return None
    if "experiment_id" in df.columns:
        diffs = df.groupby("experiment_id")[time_col].diff().dropna()
    else:
        diffs = df[time_col].diff().dropna()
    pos_diffs = diffs[diffs > 0]
    if pos_diffs.empty:
        return None
    return float(1.0 / pos_diffs.median())


def compute_class_signal_stats(
    df: pd.DataFrame,
    target_col: str,
    electrical_cols: List[str],
    fs: Optional[float],
) -> pd.DataFrame:
    """Compute mean, std, min, max, RMS, peak-to-peak, skew, kurtosis per class."""
    records: List[Dict] = []
    for cls_name, grp in df.groupby(target_col, sort=True):
        for col in electrical_cols:
            vals = grp[col].dropna().to_numpy(dtype=np.float64)
            if len(vals) == 0:
                continue
            dom_freq = np.nan
            if fs is not None and len(vals) >= 128:
                seg = vals[: min(len(vals), 16384)]
                seg = seg - np.mean(seg)
                nperseg = min(2048, len(seg))
                if nperseg >= 64:
                    freqs, psd = welch(seg, fs=fs, nperseg=nperseg)
                    dom_freq = float(freqs[int(np.argmax(psd))])

            records.append(
                {
                    "fault_class": cls_name,
                    "parameter": col,
                    "count": int(len(vals)),
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals)),
                    "min": float(np.min(vals)),
                    "max": float(np.max(vals)),
                    "rms": float(np.sqrt(np.mean(vals ** 2))),
                    "ptp": float(np.ptp(vals)),
                    "skew": float(skew(vals)) if np.std(vals) > 1e-12 else 0.0,
                    "kurtosis": float(kurtosis(vals)) if np.std(vals) > 1e-12 else 0.0,
                    "dominant_freq_hz": dom_freq,
                }
            )
    return pd.DataFrame(records)


def _select_plot_classes(df: pd.DataFrame, target_col: str, max_classes: int = 5) -> List[str]:
    """Select Normal plus representative fault classes for readable time-series plots."""
    classes = sorted(df[target_col].astype(str).unique().tolist())
    selected: List[str] = []
    for c in classes:
        if "normal" in c.lower() or c == "F0":
            selected.append(c)
            break
    for c in classes:
        if c not in selected:
            selected.append(c)
        if len(selected) >= max_classes:
            break
    return selected


def _get_representative_segment(
    df: pd.DataFrame, target_col: str, cls_name: str, max_points: int = 4000
) -> pd.DataFrame:
    """Extract one contiguous recording slice (preferring MPPT) for clean plotting."""
    sub = df[df[target_col].astype(str) == cls_name]
    if "operation_mode" in sub.columns:
        mppt = sub[sub["operation_mode"] == "MPPT"]
        if not mppt.empty:
            sub = mppt
    if "experiment_id" in sub.columns:
        first_exp = sub["experiment_id"].iloc[0]
        sub = sub[sub["experiment_id"] == first_exp]
    return sub.iloc[:max_points].copy()


def plot_signal_traces(
    df: pd.DataFrame,
    target_col: str,
    channels: List[str],
    title: str,
    ylabel_map: Dict[str, str],
    out_path: Path,
) -> None:
    """Generate multi-panel time-series signal plot across classes."""
    if not channels:
        print(f"[WARN] Skipping {out_path.name}: no matching channels found.")
        return

    selected_classes = _select_plot_classes(df, target_col)
    fig, axes = plt.subplots(len(channels), 1, figsize=(12, 3.8 * len(channels)), sharex=False)
    if len(channels) == 1:
        axes = [axes]

    time_col = "Time" if "Time" in df.columns else ("time" if "time" in df.columns else None)

    for ax, ch in zip(axes, channels):
        for cls_name in selected_classes:
            seg = _get_representative_segment(df, target_col, cls_name)
            if seg.empty or ch not in seg.columns:
                continue
            x_vals = (
                seg[time_col].to_numpy() - seg[time_col].iloc[0]
                if time_col
                else np.arange(len(seg))
            )
            ax.plot(x_vals, seg[ch].to_numpy(), linewidth=1.1, alpha=0.9, label=cls_name)
        ax.set_title(f"{ch} Signal Across Operating Conditions", fontweight="bold")
        ax.set_xlabel("Relative Time (s)" if time_col else "Sample Index")
        ax.set_ylabel(ylabel_map.get(ch, ch))
        ax.grid(True, linestyle="--", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, ncol=2)

    plt.suptitle(title, fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_parameter_comparison(
    stats_df: pd.DataFrame,
    channels: List[str],
    out_path: Path,
) -> None:
    """Compare RMS and standard deviation across fault classes."""
    chosen = [c for c in channels if c in stats_df["parameter"].unique()]
    if not chosen:
        return

    sub = stats_df[stats_df["parameter"].isin(chosen)]
    fig, axes = plt.subplots(1, len(chosen), figsize=(5.2 * len(chosen), 5.2))
    if len(chosen) == 1:
        axes = [axes]

    for ax, param in zip(axes, chosen):
        p_df = sub[sub["parameter"] == param].sort_values("fault_class")
        x = np.arange(len(p_df))
        ax.bar(x, p_df["rms"], yerr=p_df["std"], capsize=3, color="#2b6cb0", alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(p_df["fault_class"], rotation=35, ha="right", fontsize=8)
        ax.set_title(f"{param}: RMS +/- Std Dev", fontweight="bold")
        ax.set_ylabel(param)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Electrical Parameter Comparison Across Fault Classes", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def plot_signal_distribution(
    df: pd.DataFrame,
    target_col: str,
    channels: List[str],
    out_path: Path,
) -> None:
    """Plot statistical distributions for key electrical signals."""
    chosen = [c for c in channels if c in df.columns]
    if not chosen:
        return

    sampled_parts = []
    for _, grp in df.groupby(target_col):
        n_take = min(len(grp), 8000)
        sampled_parts.append(grp.sample(n=n_take, random_state=42))
    sample_df = pd.concat(sampled_parts, ignore_index=True)

    fig, axes = plt.subplots(1, len(chosen), figsize=(5.5 * len(chosen), 4.8))
    if len(chosen) == 1:
        axes = [axes]

    for ax, ch in zip(axes, chosen):
        sns.boxplot(data=sample_df, x=target_col, y=ch, ax=ax, showfliers=False)
        ax.set_title(f"{ch} Distribution by Class", fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=35)
        ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.suptitle("Electrical Signal Distributions (Outliers Hidden for Clarity)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved {out_path}")


def run_signal_analysis(csv_path: Path = PROCESSED_CSV) -> pd.DataFrame:
    """Inspect dataset, perform electrical signal analysis, and export graphs/report."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {csv_path}. Run Part 2 preprocessing first."
        )

    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Loading {csv_path}...")
    df = pd.read_csv(csv_path)
    target_col = detect_target_column(df)
    df = df.dropna(subset=[target_col]).copy()

    electrical_cols = detect_electrical_columns(df)
    if not electrical_cols:
        raise ValueError("No numerical electrical measurement columns detected.")

    fs = estimate_sampling_rate(df)

    print("\n" + "-" * 70)
    print("DATASET INSPECTION (PART 3 - TASK 1 & 2)")
    print("-" * 70)
    print(f"Shape               : {df.shape}")
    print(f"Target column       : {target_col}")
    print(f"Target classes ({df[target_col].nunique()}): {sorted(df[target_col].unique().tolist())}")
    print(f"Electrical columns  : {electrical_cols}")
    print(f"Estimated fs        : {f'{fs:.2f} Hz' if fs else 'N/A'}")

    stats_df = compute_class_signal_stats(df, target_col, electrical_cols, fs)

    v_channels = [c for c in ["Vpv", "Vdc", "Vabc"] if c in electrical_cols]
    if not v_channels:
        v_guess = pick_channel(electrical_cols, [], "v")
        if v_guess:
            v_channels = [v_guess]

    i_channels = [c for c in ["Ipv", "Iabc"] if c in electrical_cols]
    if not i_channels:
        i_guess = pick_channel(electrical_cols, [], "i")
        if i_guess:
            i_channels = [i_guess]

    p_channel = pick_channel(electrical_cols, ["Ppv"], "p")
    compare_channels = []
    if v_channels:
        compare_channels.append(v_channels[0])
    if i_channels:
        compare_channels.append(i_channels[0])
    if p_channel:
        compare_channels.append(p_channel)

    ylabel_map = {
        "Vpv": "Voltage (V)",
        "Vdc": "DC-Link Voltage (V)",
        "Vabc": "AC Magnitude (V)",
        "Ipv": "Current (A)",
        "Iabc": "AC Current Mag (A)",
        "Ppv": "Power (W)",
    }

    plot_signal_traces(
        df, target_col, v_channels,
        "Solar PV Voltage Signal Analysis", ylabel_map,
        GRAPHS_DIR / "voltage_signal_plot.png",
    )
    plot_signal_traces(
        df, target_col, i_channels,
        "Solar PV Current Signal Analysis", ylabel_map,
        GRAPHS_DIR / "current_signal_plot.png",
    )
    plot_parameter_comparison(
        stats_df, compare_channels,
        GRAPHS_DIR / "electrical_parameter_comparison.png",
    )
    plot_signal_distribution(
        df, target_col, compare_channels,
        GRAPHS_DIR / "signal_distribution.png",
    )

    lines = [
        "======================================================================",
        "SOLAR PV ELECTRICAL SIGNAL ANALYSIS SUMMARY (PART 3)",
        "======================================================================",
        f"Dataset path        : {csv_path}",
        f"Dataset shape       : {df.shape}",
        f"Target column       : {target_col}",
        f"Electrical channels : {', '.join(electrical_cols)}",
        f"Estimated fs (Hz)   : {f'{fs:.2f}' if fs else 'N/A'}",
        "",
        "PER-CLASS SUMMARY (PRIMARY CHANNELS)",
    ]
    focus_stats = stats_df[stats_df["parameter"].isin(compare_channels)]
    lines.append(focus_stats.to_string(index=False))

    SUMMARY_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved signal analysis summary: {SUMMARY_REPORT}")
    return stats_df


if __name__ == "__main__":
    try:
        run_signal_analysis()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
