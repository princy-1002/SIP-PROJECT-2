"""
Data acquisition, discovery, and loading utilities for the GPVS-Faults dataset.
Supports CSV (preferred) and MATLAB (.mat) files, automatic ZIP extraction,
schema verification, and Mendeley Data API download with manual fallback.
"""

from __future__ import annotations

import argparse
import re
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.io import loadmat

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"

MENDELEY_DATASET_ID = "n76t439f65"
MENDELEY_DATASET_URL = "https://data.mendeley.com/datasets/n76t439f65/1"
MENDELEY_API_CANDIDATES = [
    f"https://data.mendeley.com/public-api/datasets/{MENDELEY_DATASET_ID}?version=1",
    f"https://api.data.mendeley.com/public-api/datasets/{MENDELEY_DATASET_ID}",
]

EXPECTED_COLUMNS = [
    "Time",
    "Ipv",
    "Vpv",
    "Vdc",
    "ia",
    "ib",
    "ic",
    "va",
    "vb",
    "vc",
    "Iabc",
    "If",
    "Vabc",
    "Vf",
]
CANONICAL_COL_MAP = {col.lower(): col for col in EXPECTED_COLUMNS}

FAULT_SCENARIO_MAP: Dict[str, str] = {
    "F0": "Normal",
    "F1": "Inverter_IGBT_Fault",
    "F2": "Feedback_Sensor_Fault",
    "F3": "Grid_Anomaly",
    "F4": "Array_Partial_Shading",
    "F5": "Array_Open_Circuit",
    "F6": "Controller_Gain_Fault",
    "F7": "Controller_TimeConst_Fault",
}

OPERATION_MODE_MAP: Dict[str, str] = {
    "L": "IPPT",
    "M": "MPPT",
}

EXPERIMENT_PATTERN = re.compile(r"^(F[0-7])([LM])$", re.IGNORECASE)


def print_manual_download_instructions(raw_dir: Path = RAW_DATA_DIR) -> None:
    """Print clear manual download instructions for GPVS-Faults."""
    print("\n" + "=" * 70)
    print("MANUAL DOWNLOAD INSTRUCTIONS (GPVS-Faults)")
    print("=" * 70)
    print(f"1. Open: {MENDELEY_DATASET_URL}")
    print("2. Click 'Download All' (or download all F0L..F7M CSV files).")
    print(f"3. Save the downloaded .zip or extracted .csv/.mat files into:\n   {raw_dir}")
    print("4. Re-run: python src/data_loader.py")
    print("=" * 70 + "\n")


def download_gpvs_faults(raw_dir: Path = RAW_DATA_DIR, timeout: int = 30) -> bool:
    """
    Attempt to download GPVS-Faults files from Mendeley Data public API.
    Returns True if at least one dataset file was downloaded, else False.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "Mozilla/5.0 (PV-Fault-Detection-Project)"}

    for api_url in MENDELEY_API_CANDIDATES:
        try:
            print(f"[INFO] Checking Mendeley API: {api_url}")
            resp = requests.get(api_url, headers=headers, timeout=timeout)
            if resp.status_code != 200:
                print(f"[WARN] API returned HTTP {resp.status_code}")
                continue

            payload = resp.json()
            files = payload.get("files", [])
            if not files:
                print("[WARN] API response contained no file list.")
                continue

            downloaded = 0
            for item in files:
                filename = item.get("filename") or item.get("name") or ""
                if not filename:
                    continue

                lower_name = filename.lower()
                if not (lower_name.endswith(".csv") or lower_name.endswith(".zip") or lower_name.endswith(".txt")):
                    continue

                content_details = item.get("content_details") or {}
                file_url = (
                    content_details.get("download_url")
                    or item.get("download_url")
                    or item.get("file_url")
                )
                if not file_url:
                    continue

                target_path = raw_dir / Path(filename).name
                if target_path.exists() and target_path.stat().st_size > 0:
                    print(f"[SKIP] Already exists: {target_path.name}")
                    downloaded += 1
                    continue

                print(f"[INFO] Downloading {target_path.name}...")
                with requests.get(file_url, headers=headers, stream=True, timeout=60) as dl:
                    dl.raise_for_status()
                    with open(target_path, "wb") as fh:
                        for chunk in dl.iter_content(chunk_size=1024 * 64):
                            if chunk:
                                fh.write(chunk)
                downloaded += 1

            if downloaded > 0:
                print(f"[OK] Downloaded/verified {downloaded} file(s) in {raw_dir}")
                return True

        except requests.RequestException as exc:
            print(f"[WARN] Network/API error: {exc}")
        except ValueError as exc:
            print(f"[WARN] Unexpected JSON response: {exc}")

    print("[WARN] Automatic download could not retrieve files from Mendeley API.")
    print_manual_download_instructions(raw_dir)
    return False


def extract_zip_archives(raw_dir: Path = RAW_DATA_DIR) -> None:
    """Extract any .zip archives placed inside data/raw/ if not already extracted."""
    for zip_path in sorted(raw_dir.glob("*.zip")):
        extract_marker = raw_dir / f".extracted_{zip_path.stem}"
        if extract_marker.exists():
            continue
        print(f"[INFO] Extracting archive: {zip_path.name}")
        try:
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(raw_dir)
            extract_marker.write_text("extracted", encoding="utf-8")
            print(f"[OK] Extracted {zip_path.name}")
        except zipfile.BadZipFile as exc:
            print(f"[ERROR] Corrupted zip archive {zip_path.name}: {exc}")


def discover_experiment_files(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, Path]:
    """
    Recursively discover GPVS-Faults experiment files (F0L..F7M).
    Prefers .csv over .mat when both exist for the same experiment ID.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory does not exist: {raw_dir}. "
            "Create it and place the GPVS-Faults files inside."
        )

    extract_zip_archives(raw_dir)

    csv_matches: Dict[str, Path] = {}
    mat_matches: Dict[str, Path] = {}

    for path in sorted(raw_dir.rglob("*")):
        if not path.is_file():
            continue
        match = EXPERIMENT_PATTERN.match(path.stem.strip())
        if not match:
            continue
        exp_id = f"{match.group(1).upper()}{match.group(2).upper()}"
        suffix = path.suffix.lower()
        if suffix == ".csv":
            csv_matches[exp_id] = path
        elif suffix == ".mat":
            mat_matches[exp_id] = path

    selected: Dict[str, Path] = {}
    all_ids = sorted(set(csv_matches.keys()) | set(mat_matches.keys()))
    for exp_id in all_ids:
        if exp_id in csv_matches:
            selected[exp_id] = csv_matches[exp_id]
        else:
            selected[exp_id] = mat_matches[exp_id]

    if not selected:
        print_manual_download_instructions(raw_dir)
        raise FileNotFoundError(
            f"No GPVS-Faults files matching F0L..F7M (.csv or .mat) were found in {raw_dir}."
        )

    print(f"[OK] Discovered {len(selected)} experiment file(s):")
    for exp_id, fpath in selected.items():
        print(f"     - {exp_id}: {fpath.relative_to(raw_dir)} ({fpath.suffix})")

    return selected


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Clean whitespace and standardize known GPVS-Faults column names safely."""
    renamed = {}
    for col in df.columns:
        clean_col = str(col).strip()
        canonical = CANONICAL_COL_MAP.get(clean_col.lower(), clean_col)
        renamed[col] = canonical
    return df.rename(columns=renamed)


def load_csv_file(file_path: Path) -> pd.DataFrame:
    """Load a GPVS-Faults CSV file with separator fallback."""
    df = pd.read_csv(file_path)
    if df.shape[1] == 1:
        for sep in [";", "\t", r"\s+"]:
            df_alt = pd.read_csv(file_path, sep=sep, engine="python")
            if df_alt.shape[1] > 1:
                df = df_alt
                break
    return standardize_columns(df)


def load_mat_file(file_path: Path) -> pd.DataFrame:
    """Load a GPVS-Faults MATLAB .mat file into a DataFrame."""
    mat_data = loadmat(file_path, squeeze_me=True, struct_as_record=False)
    data_keys = [k for k in mat_data.keys() if not k.startswith("__")]
    if not data_keys:
        raise ValueError(f"No data variables found inside MATLAB file: {file_path}")

    matching_cols = [k for k in data_keys if k.lower() in CANONICAL_COL_MAP]
    if len(matching_cols) >= 3:
        col_dict = {
            CANONICAL_COL_MAP[k.lower()]: np.asarray(mat_data[k]).ravel()
            for k in matching_cols
        }
        return pd.DataFrame(col_dict)

    for key in data_keys:
        arr = np.asarray(mat_data[key])
        if arr.ndim == 2 and arr.shape[1] == len(EXPECTED_COLUMNS):
            return pd.DataFrame(arr, columns=EXPECTED_COLUMNS)
        if arr.ndim == 2 and arr.shape[0] == len(EXPECTED_COLUMNS):
            return pd.DataFrame(arr.T, columns=EXPECTED_COLUMNS)

    raise ValueError(
        f"Unsupported .mat structure in {file_path.name}. Keys found: {data_keys}. "
        "Please place the corresponding .csv file in data/raw/."
    )


def load_single_experiment(exp_id: str, file_path: Path) -> pd.DataFrame:
    """Load one experiment file, attach metadata columns, and verify schema."""
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = load_csv_file(file_path)
    elif suffix == ".mat":
        df = load_mat_file(file_path)
    else:
        raise ValueError(f"Unsupported file format: {file_path}")

    match = EXPERIMENT_PATTERN.match(exp_id)
    if not match:
        raise ValueError(f"Invalid experiment ID: {exp_id}")

    scenario_code = match.group(1).upper()
    mode_code = match.group(2).upper()

    df["experiment_id"] = exp_id
    df["scenario_code"] = scenario_code
    df["operation_mode"] = OPERATION_MODE_MAP[mode_code]
    df["source_file"] = file_path.name
    return df


def inspect_and_load_all(raw_dir: Path = RAW_DATA_DIR) -> Tuple[pd.DataFrame, List[Dict]]:
    """
    Load all compatible GPVS-Faults experiment files, check column compatibility
    and missing values, print summary diagnostics, and return combined raw DataFrame.
    """
    files = discover_experiment_files(raw_dir)

    frames: List[pd.DataFrame] = []
    file_reports: List[Dict] = []
    reference_signal_cols: Optional[List[str]] = None

    for exp_id, fpath in files.items():
        df = load_single_experiment(exp_id, fpath)
        signal_cols = [
            c for c in df.columns
            if c not in {"experiment_id", "scenario_code", "operation_mode", "source_file"}
        ]

        if reference_signal_cols is None:
            reference_signal_cols = signal_cols
        elif set(signal_cols) != set(reference_signal_cols):
            missing_cols = set(reference_signal_cols) - set(signal_cols)
            extra_cols = set(signal_cols) - set(reference_signal_cols)
            raise ValueError(
                f"Incompatible column structure in {fpath.name}. "
                f"Missing: {missing_cols}, Extra: {extra_cols}"
            )

        for col in signal_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

        missing_count = int(df[signal_cols].isna().sum().sum())
        file_reports.append(
            {
                "experiment_id": exp_id,
                "file": fpath.name,
                "rows": len(df),
                "columns": len(df.columns),
                "missing_values": missing_count,
                "time_min": float(df["Time"].min()) if "Time" in df.columns else None,
                "time_max": float(df["Time"].max()) if "Time" in df.columns else None,
            }
        )
        frames.append(df)

    combined_df = pd.concat(frames, ignore_index=True)

    print("\n" + "-" * 70)
    print("DATASET INSPECTION SUMMARY")
    print("-" * 70)
    print(f"Combined raw shape: {combined_df.shape}")
    print(f"Signal columns verified: {reference_signal_cols}")
    print("\nColumn Info:")
    combined_df.info()
    print("\nFirst 5 Rows:")
    print(combined_df.head())
    print("\nMissing values per column:")
    print(combined_df.isna().sum())
    print("\nTarget scenario distribution (raw files):")
    print(combined_df["scenario_code"].value_counts().sort_index())

    return combined_df, file_reports


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="GPVS-Faults Dataset Loader")
    parser.add_argument(
        "--download",
        action="store_true",
        help="Attempt automatic download from Mendeley Data into data/raw/",
    )
    args = parser.parse_args()

    try:
        if args.download:
            download_gpvs_faults(RAW_DATA_DIR)
        inspect_and_load_all(RAW_DATA_DIR)
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
