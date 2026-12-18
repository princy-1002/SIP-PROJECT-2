# Machine Learning-Based Solar Photovoltaic Fault Detection and Classification Using Electrical Signal Analysis

## Pipeline Overview
1. Place GPVS-Faults CSV/MAT files (`F0L`..`F7M`) into `data/raw/` (or run `python src/data_loader.py --download`).
2. Run Part 2 preprocessing: `python src/preprocessing.py`
3. Run Part 3 analysis, feature engineering, and training:
   - `python src/signal_analysis.py`
   - `python src/feature_engineering.py`
   - `python src/model_training.py`
4. Launch Part 4 Streamlit dashboard:
   - `streamlit run app.py`
