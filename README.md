# Machine Learning-Based Solar Photovoltaic Fault Detection and Classification Using Electrical Signal Analysis

## Architecture & Deployment

Because **Streamlit** (`app.py`) requires a persistent stateful WebSocket server and scientific ML libraries (`pandas`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`) that exceed Vercel's serverless function model, this project uses a clean **hybrid deployment architecture**:

- **Vercel Frontend & Python API Gateway (`vercel.json`, `public/index.html`, `api/index.py`)**:
  - Serves the white & navy-blue web portal and zero-dependency Python serverless routes (`/api/health`, `/api/config`, `/api/info`).
  - Uses `.vercelignore` so Vercel does not attempt to bundle the Streamlit CLI entrypoint (`app.py`) or heavy ML libraries.
  - Connects seamlessly to your deployed Streamlit backend via the `STREAMLIT_APP_URL` environment variable (or directly from the UI).
- **Streamlit ML Backend (`app.py`, `src/`, `render.yaml`, `Procfile`, `.streamlit/config.toml`)**:
  - Runs the full interactive Streamlit dashboard on **Streamlit Community Cloud**, **Render**, or **localhost**.

---

## Local Setup & Pipeline Execution

1. **Install dependencies**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **Part 2 – Dataset Acquisition & Preprocessing**
   Place GPVS-Faults `.csv`/`.mat` files (`F0L`..`F7M`) inside `data/raw/` (or run `--download`), then run:
   ```bash
   python src/data_loader.py --download
   python src/preprocessing.py
   ```

3. **Part 3 – Signal Analysis, Feature Engineering & Model Training**
   ```bash
   python src/signal_analysis.py
   python src/feature_engineering.py
   python src/model_training.py
   ```

4. **Part 4 – Launch Streamlit Dashboard Locally**
   ```bash
   streamlit run app.py
   ```

---

## Cloud Deployment Steps

### Step 1: Deploy the Streamlit Backend (Streamlit Community Cloud or Render)
- **Streamlit Community Cloud:**
  1. Go to https://share.streamlit.io and click **New app**.
  2. Select repository `princy-1002/SIP-PROJECT-2`, branch `main`, and main file path `app.py`.
  3. Deploy and copy your live `https://<app-name>.streamlit.app` URL.
- **Render (alternative):**
  1. Create a **Blueprint** or **Web Service** from `princy-1002/SIP-PROJECT-2` using `render.yaml` / `Procfile`.

### Step 2: Deploy Frontend Gateway on Vercel
1. Import `princy-1002/SIP-PROJECT-2` into Vercel (leave Framework Preset as **Other**).
2. *(Optional)* In **Project Settings -> Environment Variables**, set `STREAMLIT_APP_URL` to your deployed Streamlit URL.
3. Deploy (or trigger **Redeploy without existing build cache**).
