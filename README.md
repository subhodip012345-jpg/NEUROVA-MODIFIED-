# Neurova — Planetary Collision Predictor

Interactive machine-learning and analytical physics web application that predicts the outcome of two-body planetary collisions from six encounter parameters: target mass, projectile/target mass ratio, target density, projectile density, impact velocity, and impact angle.

- **4-Class Regime Classifier:** `Perfect Merger`, `Partial Erosion`, `Catastrophic Disruption`, `Hit-and-Run` (Hierarchical Regime-Conditional `HGB + MLP` with physical L1 reconciliation)
- **Remnant Mass Regressor:** Predicts the largest-remnant mass fraction (`M_lr / M_tot`) with calibrated split-conformal `[P10, P90]` uncertainty intervals
- **Interactive Web Workspace:** Real-time Keplerian hyperbolic approach & outcome canvas, live ML decision-boundary phase-space map, and interactive model evaluation diagnostics

---

## Quick Start: Run Locally (`localhost`)

Pre-trained model artifacts (`models/collision_model.joblib`), evaluation metrics (`models/metrics.json`), and the 40,000-row dataset (`data/collisions.csv`) are included in this repository—**no data generation or retraining is required** to host the website locally.

### Prerequisites

- **Python 3.13** (recommended to match the `scikit-learn==1.9.1` model bundle)
- **Git**

### 1. Clone the Repository

```bash
git clone https://github.com/rajdeepbhattacharyya25-pixel/neurova.git
cd neurova
```

### 2. Create & Activate a Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script execution, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use `.venv\Scripts\python.exe` directly.)*

**Windows (Command Prompt / CMD):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Start the Local Server

```bash
python app.py
```

Open **`http://127.0.0.1:5000`** in your browser.

#### Server CLI Options

| Command | Behavior |
| :--- | :--- |
| `python app.py` | Starts Waitress WSGI on `http://127.0.0.1:5000` (auto-picks the next open port if `5000` is busy) |
| `python app.py --dev` | Starts Flask development server with auto-reload and debugger |
| `python app.py --port 8080` | Binds strictly to port `8080` |
| `python app.py --host 0.0.0.0 --port 5000` | Exposes the server on your local network |

### Running Inside VS Code

1. Open the cloned folder in VS Code (`File > Open Folder`).
2. Install recommended extensions from `.vscode/extensions.json` (`Python`, `Pylance`, `Python Debugger`, `REST Client`).
3. Press `Ctrl+Shift+P` -> **Python: Select Interpreter** -> choose `.venv`.
4. Press `F5` and pick **`Run web app (Waitress WSGI)`** or **`Run web app (Flask Dev)`** (defined in `.vscode/launch.json`).

---

## Deploy to Vercel

This repository is pre-configured for zero-config Python/Flask deployment on **Vercel**:

- [`.python-version`](.python-version) pins Python `3.13` to match the serialized `scikit-learn==1.9.1` model bundle.
- [`app.py`](app.py) exposes the WSGI `app` instance at the repository root and configures `static_folder` to `public/static` (`static_url_path="/static"`).
- [`public/static/`](public/static) lets Vercel's CDN serve CSS and JS directly at `/static/*` without cold-starting the Python function.
- [`vercel.json`](vercel.json) sets `maxDuration: 30` and excludes offline training/test assets (`data/`, `tests/`, `docs/`, `static/plots/`, training scripts) from the serverless function bundle, while [`requirements.txt`](requirements.txt) keeps runtime dependencies lean.

### Option A — Deploy via Vercel Dashboard (GitHub)
1. Push or connect `https://github.com/rajdeepbhattacharyya25-pixel/neurova` in the Vercel dashboard (**Add New Project**).
2. Leave Framework Preset as **Flask** / default (no custom build or output overrides needed).
3. Click **Deploy**.

### Option B — Deploy via Vercel CLI
```bash
npm i -g vercel
vercel dev      # local Vercel serverless simulation at http://localhost:3000
vercel --prod   # deploy to production
```

---

## API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Main Planetary Collision Simulator web application |
| `GET /api/health` | Service status, active model name, and training timestamp |
| `GET /api/limits` | Accepted parameter bounds for the six physical inputs |
| `GET /api/metrics` | Held-out evaluation scores, feature importances, and scatter vectors |
| `POST /api/predict` | JSON prediction (`prediction`, class probabilities, remnant `[P10, P50, P90]`, derived physics, warnings) |
| `POST /api/phase_space` | Computes a `44 × 32` regime decision grid over `(b, v/v_esc)` |

Sample requests are ready to execute in [`api_tests.http`](api_tests.http) with the VS Code REST Client extension.

---

## Project Structure

```text
neurova/
├── app.py                     # Flask app, JSON API, and Waitress launcher
├── vercel.json                # Vercel Python function config & bundle exclusions
├── .python-version            # Python 3.13 pin for local tooling & Vercel
├── requirements.txt           # Lean web runtime dependencies
├── requirements-dev.txt       # Optional dev/test/retraining dependencies (pytest, matplotlib)
├── templates/
│   └── index.html             # Single-page simulator UI & attribution footer
├── public/
│   └── static/
│       ├── style.css          # Stylesheet (served via CDN on Vercel / Flask locally)
│       └── app.js             # Simulator canvas, phase-space plot, evaluation charts & tabs
├── models/
│   ├── collision_model.joblib # Pre-trained hierarchical classifier & conformal regressors
│   └── metrics.json           # Held-out test metrics & diagnostic vectors
├── data/
│   └── collisions.csv         # 40,000 synthetic planetary collision encounters
├── src/
│   ├── physics.py             # Analytical collision scaling laws & regime reference
│   ├── features.py            # Feature engineering & hierarchical model wrappers
│   ├── data_generator.py      # Synthetic dataset builder
│   ├── train.py               # Model comparison, calibration, evaluation & plot training script
│   ├── retheme_plots.py       # Offline plot regeneration script
│   └── audit_compare.py       # Before/after physics & ML audit harness
├── static/plots/              # Offline evaluation PNG figures
├── tests/                     # Automated pytest suite
├── docs/                      # ML & physics audit report
├── api_tests.http             # REST Client sample requests
└── LICENSE                    # MIT License
```

---

## Development: Testing & Retraining (Optional)

If you are opening a pull request that modifies model code, physics, or the web API, install dev dependencies and run the full test suite before pushing:

```bash
pip install -r requirements-dev.txt
pytest -v
node --check public/static/app.js
```

To regenerate the dataset or retrain the models from scratch:

```bash
python src/data_generator.py --n 40000
python src/train.py           # full training (~3-5 min); add --quick for a fast run
```

### Customizing Team & Copyright Attribution

Footer metadata (`team_name`, `team_members`, `copyright_year`, `copyright_holder`, `license_name`, `repo_url`) is configured centrally in `PROJECT_META` inside [`app.py`](app.py) and mirrored in [`LICENSE`](LICENSE).

---

## Scientific Basis & Limitations

- **Scaling Laws:** Built on simplified planetary collision scaling laws from **Leinhardt & Stewart (2012)** (*Astrophysical Journal*, 745, 79) and **Genda, Kokubo & Ida (2012)** (*Astrophysical Journal*, 744, 137).
- **Scope:** No public labelled catalogue of real planetary collisions exists, so the training data (`data/collisions.csv`) is synthetically generated with stochastic uncertainty around regime boundaries. Neurova is an educational and exploratory instrument rather than a substitute for 3D smoothed-particle hydrodynamics (SPH) simulations.

## License

Released under the **MIT License** — see [`LICENSE`](LICENSE) for details.
