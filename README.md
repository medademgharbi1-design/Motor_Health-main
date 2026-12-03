# Motor Health — fault diagnosis of an electric motor from sensor data

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-REST%20API-009688?logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-61DAFB?logo=react&logoColor=black)
![Tests](https://img.shields.io/badge/tests-31%20Python%20%2B%2033%20frontend-brightgreen)

Motor Health diagnoses the condition of a 12 V DC gear motor from a single sensor reading
(current, speed, temperature, vibration). It has three parts:

- a **machine-learning pipeline** trained only on the sensor measurements (`mesures_capteurs.csv`), built to avoid leakage and overfitting;
- a **FastAPI backend** that serves predictions with explanations and warnings, plus a maintenance assistant (RAG);
- a **React frontend** (generated with [Lovable](https://lovable.dev)) connected to the backend.

| Class (`id_essai`) | Meaning | Main sensor signature |
|---|---|---|
| `sain` | healthy | reference: ≈ 0.046 A, ≈ 126 RPM, ≈ 0.025 g RMS, ≈ 25 °C |
| `usure_roulements` | bearing wear | vibration × 1.8, current × 1.9, speed − 4 % |
| `surchauffe` | overheating | temperature rising steadily; current, speed and vibration normal |
| `desequilibre` | unbalance | vibration × 4 at the rotation frequency |
| `surcharge` | overload | current × 5, speed − 20 %, slow temperature rise |

![Diagnostic workspace](docs/images/app_prediction.jpg)

---

## Contents

1. [Key results](#key-results)
2. [Architecture](#architecture)
3. [Repository structure](#repository-structure)
4. [Quick start](#quick-start)
5. [The data](#the-data)
6. [Machine-learning pipeline: accuracy without overfitting](#machine-learning-pipeline-accuracy-without-overfitting)
7. [Backend API](#backend-api)
8. [Frontend ↔ backend integration](#frontend--backend-integration)
9. [Maintenance assistant (RAG)](#maintenance-assistant-rag)
10. [Tests](#tests)
11. [Limitations and future work](#limitations-and-future-work)
12. [Credits](#credits)

---

## Key results

Selected model: **random forest** (150 trees, `min_samples_leaf=50`), trained with sensor-noise augmentation.

| Evaluation | Result |
|---|---|
| Blocked & purged 5-fold time-series CV, macro-F1, steady state (model selection) | **0.962 ± 0.075** |
| Same CV, out-of-fold accuracy, steady state (74 203 readings) | **97.7 %** |
| Final test: last 20 % of every recording, never seen (20 112 readings) | **100 %** accuracy, macro-F1 1.000 |
| Final test, 1-second windows (soft vote of 500 readings) | **100 %** (37 / 37 windows) |
| Final test with 10 % Gaussian sensor noise added | **99.6 %** (94.8 % without noise augmentation) |
| Encoder counters reset (as after a restart) | **100 %**, unaffected by construction |

The cross-validation score is the more informative number. It includes the hard part of the
data, the first seconds of the overheating recording, where a single temperature reading
is still close to the healthy level (see [where the model fails](#where-the-model-fails)).
The original pipeline reported 100 % from a single split and used time-dependent columns as
features. This project removes those columns, validates on separate time blocks, and reports the limits honestly.

---

## Architecture

```mermaid
flowchart LR
    CSV[(data/raw/<br/>mesures_capteurs.csv)] --> TRAIN["ml_pipeline.train<br/>(features, blocked CV,<br/>noise augmentation)"]
    TRAIN --> ART[("artifacts/<br/>motor_health_model.joblib<br/>metrics.json, figures")]
    ART --> API["FastAPI backend<br/>/api/predict, /api/model,<br/>/api/samples, /api/rag/query"]
    UI["React frontend<br/>(Lovable, TanStack Start)"] -- "Vite proxy /api → :8000" --> API
    DOCS[(data/docs/<br/>motor_fault_guide.md)] --> API
    API -. "optional" .-> LLM["Groq LLM"]
```

Training and serving share the same feature code (`ml_pipeline/features.py`), so a reading is
always transformed the same way in both.

---

## Repository structure

```
Motor_Health/
├── data/
│   ├── raw/mesures_capteurs.csv      # sensor measurements: the only data source
│   └── docs/motor_fault_guide.md     # knowledge base of the maintenance assistant (EN / FR)
├── ml_pipeline/                      # Python package: training, evaluation, inference
│   ├── config.py                     # paths, schema, excluded columns, protocol constants
│   ├── data.py                       # loading + validation of mesures_capteurs.csv
│   ├── features.py                   # row-wise feature engineering (shared with the API)
│   ├── splits.py                     # chronological hold-out + blocked purged K-fold
│   ├── modeling.py                   # candidate models, noise augmentation, reference stats
│   ├── evaluation.py                 # metrics, robustness, leakage audit, figures
│   ├── train.py                      # python -m ml_pipeline.train
│   ├── predict.py                    # python -m ml_pipeline.predict <file.csv>
│   ├── artifacts/                    # model (.joblib), metrics.json, demo_samples.json, figures/
│   └── tests/
├── backend/                          # FastAPI REST API
│   ├── app/{main.py, routes/, schemas/, services/}
│   ├── tests/
│   └── .env.example
├── frontend/                         # React 19 + TanStack Start + Tailwind (made with Lovable)
│   └── src/{routes/index.tsx, services/api.ts, features/diagnostics/model.ts}
├── docs/images/
├── requirements-dev.txt              # everything needed for training, API and tests
└── pytest.ini
```

---

## Quick start

**Prerequisites:** Python 3.10+ and Node.js 22+ (tested with Python 3.10 and Node 24).

### 1. Python environment (Windows PowerShell)

```powershell
git clone https://github.com/Farah-Belghith2710/Motor_Health.git
cd Motor_Health
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

On macOS / Linux, run `source .venv/bin/activate` instead of the second-to-last line.

### 2. Backend (terminal 1)

```powershell
cd backend
Copy-Item .env.example .env      # optional: put your GROQ_API_KEY in .env
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Interactive API docs: <http://127.0.0.1:8000/docs>. The trained model is included in the
repository, so no training is needed to run the app.

### 3. Frontend (terminal 2)

```powershell
cd frontend
npm ci
npm run dev
```

Open <http://localhost:8080>. The status pill should read **API CONNECTED**.

### 4. Retrain the model (optional)

```powershell
python -m ml_pipeline.train            # full protocol, about 5 minutes on a laptop
python -m ml_pipeline.train --quick    # smoke run (2 candidates, 3 folds)
python -m ml_pipeline.predict data/raw/mesures_capteurs.csv --limit 1000
```

Training rewrites `ml_pipeline/artifacts/` (model, `metrics.json`, `demo_samples.json`, figures).
Restart the backend afterwards.

---

## The data

`data/raw/mesures_capteurs.csv` holds **100 560 readings at 500 Hz**: one recording per motor
condition. Each recording starts with a ≈ 1.5 s start-up (`phase = demarrage`) followed by
steady-state operation (`phase = regime`).

| Recording | Duration | Readings |
|---|---|---|
| `sain` | 21.9 s | 10 940 |
| `usure_roulements` | 62.8 s | 31 390 |
| `surchauffe` | 44.8 s | 22 420 |
| `desequilibre` | 40.0 s | 19 980 |
| `surcharge` | 31.7 s | 15 830 |

![Sensor signatures](ml_pipeline/artifacts/figures/sensor_signatures.png)

**`verite_terrain.csv` was removed.** It contained the simulator's internal ground truth: real
motor speed, true temperature, and the injected fault terms (overload torque, unbalance torque,
extra friction, overheating power). Those values are not measurable on a real motor, and the
fault terms *are* the answer, so using them would be pure leakage. The project uses the sensor
measurements only.

---

## Machine-learning pipeline: accuracy without overfitting

Each fault class is **one continuous recording**, and consecutive readings are 2 ms apart and
almost identical. That creates three traps, each handled explicitly.

### 1. Leaky and useless columns are excluded

| Column | Why it is not a model input |
|---|---|
| `temps_s` | elapsed time: it locates the row in a recording, not the motor condition |
| `counts`, `position_deg` | cumulative encoder counters: they grow with time, encode the recording length, and reset at every restart |
| `couple_charge_Nm`, `tension_V` | constant (0 N·m, 12 V) in every recording: nothing to learn from |
| `az_g` | redundant (`az_g = az_dynamique_g + 1 g`) |

The API still *accepts* these fields, so a raw CSV row can be posted as-is, but ignores them.
The UI marks them **not used**.

**Model inputs (11 sensors → 14 features):** `phase`, current, power, raw and filtered speed,
measured and filtered temperature, `ax`, `ay`, `az_dyn`, vibration RMS, plus three physical
features computed from the same reading:

- `vib_horizontal_g` = √(ax² + ay²): ax and ay are in quadrature, so this is the amplitude of the rotating vibration vector;
- `vib_vector_g` = √(ax² + ay² + az_dyn²);
- `power_per_rpm` = P / speed: a load-torque proxy.

Every feature comes from **one reading** (no rolling windows), so training and inference are
identical and no information can leak between neighbouring rows.

### 2. Validation on time blocks, never random rows

```
one recording per class
|=============== development (first 80 %) ===============|purge|===== final test (last 20 %) =====|
| block 1 |p| block 2 |p| block 3 |p| block 4 |p| block 5 |      locked until the very end
  └ blocked 5-fold CV: validate on one block of every recording, train on the others,
    dropping a 1 s purge gap (p = 500 readings) on both sides of the validation block
```

- **Final test** = the chronologically last 20 % of each recording: train on the past, test on the future.
- **Model selection** = blocked & purged 5-fold CV on the development part. The purge stops filtered and RMS signals, which have memory, from bridging training and validation data.
- CV is scored with **macro-F1 on steady-state readings**. Each recording has only one 1.5 s start-up, so start-up cannot be validated out of sample (reported separately below).

### 3. Regularisation and robustness

- **Small, regularisation-focused grid:** logistic regression (`C`), random forest (`min_samples_leaf`), gradient boosting (`max_leaf_nodes`, `l2_regularization`). The best mean CV score wins; near-ties go to the simpler, then the more stable, model.
- **Sensor-noise augmentation:** every training row gets a copy with Gaussian noise (5 % of each signal's standard deviation). The recordings are simulated and unrealistically clean: the steady-state current is constant to 5 digits. Without noise, a model learns razor-thin thresholds that break on a real sensor.
- **Train / validation gap tracked** for every candidate (selected model: 0.996 train vs 0.962 CV, the gap coming from fold 1 only).

### Model selection

![Model selection](ml_pipeline/artifacts/figures/model_comparison.png)

| Model | CV macro-F1 (mean ± std) | Train macro-F1 |
|---|---|---|
| Logistic regression (C = 10) | 0.961 ± 0.077 | 0.992 |
| **Random forest (min_samples_leaf = 50)** | **0.962 ± 0.075** | 0.996 |
| Hist. gradient boosting (7 leaves, L2 = 5) | 0.946 ± 0.107 | 0.998 |

Folds 2–5 score 0.999–1.000 for every model. Fold 1 (the first block of each recording)
scores ≈ 0.81 and explains the whole spread. Boosting overfits that block the most (0.73).

### Final test

![Confusion matrix](ml_pipeline/artifacts/figures/confusion_matrix_test.png)

Accuracy 100 % on 20 112 unseen readings (log-loss 0.002), and 100 % on 1-second windows.
The test block comes late in each recording, when the overheating temperature is already
clearly high, so it is the easy part. Read it together with the CV figures above.

### Where the model fails

![Prediction timeline](ml_pipeline/artifacts/figures/prediction_timeline.png)

Out-of-fold predictions along each recording (left of the dashed line) plus test predictions (right):

- **Start of overheating (≈ first 4.5 s):** predicted *healthy*. Overheating is a slow thermal drift; a single reading can only reveal it once the temperature has risen ≈ 0.2 °C above the healthy level. The model's probabilities stay uncertain there instead of being confidently wrong. Overheating recall out-of-fold: 0.90 (all other classes ≥ 0.997).
- **Start-up transient (≈ first 0.5 s):** the fold that contains the start-ups never sees one in training, so out-of-fold start-up accuracy is only 56 %. The API returns a warning for every start-up reading.

### Robustness to sensor noise

![Noise robustness](ml_pipeline/artifacts/figures/noise_robustness.png)

| Noise added (% of signal std) | 0 % | 5 % | 10 % | 20 % | 30 % |
|---|---|---|---|---|---|
| With noise augmentation (shipped) | 100 % | 99.9 % | 99.6 % | 97.0 % | 91.2 % |
| Same model, no augmentation | 100 % | 96.5 % | 94.8 % | 90.5 % | 85.3 % |

### What the model relies on

![Permutation importance](ml_pipeline/artifacts/figures/feature_importance.png)

Shuffling a whole sensor group on the test block costs 0.33 macro-F1 (vibration), 0.31
(electrical), 0.20 (thermal): the model uses the physical signature of each fault. Single-feature
importance looks lopsided only because redundant signals compensate for each other
(current ↔ power ↔ power/speed).

### Leakage audit

- With a random row split, the clock and counter columns **alone** (`temps_s`, `counts`, `position_deg`) predict the class with **51.6 %** accuracy, versus a 31.2 % majority baseline. They identify *the recording*, not the fault.
- After an encoder counter reset, a gradient-boosting model trained on all 17 raw columns (the original approach) drops from 100 % to **99.0 %** on the test block. This project's model is unchanged (**100 %**), by construction.

All numbers come from `ml_pipeline/artifacts/metrics.json`, produced by `python -m ml_pipeline.train`.

---

## Backend API

FastAPI app in `backend/app`. Run it from `backend/` (see [Quick start](#quick-start)); docs at `/docs`.

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | status + whether the model is loaded |
| `POST` | `/api/predict` | diagnose **one** reading |
| `POST` | `/api/predict/batch` | diagnose up to 20 000 readings: per-row labels + soft-vote verdict |
| `GET` | `/api/model` | model card: algorithm, inputs used / ignored, validation metrics |
| `GET` | `/api/samples` | one typical held-out (test-block) reading per class |
| `GET` | `/api/samples/random?label=` | a random held-out reading, optionally of one class |
| `POST` | `/api/rag/query` | maintenance question (local documents + optional Groq LLM) |

Example, an overload reading (PowerShell):

```powershell
$reading = @{
  phase = "regime"; courant_A = 0.2329; puissance_W = 2.7952
  vitesse_encodeur_brute_RPM = 101.47; vitesse_encodeur_filtree_RPM = 101.37
  temperature_mesuree_C = 25.5; temperature_filtree_C = 25.92
  ax_g = -0.0118; ay_g = -0.0141; az_dynamique_g = -0.0130; vibration_rms_g = 0.0251
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/api/predict -ContentType "application/json" -Body $reading
```

```json
{
  "predicted_class": "surcharge",
  "confidence": 1.0,
  "probabilities": { "sain": 0.0, "usure_roulements": 0.0, "surchauffe": 0.0, "desequilibre": 0.0, "surcharge": 1.0 },
  "anomalous_features": ["courant_A", "puissance_W", "vitesse_encodeur_brute_RPM", "vitesse_encodeur_filtree_RPM", "temperature_filtree_C"],
  "feature_deviations": { "courant_A": 46.46, "vitesse_encodeur_filtree_RPM": -32.04, "temperature_filtree_C": 14.38, "...": "..." },
  "warnings": [],
  "model_version": "2.0.0"
}
```

- `anomalous_features` / `feature_deviations`: robust z-scores (median / MAD) of every input against the **healthy** motor in the same phase; inputs with |z| ≥ 4 are flagged.
- `warnings`: start-up readings, inputs outside the training range (extrapolation), and non-default values of inputs that were constant during training (e.g. `tension_V = 24`).
- Invalid input (missing sensor, negative current, unknown field, NaN) returns HTTP 422. A missing model returns HTTP 503 with the command to train it.

---

## Frontend ↔ backend integration

The UI (`frontend/`, generated with Lovable: React 19, TanStack Start, Tailwind 4, bilingual EN / FR) talks to the API through `src/services/api.ts`:

- **Development:** requests go to the same origin (`/api/...`) and the Vite dev server proxies them to `http://127.0.0.1:8000` (`vite.config.ts`). No CORS setup is needed.
- **Deployment:** set `VITE_API_BASE_URL` (see `frontend/.env.example`) to the backend URL, and add the frontend origin to `CORS_ORIGINS` in `backend/.env`. The URL can also be changed at runtime in the gear panel.

What the UI shows from the backend:

- **Presets** filled with real, typical held-out readings of each class.
- **Real test reading** button: loads a random reading from the held-out test block (`/api/samples/random`), then shows its true class next to the prediction (a blind test).
- **Flagged features with z-scores**, **warnings**, and a **model strip** (`/api/model`: model, CV macro-F1, test accuracy, accuracy with noise).
- Inputs ignored by the model are tagged **not used**, with the reason in a tooltip.
- **Mock mode** (gear panel) keeps the UI usable offline with deterministic thresholds derived from the data.

---

## Maintenance assistant (RAG)

`POST /api/rag/query` retrieves passages recursively from `documentation/` and `data/docs/`
(Markdown, text or PDF, including AES-encrypted PDFs with an empty password). Identical files are
indexed once, and PDF sources include page numbers. This is document indexing, not model training:
retrieval is a transparent keyword ranking, with the attached prediction steering generic questions
such as "what should I check first?".

- With `GROQ_API_KEY` in `backend/.env`, an LLM writes the answer from the retrieved passages and the diagnosis.
- Without a key, or if the LLM call fails, the API answers in a clearly labelled **offline mode** built from the best passage. It never returns an error.

Add your own manuals to `documentation/` or `data/docs/` to extend it. Documents are indexed locally
on the first query and refreshed when files change; the extracted index is cached in the ignored
`.rag-index.json` file.

---

## Tests

```powershell
python -m pytest            # 31 tests: features, splits, training smoke test, API, RAG
cd frontend; npm test       # 33 tests: API client contract, presets, offline mode
```

The Python suite checks, among other things, that:
- leaky columns never reach the model and features are invariant to clock or counter shifts;
- CV blocks are contiguous and purged;
- every typical held-out reading is diagnosed correctly, and at least 95 % of random held-out readings are;
- warnings fire when they should, and CORS lets the local frontend in.

---

## Limitations and future work

- **One recording per class, simulated data.** The model has never seen a second motor, another load or another ambient temperature. The 100 % test score is an upper bound; validate on real recordings before any industrial use.
- **Early overheating** cannot be detected from one reading. A window model using the temperature slope (≈ 0.07 °C/s while overheating vs ≈ 0 when healthy) would catch it within ~2 s. The `/api/predict/batch` endpoint is the natural place for it.
- **Start-up transients** are not validated: record several start-ups per condition to fix that.
- `couple_charge_Nm` and `tension_V` were constant, so the model cannot account for other operating points.
- Vibration spectra (for example the bearing component at 2× the rotation frequency) are not used yet; window-level FFT features would make bearing diagnosis more robust.

---

## Credits

- Original project and Lovable frontend: [medademgharbi1-design/predict-diagnostics-aid](https://github.com/medademgharbi1-design/predict-diagnostics-aid).
- This version: sensor-only, leakage-free ML pipeline; rewritten backend; frontend connected to the real model; tests and documentation.
