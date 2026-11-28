# FraudDetection

An end-to-end machine learning project for fraud detection in financial transactions: from SQL exploration and a Tableau dashboard, through modeling and experiment tracking, to a containerized FastAPI + Gradio app deployed on Hugging Face Spaces.

**Live demo:** https://huggingface.co/spaces/PabloTikas/FraudDetectionApp
**Fraud Analysis Dashboard:** https://public.tableau.com/app/profile/pablo.tikas.pueyo/viz/FraudDashboard_17748659627020/Dashboard1

**Served model (v2):** the last model of the walk-forward evaluation. It was trained on the 24 most recent months of labeled data (Sep 2017 – Sep 2019), and its decision threshold (0.156) was chosen on August 2019 for the goal *max recall with precision ≥ 0.5*. On October 2019, the last month in the dataset, it reaches PR-AUC 0.998, precision 0.99 and recall 1.00. See [`app/serving_config.json`](app/serving_config.json).

## Contents

- [Results at a Glance](#results-at-a-glance)
- [Project Versions](#project-versions)
- [Repository Structure](#repository-structure)
- [How to Run](#how-to-run)
- [Data Source](#data-source)
- [Project Phases](#project-phases)
- [Use of Artificial Intelligence](#use-of-artificial-intelligence)

## Results at a Glance

| Version | How the model is evaluated | Test PR-AUC | Precision | Recall |
|---------|----------------------------|-------------|-----------|--------|
| v1 *(unreliable)* | Random split, features with label leakage | 0.800 | 0.263 | 0.854 |
| v2 static | Trained once, scores the next ~2 years | 0.018 | 0.126 | 0.016 |
| **v2 walk-forward** | **Retrained monthly, 30-day label delay** | **0.886** | **0.280** | **0.932** |

v2 numbers are on the same test period (Dec 2017 – Oct 2019, 3,031 frauds among 1.69M transactions). A random model would score a PR-AUC of about 0.002.

- **The fraud pattern changes at the end of 2017.** From 2010 to 2016, about 85% of frauds are online. From late 2017, 97% are in-person transactions in a single city. A model trained once before that change misses almost all later fraud.
- **Monthly retraining recovers in 2–3 months:** PR-AUC is ≥ 0.81 in every month from March 2018 on.
- **v1's 0.80 hid both problems.** Its random split put post-change frauds into training, and its features were computed from the labels.
- **Caveat:** the new pattern is very easy to learn once seen, so the 0.886 says more about this synthetic dataset than about real-world fraud.

Full analysis: [`reports/FinalModelEvaluation.md`](reports/FinalModelEvaluation.md)

## Project Versions

The modeling pipeline has gone through **two versions**. Both are kept for comparison: each is logged as its own MLflow run in the `FraudDetection` experiment.

### v1: original pipeline (superseded)

A review of v1 found methodological errors that made its reported results **overly optimistic**:

| # | Error in v1 | Why it is a problem |
|---|-------------|---------------------|
| 1 | `trans_count_cli`, `avg_amount_cli`, `max_amount_cli` and `trans_count_card` were computed with `df[df['target']==0]` over the **full dataset, before the train/test split**. | **Label leakage.** The features were computed using the labels, used future transactions, and included test rows, so test-set information reached training. |
| 2 | The train/test split was a **random stratified split**. | Past and future transactions ended up in both train and test. In production, a model always scores transactions that happen *after* its training data, and a random split doesn't test that. |
| 3 | Hyperparameter tuning used a **shuffled `StratifiedKFold`**. | Same issue inside cross-validation: folds trained on the future and validated on the past. |
| 4 | Metrics were reported only at the default **0.5 threshold**. | 0.5 isn't tied to any business goal. |

### v2: corrected pipeline (current)

| # | Fix in v2 | Where |
|---|-----------|-------|
| 1 | **Point-in-time, label-free aggregates**: each transaction only uses the client's/card's *strictly earlier* transactions (count, mean and max amount). | `src/load.py` |
| 2 | **Time-based split**: train on the earliest 80% of the timeline, test on the most recent 20%. | `src/_utils.py` |
| 3 | **Time-ordered CV** (`TimeSeriesSplit`) for tuning. Folds with no frauds in their validation window are skipped, because fraud in this dataset comes in waves. | `src/tune.py` |
| 4 | **Goal-based threshold**: maximize recall with precision ≥ 0.5, chosen on data *before* the period being scored, never on the test set. A precision-recall curve is saved. | `src/train.py`, `src/evaluate.py` |
| 5 | **Walk-forward evaluation**: retrain monthly on the most recent 24 months, with a 30-day label delay, and score the following month. This is how the model would run in production. | `src/walk_forward.py` |
| 6 | **Serving model**: the app serves the last walk-forward model and applies its goal-based threshold instead of 0.5. | `src/export_model.py`, `app/model.py` |

A logistic regression baseline was also evaluated in v2. It stayed close to random in every setup, so it was dropped (details in the [report](reports/FinalModelEvaluation.md#6-methodology-notes-and-next-steps)).

## Repository Structure

```
FraudDetection/
├── app/                      # Serving layer (deployed to Hugging Face Spaces)
│   ├── api.py                #   FastAPI prediction endpoint with Pydantic validation
│   ├── frontend.py           #   Gradio UI that calls the API
│   ├── model.py              #   Loads the model and threshold, runs predictions
│   ├── serving_model.pkl     #   v2 model artifact (Git LFS), created by src/export_model.py
│   ├── serving_config.json   #   Decision threshold and training metadata of the served model
│   ├── valid_categories.json #   Allowed values for categorical inputs
│   ├── app_requirements.txt  #   Pinned runtime dependencies for the container
│   └── runapp.sh             #   Starts API + frontend inside the container
├── notebooks/                # Exploration and one-off data preparation
│   ├── create_labels_file.ipynb       # train_fraud_labels.json -> binary_train_labels.csv
│   ├── data_cleaning.ipynb
│   ├── modeling.ipynb                 # Model comparison and experiments (v1)
│   └── create_valid_categories.ipynb  # Builds app/valid_categories.json
├── reports/
│   ├── FinalModelEvaluation.md        # v1 and v2 results and analysis
│   ├── RawDataReport.md               # Schema and data-quality report of the raw tables
│   ├── FraudDashboard.twb             # Tableau dashboard
│   └── figures/                       # Plots used in the evaluation report
├── sql/                      # EDA and raw-data-report queries (Phase 1)
├── src/                      # Training pipeline
│   ├── pipeline.py           #   Runs all phases below in order
│   ├── load.py               #   Merge raw tables, clean, point-in-time aggregates
│   ├── preprocess.py         #   Temporal features, data-quality filters, dtypes
│   ├── tune.py               #   Optuna tuning with time-ordered CV
│   ├── train.py              #   Train XGBoost, choose threshold on validation, log to MLflow
│   ├── evaluate.py           #   Test-set metrics, PR curve, MLflow logging
│   ├── walk_forward.py       #   Monthly-retraining evaluation (run separately)
│   ├── export_model.py       #   Builds the serving model and threshold for the app
│   └── _utils.py             #   Time-based split, validation split, threshold selection
├── Dockerfile
├── requirements.txt          # Development dependencies
└── requirements-lock.txt     # Fully pinned development environment
```

`data/` and `outputs/` (MLflow database, tuning results, evaluation files, logs) are generated locally and not tracked in git.

## How to Run

**1. Environment** (Python 3.11)
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

**2. Data.** Download the [Kaggle dataset](https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets) into `data/raw/`. Then:
- create `binary_train_labels.csv` with `notebooks/create_labels_file.ipynb` (it reads and writes in `data/`) and move it to `data/raw/`;
- create `data/raw/mcc_codes.csv` (`mcc_code;description`, semicolon-separated) from the dataset's MCC codes file.

**3. Training pipeline** (load → preprocess → split → tune → train → evaluate; about 35 min on 8 cores / 16 GB RAM)
```bash
python -X utf8 src/pipeline.py
```

**4. Walk-forward evaluation** (about 45 min; uses the hyperparameters from step 3)
```bash
python -X utf8 src/walk_forward.py
```

**5. Export the serving model** (about 2 min; writes `app/serving_model.pkl` and `app/serving_config.json`)
```bash
python -X utf8 src/export_model.py
```

**6. Inspect experiments**
```bash
mlflow ui --backend-store-uri sqlite:///outputs/mlruns.db
```

**7. Run the app locally**
```bash
docker build -t fraud-detection .
docker run -p 7860:7860 -p 8000:8000 fraud-detection
```
Gradio UI: http://localhost:7860 · API docs: http://localhost:8000/docs

**8. Deploy to Hugging Face Spaces**

The [Space](https://huggingface.co/spaces/PabloTikas/FraudDetectionApp) is a **separate git repository**; it doesn't sync from GitHub. It holds only the serving files, plus its own `README.md` (with the Space configuration header), `Dockerfile` and `app/requirements.txt`. Every push to it triggers a rebuild. To deploy a new model:
```bash
git clone https://huggingface.co/spaces/PabloTikas/FraudDetectionApp
cd FraudDetectionApp
git lfs install
# copy the updated serving files from this repo
cp ../FraudDetection/app/{serving_model.pkl,serving_config.json,model.py,api.py,frontend.py,valid_categories.json} app/
git add -A && git commit -m "Update serving model" && git push
```
The push asks for a Hugging Face access token with write permission. The Space shows *Building*, then *Running*, after a few minutes; build errors appear in its **Logs** tab.

## Data Source

**Financial Transactions Dataset: Analytics (Kaggle)**

*This comprehensive financial dataset created by Caixabank Tech for the 2024 AI Hackathon combines transaction records, customer information, and card data from a banking institution, spanning across the 2010s decade. The dataset is designed for multiple analytical purposes, including synthetic fraud detection, customer behavior analysis, and expense forecasting.*

https://www.kaggle.com/datasets/computingvictor/transactions-fraud-datasets

**Limitations**
- **Static snapshots.** User and card attributes are snapshots, not historical records. Features like `current_age`, `yearly_income`, `per_capita_income` and `years_since_pin_change` (derived from `year_pin_last_changed`) may not reflect their values at transaction time. This is accepted throughout the project.
- **Fraud comes in waves.** Yearly fraud rates range from 0.004% to 0.31%, January to October 2017 contain no frauds, and the fraud pattern changes at the end of 2017. See [`reports/RawDataReport.md`](reports/RawDataReport.md) and the evaluation report.

## Project Phases

| Phase | Goal | Key learnings | Tech stack |
|-------|------|---------------|------------|
| **1. EDA & Dashboard** | Understand the dataset, write a raw data report and build an interactive dashboard | Querying a relational dataset with SQL to find data-quality issues, distributions and fraud signals before modeling; telling a clear story to a non-technical audience | DBeaver, SQL, Tableau Public |
| **2. Modeling & Experimentation** | Prepare the data, choose a fraud-appropriate metric, compare models and tune the best one | Handling extreme class imbalance; choosing metrics (recall, F1, PR-AUC) that reflect business cost; reproducible tuning with Optuna | Jupyter, pandas, scikit-learn, XGBoost, Optuna, matplotlib, seaborn, uv |
| **3. Modularization** | Turn the notebooks into a clean, importable Python pipeline | Separating concerns (load, preprocess, tune, train, evaluate) so the code can grow beyond notebooks | Python modules, MLflow |
| **4. Serving** | Expose the model as a REST API with a frontend for non-technical users | Pydantic validation and automatic OpenAPI docs; coupling an API to an interactive UI | FastAPI, Uvicorn, Gradio |
| **5. Containerization** | Package API, frontend and model into one reproducible image | Layer ordering for caching, system dependencies for ML wheels, running two services in one container | Docker |
| **6. Deployment** | Publish the app at a public URL with no infrastructure to manage | Validating the end-to-end flow in a production-like environment | Hugging Face Spaces (Docker runtime, deployed with git + Git LFS) |
| **7. Methodology review (v2)** | Find and fix the evaluation errors of v1 | Label leakage and why a random split overstates performance; time-based splits and CV; choosing thresholds for a stated goal; concept drift and why fraud models must be retrained | pandas, XGBoost, scikit-learn, MLflow |

## Use of Artificial Intelligence

**v1:** Most of the code in this project was written by myself, using AI tools (Claude and ChatGPT) primarily for debugging — looking up error messages, understanding unexpected behavior, and validating my reasoning. I believe this is the most effective way to learn in a project like this: doing the work yourself and using AI to unblock, not to shortcut.

The two areas where I leaned on AI more like a copilot were the **Gradio frontend** and the **Dockerfile**. Both were outside my prior experience. For the frontend, AI helped me structure the component layout and understand Gradio's API. For the Dockerfile, it helped me grasp the fundamentals of containerization — layer ordering, caching strategies, and how to expose multiple services — which I then applied and adapted myself.

**v2:** The v2 corrections (point-in-time features, time-based split and CV, threshold selection, PR curve, the walk-forward evaluation, the serving-model export, and the related documentation) were developed with the help of an **AI coding assistant (Claude Code)**, which was used to **develop and test code faster**. I identified the v1 issues and defined the fixes, then reviewed the resulting changes before running the pipeline.
