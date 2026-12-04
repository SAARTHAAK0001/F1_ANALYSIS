# 🏎️ GRIDiQ — F1 Analytics & Predictive Intelligence Platform

An end-to-end Formula 1 analytics and predictive intelligence platform that combines historical race data, machine learning, interactive predictions, scenario simulation, and MLOps practices.

GRIDiQ uses machine learning to estimate a driver's probability of finishing in the points and predict their finishing position based on pre-race input parameters.

---

## 1. Project Overview

GRIDiQ aims to transform historical Formula 1 race data into actionable predictive insights.

The platform consists of:

- Historical F1 data preprocessing and feature engineering.
- Exploratory Data Analysis (EDA) and hypothesis testing.
- Machine learning classification and regression models.
- MLflow experiment tracking and model registry.
- FastAPI prediction backend.
- Interactive race scenario simulator.
- Web-based prediction and analytics interface.
- Docker containerisation.
- GitHub Actions CI/CD pipeline.

## 2. System Architecture

```text
             HISTORICAL F1 DATA
                     |
                     v
          DATA PREPROCESSING
                     |
                     v
          FEATURE ENGINEERING
                     |
                     v
          EXPLORATORY DATA ANALYSIS
                     |
                     v
             ML MODEL TRAINING
                     |
                     v
          MODEL EVALUATION
                     |
                     v
           MLFLOW MODEL REGISTRY
                     |
                     v
             FASTAPI BACKEND
                     |
          +----------+----------+
          |                     |
          v                     v
    PREDICTION ENGINE     SCENARIO SIMULATOR
          |                     |
          +----------+----------+
                     |
                     v
              GRIDiQ WEBSITE
                     |
                     v
             USER INTERFACE
```

### DevOps and MLOps Architecture

```text
       SOURCE CODE AND MODELS
                  |
                  v
             GITHUB REPO
                  |
                  v
           GITHUB ACTIONS
                  |
                  v
          PYTHON VALIDATION
                  |
                  v
            DOCKER BUILD
                  |
                  v
          CONTAINER STARTUP
                  |
                  v
           API HEALTH TEST
                  |
                  v
          PREDICTION TEST
                  |
                  v
             CI SUCCESS
```

## 3. Machine Learning Models

GRIDiQ implements two machine learning tasks.

### Classification — Points Finish Prediction

Predicts whether a driver will finish in the points.

Models evaluated:
- Logistic Regression
- Random Forest
- Gradient Boosting

The selected classifier is Logistic Regression, selected using validation ROC-AUC.

Final chronological holdout test results:

| Metric | Score |
|---|---:|
| Accuracy | 84.75% |
| ROC-AUC | 0.913 |
| Precision | 83.03% |
| Recall | 86.42% |
| F1-score | 84.69% |

### Regression — Finishing Position Prediction

A Random Forest Regressor estimates the driver's finishing position.

| Metric | Score |
|---|---:|
| MAE | 3.00 positions |
| RMSE | 4.34 positions |

**Evaluation note:** The regression target uses an imputed finishing position of 20 for DNF records. This convention should be considered when interpreting regression performance.

### Leakage Control

The model training process uses chronological dataset splits:

| Dataset | Seasons | Rows |
|---|---|---:|
| Training | 2000–2018 | 18,162 |
| Validation | 2019–2021 | 2,916 |
| Final Test | 2022–2025 | 3,922 |

Model selection is performed using validation data. The final test dataset is reserved for final evaluation.

**Feature provenance caveat:** Weather, temperature and tyre inputs should represent genuine pre-race forecasts or planned values for the platform's pre-race prediction claims to be valid.

## 4. MLOps Implementation

GRIDiQ uses MLflow for experiment tracking and model management.

Implemented capabilities:

- Experiment tracking.
- Hyperparameter and parameter logging.
- Model evaluation metric logging.
- Model artifact logging.
- Dataset SHA256 fingerprint tracking.
- Model registration and versioning.

Registered models:

- `GRIDiQ_Points_Finish_Classifier`
- `GRIDiQ_Finish_Position_Regressor`

### Launch MLflow Dashboard

```cmd
python -m mlflow ui --backend-store-uri sqlite:///C:/Users/priya/OneDrive/Desktop/Formula1_DSA_project/mlflow.db --port 5000
```

Open:

http://127.0.0.1:5000

## 5. Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Experiment tracking | MLflow |
| Backend | FastAPI |
| API server | Uvicorn |
| Frontend | HTML, CSS, JavaScript |
| Containerisation | Docker, Docker Compose |
| CI/CD | GitHub Actions |
| Version control | Git, GitHub |

## 6. Project Structure

```text
Formula1_DSA_project/
│
├── .github/
│   └── workflows/
│       └── ci-cd.yml
│
├── Data/
│   ├── raw/
│   ├── processed/
│   └── predictions/
│
├── Models/
│   ├── points_finish_classifier.joblib
│   └── finish_position_regressor.joblib
│
├── Notebooks/
│   ├── 01_F1_Preprocessing_FeatureEng_EDA.ipynb
│   ├── 02_F1_Hypothesis_Testing.ipynb
│   └── 03_F1_Model_Training_and_Export.ipynb
│
├── Reports/
│   ├── classification_confusion_matrix.png
│   ├── model_features.json
│   └── model_metrics.csv
│
├── Src/
│   ├── api.py
│   ├── simulator.py
│   ├── Preprocessing.py
│   ├── Feature_Engineering.py
│   ├── Hypothesis_Testing.py
│   ├── Model_training_leakage_controlled.py
│   └── Visualization.py
│
├── Website/
│   ├── index.html
│   ├── analytics.html
│   ├── app.js
│   ├── analytics.js
│   ├── styles.css
│   └── analytics.css
│
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements-api.txt
├── requirements-docker.txt
├── DEVOPS_SETUP.md
└── README.md
```

## 7. Installation and Setup

### Prerequisites

Install the following:

- Python 3.9
- Docker Desktop
- Git
- A modern web browser

Clone the repository:

```cmd
git clone https://github.com/SAARTHAAK0001/F1_ANALYSIS.git
```

Navigate to the project:

```cmd
cd F1_ANALYSIS
```

## 8. Running the Project

The recommended method is Docker for the backend and Python's HTTP server for the frontend.

### Step 1 — Start Docker Desktop

Open Docker Desktop and wait until the Docker engine is running.

### Step 2 — Build and start the backend

Open CMD in the project root:

```cmd
docker compose up -d --build
```

This builds the Docker image, installs dependencies, loads the trained models and starts the FastAPI application.

Check container status:

```cmd
docker compose ps
```

### Step 3 — Verify API health

Open:

http://127.0.0.1:8000/health

Expected response:

```json
{
  "status": "ok",
  "classifier_loaded": true,
  "regressor_loaded": true
}
```

### Step 4 — Open API documentation

Visit:

http://127.0.0.1:8000/docs

The Swagger interface allows you to interact with the API endpoints.

Available endpoints include:

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | API and model health |
| `/predict` | POST | Single-driver prediction |
| `/predict/batch` | POST | Batch predictions |
| `/simulate` | POST | Scenario comparison |

### Step 5 — Start the frontend

Open a second CMD window:

```cmd
cd /d "C:\Users\priya\OneDrive\Desktop\Formula1_DSA_project"
```

Start the website:

```cmd
python -m http.server 5500 --directory Website
```

Open the website:

http://127.0.0.1:5500

The frontend communicates with the FastAPI backend running on port 8000.

### Step 6 — Start MLflow (Optional)

Open a third CMD window and run:

```cmd
python -m mlflow ui --backend-store-uri sqlite:///C:/Users/priya/OneDrive/Desktop/Formula1_DSA_project/mlflow.db --port 5000
```

Open:

http://127.0.0.1:5000

## 9. Shutting Down

Stop the Docker backend:

```cmd
docker compose down
```

Stop the frontend and MLflow servers using:

```text
Ctrl + C
```

in their respective terminal windows.

## 10. Docker Implementation

The project uses Docker to package the FastAPI application and trained model artifacts into a reproducible container.

Important files:

- `Dockerfile` — Defines the API image.
- `docker-compose.yml` — Manages the API container.
- `.dockerignore` — Excludes unnecessary files from the build context.
- `requirements-docker.txt` — Defines pinned runtime dependencies.

The container exposes port `8000`.

## 11. CI/CD Implementation

GitHub Actions automates the validation and container testing process.

Workflow location:

```text
.github/workflows/ci-cd.yml
```

The workflow executes on pushes and pull requests targeting `main` or `master`.

Pipeline stages:

1. Repository checkout.
2. Python environment setup.
3. Python syntax validation.
4. Required runtime file verification.
5. Docker Buildx setup.
6. Docker image build.
7. API container startup.
8. API health check.
9. Prediction endpoint test.
10. Container cleanup.

**Verified:** The GRIDiQ CI/CD workflow successfully completed Run #2 on GitHub Actions.

Repository:

https://github.com/SAARTHAAK0001/F1_ANALYSIS

The current workflow performs automated validation, Docker image building and API testing. It does not yet publish the image to a registry or deploy it to a cloud environment.

## 12. Current Limitations and Future Scope

Potential future enhancements:

- Cloud deployment.
- Automated model promotion gates.
- Model drift monitoring.
- Automated model retraining.
- Production prediction monitoring.
- Expanded historical analytics and visualisations.

These are extensions beyond the current implementation.

## 13. Important Notes

- Both trained `.joblib` files must remain inside `Models/`.
- The MLflow database is generated locally and is not required to run the Docker API.
- The API can run independently of the MLflow dashboard.
- The frontend requires the backend to be running to generate predictions.
- Model predictions are estimates, not guaranteed race outcomes.
- Historical DNF records are represented using the project's imputation convention for regression.

---

## Project Summary

**GRIDiQ — F1 Analytics & Predictive Intelligence Platform**

An end-to-end machine learning application integrating historical sports analytics, predictive modelling, experiment tracking, model registration, API development, containerisation and automated CI validation.

**Repository:** https://github.com/SAARTHAAK0001/F1_ANALYSIS
