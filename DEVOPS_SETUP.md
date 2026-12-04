# GRIDiQ Docker, CI/CD and MLOps setup

This starter adds containerisation and a GitHub Actions validation/build pipeline to the existing project. It does not modify your trained models, API routes, website, or datasets.

## Expected project layout

```text
Formula1_DSA_project/
├── .github/
│   └── workflows/
│       └── ci-cd.yml
├── Data/
├── Models/
│   ├── points_finish_classifier.joblib
│   └── finish_position_regressor.joblib
├── Src/
│   ├── api.py
│   └── simulator.py
├── Website/
├── Dockerfile
├── .dockerignore
├── docker-compose.yml
└── requirements-docker.txt
```

## Part A — Docker Desktop

1. Install and open Docker Desktop for Windows.
2. Wait until Docker Desktop reports that its engine is running.
3. Open a NEW VS Code terminal at the project root.
4. Check installation:

```powershell
docker --version
docker compose version
```

## Part B — Build and run locally

Run these commands from the project root (the folder containing `Dockerfile`):

```powershell
docker compose build
docker compose up -d
docker compose ps
```

Open:

- API: http://localhost:8000
- Swagger: http://localhost:8000/docs
- Health: http://localhost:8000/health

Expected health response:

```json
{
  "status": "ok",
  "classifier_loaded": true,
  "regressor_loaded": true
}
```

Useful commands:

```powershell
docker compose logs -f
docker compose down
docker compose up -d --build
```

When the API is running in Docker, stop the local Uvicorn process first to avoid a port 8000 conflict. The website can continue running in its own terminal.

## Part C — GitHub Actions CI/CD

The workflow is at `.github/workflows/ci-cd.yml`.

On each push or pull request to `main` or `master`, it:
1. Checks Python syntax.
2. Verifies the API, simulator and model files exist.
3. Builds the Docker image.
4. Starts the container.
5. Calls `/health` and fails the workflow if the API does not become healthy.

This is the first CI/CD stage: automated validation and container build. It does not yet publish an image to a registry or deploy to a cloud host.

### Important before pushing to GitHub

The workflow expects the two `.joblib` model artifacts to be present in the repository. They are required at container build/runtime. If you decide not to commit model binaries, the next iteration should download versioned artifacts from an artifact store during the build/deploy process.

## Part D — MLOps implementation sequence

We will add MLOps in a controlled order after Docker runs locally:

1. **Experiment tracking with MLflow:** log model type, feature list, time-based split, validation/test metrics, and model artifacts.
2. **Reproducibility:** record dataset fingerprint, code version, package versions, and random seeds.
3. **Model registry:** register the approved classifier and regressor with versioned stages/aliases.
4. **Model validation gate:** compare a candidate against the current approved model before promotion.
5. **Monitoring:** log prediction inputs/outputs and monitor drift and prediction distributions; do not claim true outcome accuracy until actual race outcomes are available.
6. **Automated release:** extend GitHub Actions to publish the tested Docker image and deploy it after registry credentials and a deployment target are configured.

Do not add cloud credentials to source code. GitHub deployment secrets will be configured only when a hosting target is selected.

## Notes

- The container uses Python 3.9 and pinned runtime dependencies to align with the current local API environment.
- The container copies only `Src/` and `Models/`; large historical CSVs, notebooks and website assets are excluded from the API image.
- The API's CORS settings are separate from Docker networking. If the website is served from a different origin, retain the local website origin in the API's CORS allowlist.
- If Docker reports a missing file, check capitalization and confirm you are running commands from the project root.
