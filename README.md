# UrbanIQ (v2.4 OPS) — National Urban Heat Decision Support System

> **Physics-Informed Climate Intelligence & Evidence-Based Heat Mitigation for Indian Metropolitan Municipalities**  
> *Pan-India Coverage: Pune (PMRDA), Mumbai (MMR), Delhi NCR, Bengaluru (BMRDA), Hyderabad (HMDA), Ahmedabad (AUDA), Chennai (CMDA), Kolkata (KMDA), Jaipur (JDA), Lucknow (LDA)*

[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18.3-61DAFB.svg?logo=react&logoColor=black)](https://react.dev/)
[![AWS Boto3](https://img.shields.io/badge/AWS-S3%20%7C%20Lambda%20%7C%20Step%20Functions-FF9900.svg?logo=amazonwebservices&logoColor=white)](https://aws.amazon.com/)
[![Amazon SageMaker](https://img.shields.io/badge/Amazon-SageMaker%20AI-232F3E.svg?logo=amazonwebservices&logoColor=white)](https://aws.amazon.com/sagemaker/)
[![MapLibre GL](https://img.shields.io/badge/MapLibre_GL-5.1-396B9E.svg?logo=maplibre&logoColor=white)](https://maplibre.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit_Learn-1.4+-F7931E.svg?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/Tests-94%20Passed%20%7C%200%20Failed-success.svg)](tests/)

---

## 📌 Executive Overview

**UrbanIQ** is a production-ready, full-stack **Decision Support System (DSS)** engineered to help municipal commissioners, disaster management authorities, and urban planners mitigate the **Urban Heat Island (UHI)** effect across India.

Unlike conventional static dashboards that only display retrospective, descriptive satellite heatmaps, UrbanIQ provides **predictive and prescriptive decision intelligence**. It couples multi-spectral Earth Observation satellite feeds (Landsat-9 TIRS, Sentinel-2 L2A) and live NASA POWER radiometry with an **AWS-orchestrated geospatial data pipeline**, a **Physics-Informed Machine Learning surrogate**, and an **administrative Voronoi spatial partition of 10 Indian metropolitan regions**.

Municipal teams can simulate targeted interventions (cool roofs, urban afforestation, reflective pavements) and run budget optimization for maximum temperature reduction per rupee.

---

## 🏛️ System Architecture

UrbanIQ features a **dual-mode hybrid architecture**:
1. **Local Development Mode:** Operates completely offline with zero AWS charges, using local filesystem caching and pre-processed GeoJSON/raster layers.
2. **AWS Cloud Production Mode:** Backed by **Amazon S3**, **AWS Lambda**, **AWS Step Functions**, **Amazon CloudWatch**, and optional **Amazon SageMaker AI**.

```mermaid
flowchart TD
    subgraph Data_Layer ["🛰️ Earth Observation & S3 Ingestion"]
        L9["Landsat-9 / TIRS Band 10\n(Surface Temperature LST)"]
        S2["Sentinel-2 L2A / B4, B8, B11\n(NDVI & NDBI Telemetry)"]
        NASA["NASA POWER & Open-Meteo\n(Real-Time Radiometry)"]
        S3["Amazon S3 Storage Adapter\n(Private GeoTIFF, GeoJSON, Models)"]
    end

    subgraph Serverless_Orchestration ["⚡ AWS Event-Driven Workflow"]
        LAMBDA_VAL["AWS Lambda: urban-iq-s3-validator\n(Lightweight S3 Event Validator)"]
        SFN["AWS Step Functions: Standard Workflow\n(Retry, Catch, Stage Tracking)"]
        CW["Amazon CloudWatch\n(JSON Logs, Alarms, Bounded Retention)"]
    end

    subgraph Scientific_Engine ["🧠 Geospatial & Physics-Informed ML"]
        API["FastAPI 0.110+ Asynchronous Server\n(backend/main.py)"]
        RASTER["Raster Processing Engine\n(LST, NDVI, NDBI Band Math)"]
        MODEL["Physics-Informed ML Surrogates\n(HistGradientBoosting / PINN / RF)"]
        SM["Amazon SageMaker AI\n(Spot CPU Experimentation & model.tar.gz)"]
        OPTIMIZER["Multi-Objective Budget Optimizer\n(Cooling Impact per ₹ Lakh)"]
    end

    subgraph Frontend_UI ["🖥️ Operations Dashboard (React 18 + Vite)"]
        MAP["MapLibre GL Interactive Thermal Canvas\n(Vector Tiles & Satellite Imagery)"]
        STATUS["Live AWS Pipeline Status Card\n(Step Functions & S3 Ingestion Stages)"]
        TOOLS["Interactive Spatial Brushes\n(Multi-Lasso, Point Select, Trees)"]
        SLIDERS["Cooling Scenario Simulator\n(Canopy, Cool Roof, Albedo, Budget)"]
        REPORT["Municipal Action Brief & HAP PDF Generator"]
    end

    L9 --> S3
    S2 --> S3
    S3 -->|ObjectCreated| LAMBDA_VAL
    LAMBDA_VAL --> SFN
    SFN --> RASTER
    RASTER --> MODEL
    MODEL --> SM
    MODEL --> OPTIMIZER
    API <--> S3
    API <--> SFN
    API --> CW
    API <-->|REST API / Secure Streaming| Frontend_UI
    MAP <--> TOOLS
    SLIDERS <--> OPTIMIZER
    STATUS <--> SFN
```

---

## ☁️ Integrated AWS Services

| AWS Service | Module / Configuration | Implementation & Safeguards |
| :--- | :--- | :--- |
| **AWS IAM & STS** | `src/urban_heat/aws.py` | Profile & IAM role authentication. STS caller identity validation. Explicit exception mapping (`AWSCredentialsMissingError`, `AWSMissingPermissionsError`, `AWSCredentialsExpiredError`). |
| **Amazon S3** | `src/urban_heat/storage.py` | Dual-mode storage adapter (`S3StorageAdapter` / `LocalStorageAdapter`). Uploads, downloads, existence check, metadata retrieval. Strict private object ACLs, KMS encryption, raster CRS preservation. |
| **AWS Lambda** | `src/urban_heat/lambda_validator.py`<br>`lambda/urban_iq_pipeline_runner/` | `urban-iq-s3-validator`: Validates uploaded `.tif`, `.geojson`, `.csv` against schema, city identifiers, and sensors. Idempotent duplicate event detection. |
| **AWS Step Functions** | `step_functions/workflow_definition.json`<br>`src/urban_heat/step_functions.py` | Standard Workflow in Amazon States Language. Coordinates validation, execution tracking, retry policies, catch blocks, and terminal output cataloging. |
| **Amazon CloudWatch** | `src/urban_heat/monitoring.py`<br>`monitoring/cloudwatch_config.json` | Structured JSON log formatter with automatic credential/token redaction. Bounded retention (14-30 days). 3 essential operational alarms. |
| **Amazon SageMaker AI** | `src/urban_heat/sagemaker_train.py`<br>`src/urban_heat/sagemaker_integration.py` | SageMaker container training entry point. Cost control enforcement (rejects GPU instances; enforces `ml.m5.large` CPU & Managed Spot). Model versioning (`v2.4.0`) and `model.tar.gz` packager. |

---

## 🇮🇳 Multi-City Coverage (10 Indian Metros)

UrbanIQ natively hosts preprocessed GeoJSON ward partitions and trained physics-informed ML surrogates for 10 major Indian urban jurisdictions:

| City / Metropolitan Region | Jurisdiction | Administrative Zones | Baseline LST | Model Artifact |
|---|---|---|---|---|
| **Pune** | PMRDA / PMC | 31 Zones | $33.0^\circ\text{C}$ | `pune_rf_model.joblib` |
| **Mumbai** | MMR / BMC | 43 Zones | $32.5^\circ\text{C}$ | `mumbai_rf_model.joblib` |
| **Delhi NCR** | MCD / NCR Grid | 26 Zones | $34.0^\circ\text{C}$ | `delhi_rf_model.joblib` |
| **Bengaluru** | BBMP / BMRDA | 18 Zones | $31.0^\circ\text{C}$ | `bengaluru_rf_model.joblib` |
| **Hyderabad** | GHMC / HMDA | 15 Zones | $33.5^\circ\text{C}$ | `hyderabad_rf_model.joblib` |
| **Ahmedabad** | AMC / AUDA | 14 Zones | $35.0^\circ\text{C}$ | `ahmedabad_rf_model.joblib` |
| **Chennai** | GCC / CMDA | 12 Zones | $33.0^\circ\text{C}$ | `chennai_rf_model.joblib` |
| **Kolkata** | KMC / KMDA | 10 Zones | $33.2^\circ\text{C}$ | `kolkata_rf_model.joblib` |
| **Jaipur** | JMC / JDA | 8 Zones | $35.5^\circ\text{C}$ | `jaipur_rf_model.joblib` |
| **Lucknow** | LMC / LDA | 9 Zones | $34.5^\circ\text{C}$ | `lucknow_rf_model.joblib` |

---

## 🔌 API Reference

### Health & AWS Service Status
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API status, ready cities, and service catalog. |
| `GET` | `/health` | Instant container health probe (`{"status": "ok"}`). |
| `GET` | `/ready` | Readiness check confirming ready city models & datasets. |
| `GET` | `/cities` | Lists all operational cities across India. |
| `GET` | `/aws/status` | Live AWS authentication status, caller identity, and region probe. |
| `GET` | `/storage/status` | Active storage backend (`LOCAL` vs `S3`), bucket, and local paths. |

### AWS Workflow & Dataset Ingestion
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/workflow/status/{city}` | Live dataset storage, Step Functions workflow progress, and heat metrics. |
| `POST` | `/workflow/trigger/{city}` | Triggers AWS Step Functions dataset processing pipeline for `{city}`. |
| `GET` | `/storage/download` | Securely streams S3 or local outputs (`zones`, `lst`, `ndvi`, `ndbi`). |

### Real-Time Telemetry & Simulation
| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/heatmap/{city}` | Retrieves processed ward GeoJSON FeatureCollection for `{city}`. |
| `GET` | `/telemetry/live/{city}` | Live satellite surface skin temp & 2m air temp via NASA & Open-Meteo. |
| `POST` | `/simulate` | Executes Physics-Informed ML simulation for specified zone IDs. |

#### Sample Simulation Request:
```json
{
  "city": "pune",
  "zone_ids": ["PUN-01", "PUN-02"],
  "delta_ndvi": 0.15,
  "delta_ndbi": -0.10
}
```

#### Sample Simulation Response:
```json
{
  "city": "pune",
  "delta_ndvi": 0.15,
  "delta_ndbi": -0.1,
  "results": [
    {
      "zone_id": "PUN-01",
      "original_lst": 36.68,
      "new_lst": 35.48,
      "lst_change": -1.20,
      "new_ndvi": 0.33,
      "new_ndbi": 0.22
    }
  ]
}
```

---

## 🔒 Security & Cost-Control Guarantees

### Security Auditing
* **Zero Hardcoded Secrets:** Strict enforcement across all codebase files. Credentials are never written to disk or logs.
* **Automated Log Redaction:** `StructuredJsonFormatter` masks AWS Access Keys (`AKIA...`), Secret Keys, and Bearer Tokens in all CloudWatch logs.
* **Strict Private S3:** All objects are uploaded with private ACLs and server-side KMS encryption. No public S3 URLs are ever exposed.
* **Secure Mediation:** The frontend accesses protected rasters and GeoJSON exclusively via authenticated backend proxy `/storage/download`.

### Cost Control & Resource Safety
* **GPU Instances Blocked:** `SageMakerTrainingConfig` enforces that any GPU instance type (`p2`, `p3`, `p4`, `p5`, `g4`, `g5`, `g6`, `inf`, `trn`) raises a `ValueError`.
* **CPU & Spot Optimization:** SageMaker jobs default to `ml.m5.large` with `use_spot_instances=True` and a hard 1800s timeout ($< \$0.002$ per run).
* **No Always-On Endpoints:** Models are packaged into `model.tar.gz` and evaluated in-process or in batch mode, avoiding persistent hosting charges (~$83/mo).
* **Bounded CloudWatch Retention:** Log groups are strictly configured with 14-to-30 day retention windows and only 3 essential alarms.
* **No Auto-Created Paid Infrastructure:** Cloud resources are never created automatically without explicit human authorization.

---

## 🧪 Testing & Verification

The test suite validates both local development mode and AWS integrations:

```bash
# Run all unit, mock, and integration tests
python -m pytest tests/ -v
```

### Test Suite Structure (98 Tests Total)
* **`tests/test_aws.py`**: AWS credentials validation, profile auth, IAM role auth, secret scanning (18 tests).
* **`tests/test_storage.py`**: Dual-mode storage adapter, S3 CRUD, CRS preservation, private ACL verification (20 tests).
* **`tests/test_lambda_validator.py`**: S3 event handling, file extension checks, duplicate event idempotency (12 tests).
* **`tests/test_step_functions.py`**: ASL state machine definition, retry/catch policies, runner handler (12 tests).
* **`tests/test_monitoring.py`**: CloudWatch JSON formatting, sensitive data redaction, alarm schemas (11 tests).
* **`tests/test_sagemaker.py`**: CPU instance constraints, GPU rejection, metadata versioning, training entry point (6 tests).
* **`tests/test_workflow_dashboard.py`**: Live workflow status endpoints, trigger APIs, secure downloads (7 tests).
* **`tests/test_process.py` & `tests/test_model.py`**: Satellite band math, grid clipping, physics monotonicity (12 tests).

---

## 🚀 Running Locally

### 1. Backend Setup
```bash
# Clone the repository and navigate to root
cd urban-IQ

# Create and activate Python virtual environment
python -m venv .venv
.venv\Scripts\activate    # Windows
# source .venv/bin/activate # Linux / macOS

# Install dependencies
pip install -r requirements.txt

# Start FastAPI backend
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Backend API will be live at `http://127.0.0.1:8000` with Swagger docs at `http://127.0.0.1:8000/docs`.

### 2. Frontend Setup
```bash
# In a separate terminal
cd urban-IQ/frontend

# Install dependencies
npm install

# Start Vite development server
npm run dev
```
Frontend Dashboard will be live at `http://127.0.0.1:5173`.

---

## ☁️ Connecting Real AWS Account (Optional)

When you are ready to connect a live AWS environment:

1. **Configure AWS CLI Credentials Locally**:
   ```bash
   aws configure --profile urban-iq-prod
   ```
2. **Configure `.env`**:
   ```ini
   URBAN_HEAT_STORAGE_BACKEND=S3
   URBAN_HEAT_S3_BUCKET=your-actual-s3-bucket-name
   AWS_REGION=ap-south-1
   AWS_PROFILE=urban-iq-prod
   ```
3. **Synchronize Local Datasets to S3**:
   ```bash
   python scripts/sync_datasets_to_s3.py --city pune
   ```
4. **Run Eligible SageMaker CPU Experiment**:
   - Open and run [sagemaker/sagemaker_cpu_experiment.ipynb](sagemaker/sagemaker_cpu_experiment.ipynb) locally or in Amazon SageMaker Studio.

---

## 📁 Repository Structure

```text
urban-IQ/
├── backend/                         # FastAPI Application Core
│   ├── main.py                      # REST endpoints, AWS status, workflow APIs, LRU Cache
│   └── models.py                    # Pydantic schemas for simulation requests/responses
├── lambda/                          # AWS Lambda Function Handlers
│   └── urban_iq_pipeline_runner/    # Container / script runner for Step Functions
├── monitoring/                      # CloudWatch Configuration & Alarms
│   └── cloudwatch_config.json       # Log groups, metrics, retention, and alarm rules
├── sagemaker/                       # Amazon SageMaker AI Integration
│   ├── README.md                    # Complete SageMaker deployment & cost guide
│   └── sagemaker_cpu_experiment.ipynb # Eligible CPU experimentation notebook
├── scripts/                         # Utilities & Experimentation
│   ├── sync_datasets_to_s3.py       # S3 dataset synchronization tool
│   └── sagemaker_cpu_experiment.py  # Standalone CPU training experiment runner
├── step_functions/                  # AWS Step Functions Standard Workflow
│   └── workflow_definition.json     # ASL state machine definition with retry/catch
├── src/urban_heat/                  # Core Geospatial & AWS Data Pipeline
│   ├── aws.py                       # Secure AWS authentication & credential validator
│   ├── storage.py                   # S3 and Local storage adapter
│   ├── lambda_validator.py          # urban-iq-s3-validator Lambda logic
│   ├── step_functions.py            # Step Functions execution manager & input builder
│   ├── monitoring.py                # CloudWatch JSON logging & secret redaction
│   ├── sagemaker_train.py           # SageMaker training container entry point
│   ├── sagemaker_integration.py     # SageMaker cost controller & artifact packager
│   ├── model.py                     # Physics-Informed ML model wrapper
│   ├── process.py                   # Raster processing, LST, NDVI, NDBI computation
│   └── acquire.py                   # STAC satellite imagery ingestion
├── tests/                           # Complete Test Suite (98 Tests)
│   ├── test_aws.py                  # AWS authentication & security tests
│   ├── test_storage.py              # S3 & Local storage adapter tests
│   ├── test_lambda_validator.py     # Lambda validation & deduplication tests
│   ├── test_step_functions.py       # Step Functions workflow tests
│   ├── test_monitoring.py           # CloudWatch logging & redaction tests
│   ├── test_sagemaker.py            # SageMaker CPU & cost-control tests
│   └── test_workflow_dashboard.py   # Dashboard API integration tests
├── frontend/                        # React 18 + Vite Operations Dashboard
│   ├── src/                         # MapLibre GIS canvas, Rails, Gauges, AWS status card
│   └── package.json                 # Frontend dependencies
├── Dockerfile                       # Python 3.12 production container specification
├── requirements.txt                 # Production Python dependencies
└── README.md                        # Complete System Architecture & Documentation
```

---

## 📄 License & Attribution
* **License:** MIT License
* **Satellite Data Attribution:**
  * Landsat-9 courtesy of the U.S. Geological Survey (USGS).
  * Sentinel-2 data courtesy of the European Space Agency (ESA).
  * Ingested via Microsoft Planetary Computer STAC API.
  * Live skin surface radiometry powered by NASA POWER API and Open-Meteo.
* **Geographical Scope:** 10 Major Metropolitan Municipal Corporations across India.
