# Urban-IQ Amazon SageMaker AI ML Integration Guide

This guide details the integration of Urban-IQ's Physics-Informed Neural Networks (PINN) and monotonic machine learning models with **Amazon SageMaker AI** for optional cloud-based training, experimentation, and artifact management.

---

## 1. Architecture & Model Overview

Urban-IQ trains models to predict **Land Surface Temperature (LST)** from satellite multispectral indices while strictly preserving thermodynamic physics priors:

1. $\frac{\partial \text{LST}}{\partial \text{NDVI}} \le 0$: Evapotranspiration cooling constraint.
2. $\frac{\partial \text{LST}}{\partial \text{NDBI}} \ge 0$: Impervious/built-up concrete heat trapping constraint.

### Supported Architectures
| Model Type | Architecture | Framework | Monotonicity Enforcement | Recommended SageMaker Container |
| :--- | :--- | :--- | :--- | :--- |
| **`hgbr`** (Default) | HistGradientBoostingRegressor | Scikit-Learn | Native tree constraint (`monotonic_cst=[-1, 1, 0]`) | `sagemaker-scikit-learn:1.2-1-cpu-py3` |
| **`pinn`** | PhysicsInformedMLP (64-64-32) | PyTorch | Differentiable loss penalty $\lambda_{\text{phys}} \cdot L_{\text{phys}}$ | `pytorch-training:2.1.0-cpu-py310` |
| **`rf`** | RandomForestRegressor | Scikit-Learn | Baseline unconstrained ensemble | `sagemaker-scikit-learn:1.2-1-cpu-py3` |

---

## 2. SageMaker-Compatible Training Entry Point

The entry point [sagemaker_train.py](file:///c:/Users/Sanmit/Desktop/urban%20IQ%20(AWS%20Services)/urban-IQ/src/urban_heat/sagemaker_train.py) implements the standard SageMaker execution contract:

- **Input Channel (`SM_CHANNEL_TRAIN`)**: Reads datasets from `/opt/ml/input/data/train` (`.geojson`, `.csv`, `.parquet`).
- **Model Output (`SM_MODEL_DIR`)**: Writes model artifacts (`model.joblib` or `model.pt`) and `model_metadata.json` to `/opt/ml/model`.
- **Output Data (`SM_OUTPUT_DATA_DIR`)**: Writes `evaluation.json` to `/opt/ml/output/data`.

### CLI Hyperparameter Flags
```bash
python -m urban_heat.sagemaker_train \
  --city pune \
  --model-type hgbr \
  --feature-mode relative_spatial \
  --model-dir /opt/ml/model \
  --train /opt/ml/input/data/train
```

---

## 3. Running a Small Eligible CPU Experiment

### Option A: Local CPU Simulation (Zero AWS Cost)
Run the automated end-to-end simulation workflow on your workstation:
```bash
# Train HGBR with monotonic constraints
python scripts/sagemaker_cpu_experiment.py --city pune --model-type hgbr

# Train Random Forest baseline
python scripts/sagemaker_cpu_experiment.py --city pune --model-type rf
```

### Option B: SageMaker Cloud Training Job via Python SDK
Execute within an Amazon SageMaker Studio notebook or local notebook using AWS credentials:

```python
import sagemaker
from sagemaker.sklearn import SKLearn

# 1. Initialize SageMaker Session
session = sagemaker.Session()
role = sagemaker.get_execution_role()
bucket = "urban-iq-satellite-data"

# 2. Stage dataset to S3
train_s3_uri = session.upload_data(
    path="data/pune/processed/pune_zones.geojson",
    bucket=bucket,
    key_prefix="urban-iq/pune/sagemaker/input/train"
)

# 3. Configure lightweight CPU Estimator (Strictly no GPU)
sklearn_estimator = SKLearn(
    entry_point="src/urban_heat/sagemaker_train.py",
    role=role,
    instance_count=1,
    instance_type="ml.m5.large",       # Eligible lightweight CPU
    framework_version="1.2-1",
    py_version="py3",
    hyperparameters={
        "city": "pune",
        "model-type": "hgbr",
        "feature-mode": "relative_spatial",
    },
    use_spot_instances=True,            # Save ~60-70% on compute
    max_run=1800,                       # Hard cap at 30 minutes
    max_wait=3600,
)

# 4. Fit Estimator on S3 Channel
sklearn_estimator.fit({"train": train_s3_uri})
```

---

## 4. Model Version Metadata Schema

Every training run produces a `model_metadata.json` packaged with the artifact:

```json
{
  "model_version": "2.4.0",
  "city": "pune",
  "model_type": "hgbr",
  "feature_names": ["ndvi", "ndbi", "dist_center_km"],
  "input_schema": {
    "features": [
      {"name": "ndvi", "type": "float32", "range": "[-1.0, 1.0]", "physics_constraint": "dLST/dNDVI <= 0"},
      {"name": "ndbi", "type": "float32", "range": "[-1.0, 1.0]", "physics_constraint": "dLST/dNDBI >= 0"},
      {"name": "dist_center_km", "type": "float32", "range": "[0.0, inf)"}
    ],
    "target": {"name": "lst", "type": "float32", "unit": "celsius"}
  },
  "evaluation_metrics": {
    "rmse": 0.985,
    "r2": 0.5516,
    "physics_loss_term": 0.0,
    "physics_consistency_score_pct": 100.0,
    "ndvi_monotonicity_violation_pct": 0.0,
    "ndbi_monotonicity_violation_pct": 0.0
  },
  "runtime_environment": {
    "framework": "scikit-learn",
    "compute_device": "cpu",
    "sagemaker_compatible": true
  }
}
```

---

## 5. Resource Cost Identification & Guardrails

To prevent unexpected AWS bills, review this cost analysis:

### Resources That Generate Charges
1. **SageMaker Real-Time Hosting Endpoints (HIGH RISK — PROHIBITED)**:
   - Deploying `estimator.deploy(instance_type="ml.m5.large")` starts a **24/7 always-on EC2 instance** that charges continuously (~**$83.00/month**).
   - **Guardrail**: Urban-IQ **prohibits** always-on real-time endpoints. Use offline local inference or SageMaker Serverless Inference ($0 idle cost) instead.
2. **GPU Training Instances (HIGH RISK — PROHIBITED)**:
   - GPU instances (`ml.g4dn.xlarge`, `ml.p3.2xlarge`) cost $0.736 to $3.825/hour.
   - **Guardrail**: Urban-IQ code enforces `instance_type="ml.m5.large"` (CPU) and raises a `ValueError` if a GPU instance type is configured.
3. **Training Job Compute**:
   - `ml.m5.large` on On-Demand: ~$0.115/hour.
   - `ml.m5.large` on Managed Spot: ~$0.035/hour (~$0.001 per 2-minute training job).
4. **S3 Artifact Storage**:
   - Packaged `model.tar.gz` is ~70 KB ($0.023/GB/month = negligible fractions of a cent).
5. **SageMaker Studio Notebook**:
   - If using a Studio notebook app, ensure the instance is shut down when idle.

### Recommended Teardown Verification
After experimenting, verify in the AWS Console:
- **SageMaker > Endpoints**: Confirm 0 active endpoints.
- **SageMaker > Training jobs**: Confirm jobs have terminated with `Completed` or `Stopped`.
- **SageMaker > Notebook instances**: Confirm notebooks are `Stopped`.
