# Amazon CloudWatch Monitoring Guide for Urban-IQ

Visibility, structured JSON logging, cost-controlled retention, and alarms for the Urban-IQ AWS architecture.

---

## 1. Structured JSON Log Schema

All services (`urban-iq-api`, `urban-iq-s3-validator`, `urban-iq-pipeline-runner`, `urban-iq-step-functions`) emit standardized JSON logs:

```json
{
  "timestamp": "2026-11-30T05:30:00.123456+00:00",
  "service_name": "urban-iq-pipeline-runner",
  "dataset_id": "LC09_L2SP_147047_20260415_02_T1_SR_B4.tif",
  "city": "pune",
  "stage": "PREPROCESSING",
  "execution_id": "exec-pune-landsat9-20260415-001",
  "status": "SUCCESS",
  "level": "INFO",
  "message": "Geospatial pipeline completed for pune (31 zones)",
  "duration_ms": 1420.5,
  "error_message": null
}
```

### Security & Sanitization
The `StructuredJsonFormatter` automatically detects and redacts:
- AWS Access Key IDs (`AKIA...`)
- `aws_secret_access_key` values
- `aws_session_token` credentials
- Bearer tokens and Authorization headers
- Passwords and secret parameters

---

## 2. Cost-Controlled Log Retention

By default, AWS CloudWatch log groups never expire, which causes indefinite storage costs. Urban-IQ specifies bounded retention periods:

| Log Group | Retention | Purpose |
| :--- | :--- | :--- |
| `/aws/lambda/urban-iq-s3-validator` | **14 Days** | S3 event notifications and metadata validation |
| `/aws/lambda/urban-iq-pipeline-runner` | **14 Days** | Geospatial calculations and task triggers |
| `/aws/vendedlogs/states/urban-iq-pipeline` | **30 Days** | Step Functions Standard Workflow execution history |
| `/urban-iq/application` | **14 Days** | FastAPI backend and data ingestion scripts |

### Applying Log Retention via AWS CLI
```bash
aws logs put-retention-policy --log-group-name "/aws/lambda/urban-iq-s3-validator" --retention-in-days 14 --region ap-south-1
aws logs put-retention-policy --log-group-name "/aws/lambda/urban-iq-pipeline-runner" --retention-in-days 14 --region ap-south-1
aws logs put-retention-policy --log-group-name "/aws/vendedlogs/states/urban-iq-pipeline" --retention-in-days 30 --region ap-south-1
aws logs put-retention-policy --log-group-name "/urban-iq/application" --retention-in-days 14 --region ap-south-1
```

---

## 3. Essential Alarms (Zero Custom Metric Cost)

To stay cost-effective and avoid paid custom metric proliferation, alarms rely directly on standard native AWS namespaces (`AWS/Lambda`, `AWS/States`):

| Alarm Name | Namespace / Metric | Threshold | Window | Action |
| :--- | :--- | :--- | :--- | :--- |
| **`UrbanIQ-Lambda-Validator-Errors`** | `AWS/Lambda` `Errors` | `>= 1` | 5 min | Notify operator of invalid files / auth failures |
| **`UrbanIQ-Lambda-Runner-Errors`** | `AWS/Lambda` `Errors` | `>= 1` | 5 min | Alert on geospatial calculation failures |
| **`UrbanIQ-StepFunctions-ExecutionsFailed`** | `AWS/States` `ExecutionsFailed` | `>= 1` | 5 min | Alert on workflow failure |
| **`UrbanIQ-Pipeline-HighDuration`** | `AWS/Lambda` `Duration` | `> 25000 ms` | 5 min | Alert on execution latency spikes |

### Deploying Alarms via AWS CLI
```bash
aws cloudwatch put-metric-alarm \
  --alarm-name "UrbanIQ-Lambda-Validator-Errors" \
  --namespace "AWS/Lambda" \
  --metric-name "Errors" \
  --dimensions Name=FunctionName,Value=urban-iq-s3-validator \
  --statistic Sum \
  --period 300 \
  --threshold 1.0 \
  --comparison-operator GreaterThanOrEqualToThreshold \
  --evaluation-periods 1 \
  --treat-missing-data notBreaching \
  --region ap-south-1

aws cloudwatch put-metric-alarm \
  --alarm-name "UrbanIQ-StepFunctions-ExecutionsFailed" \
  --namespace "AWS/States" \
  --metric-name "ExecutionsFailed" \
  --dimensions Name=StateMachineArn,Value="<STATE_MACHINE_ARN>" \
  --statistic Sum \
  --period 300 \
  --threshold 1.0 \
  --comparison-operator GreaterThanOrEqualToThreshold \
  --evaluation-periods 1 \
  --treat-missing-data notBreaching \
  --region ap-south-1
```

---

## 4. CloudWatch Logs Insights Queries

Use the AWS CloudWatch Console (`CloudWatch > Logs > Logs Insights`) to query structured logs:

### 1. View All Pipeline Failures with Error Diagnostics
```sql
fields @timestamp, service_name, city, dataset_id, stage, status, error_message
| filter status = "FAILURE" or level = "ERROR"
| sort @timestamp desc
| limit 50
```

### 2. Track Execution Lifecycles Across Services
```sql
fields @timestamp, service_name, stage, status, message, duration_ms
| filter execution_id = "exec-pune-landsat9-20260415-001"
| sort @timestamp asc
```

### 3. Processing Duration and Performance by City
```sql
stats count(*) as Invocations, avg(duration_ms) as AvgDuration, p95(duration_ms) as P95Duration by city
| filter status = "SUCCESS" and ispresent(city)
| sort AvgDuration desc
```

---

## 5. AWS Console Verification Instructions

### Step 1: Verify Log Groups and Retention
1. Open the [AWS CloudWatch Console](https://console.aws.amazon.com/cloudwatch).
2. In the navigation pane, choose **Logs** > **Log groups**.
3. In the search box, filter by `/urban-iq` or `/aws/lambda/urban-iq`.
4. Verify the **Retention** column displays `14 days` or `30 days` (confirming cost-control compliance).

### Step 2: Verify Alarms
1. Choose **Alarms** > **All alarms**.
2. Confirm the 4 alarms (`UrbanIQ-Lambda-Validator-Errors`, `UrbanIQ-Lambda-Runner-Errors`, `UrbanIQ-StepFunctions-ExecutionsFailed`, `UrbanIQ-Pipeline-HighDuration`) display status **OK** (green).

### Step 3: Verify Metrics
1. Choose **Metrics** > **All metrics**.
2. Select `AWS/Lambda` > `By Function Name` to see `Invocations`, `Errors`, and `Duration` for `urban-iq-s3-validator` and `urban-iq-pipeline-runner`.
3. Select `AWS/States` > `By State Machine ARN` to see `ExecutionsSucceeded` and `ExecutionsFailed`.
