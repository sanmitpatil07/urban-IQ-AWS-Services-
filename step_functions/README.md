# AWS Step Functions: Urban-IQ Processing Orchestration

Standard Workflow state machine coordinating satellite dataset validation and Urban-IQ geospatial processing.

---

## 1. Workflow Architecture & States

```
                 [ Receive Processing Request ]
                               │
                               ▼
               [ Validate Request Parameters ]
                               │
              ┌────────────────┴────────────────┐
       (Valid Params)                   (Invalid Params)
              │                                 │
              ▼                                 ▼
   [ Format Validator Event ]      [ Fail: InvalidRequestParameters ]
              │
              ▼
   [ Invoke S3 Validator ]
   (urban-iq-s3-validator)
              │
              ├──────(Transient Failure)──► [ Retry (Backoff 2.0) ]
              │
              ▼
   [ Check Validation Status ]
              │
              ├──────(Validation Failed)──► [ Fail: DatasetValidationFailed ]
              │
              ▼
   [ Register Dataset Request ]
   (Record Status: PROCESSING_REGISTERED)
              │
              ▼
   [ Trigger Geospatial Processing ]
   (urban-iq-pipeline-runner)
              │
              ├──────(Transient Failure)──► [ Retry (Backoff 2.0) ]
              ├──────(Fatal Failure)──────► [ Fail: GeospatialProcessingFailed ]
              │
              ▼
   [ Verify Processing Completion ]
              │
              ▼
   [ Save Output References ]
   (GeoJSON zones, LST, NDVI, NDBI rasters)
              │
              ▼
   [ Succeed: ProcessingSucceeded ]
```

---

## 2. Key Architecture Principles

1. **Standard Workflow Model:** Provides a permanent, audited execution history for every satellite scene processed (up to 90 days retention with full step-by-step state inputs and outputs).
2. **Preservation of Geospatial Calculation Engine:** The actual LST, NDVI, NDBI, and thermodynamic hotspot computations remain in `src/urban_heat/process.py`, triggered by the configurable integration runner rather than stripped down into Lambda.
3. **Transient Failure Recovery & Retries:**
   - Both Lambda tasks configure retries on `Lambda.ServiceException`, `Lambda.AWSLambdaException`, `Lambda.SdkClientException`, and `Lambda.TooManyRequestsException` with exponential backoff.
4. **Duplicate Request Protection (Idempotency):**
   - Step Functions Standard Workflows guarantee that executions with identical names within 90 days are treated idempotently.
   - `urban-iq-s3-validator` additionally verifies S3 ETag fingerprints.
5. **Strict Completion Rule:** A workflow is NEVER marked successful until `VerifyProcessingCompletion` explicitly confirms the downstream geospatial pipeline finished with HTTP 200 and `status: "COMPLETED"`.

---

## 3. IAM Execution Role Requirements

### Step Functions Trust Policy (`iam/step_functions_trust_policy.json`)
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Principal": {
        "Service": "states.amazonaws.com"
      },
      "Action": "sts:AssumeRole"
    }
  ]
}
```

### Step Functions Execution Policy (`iam/step_functions_execution_policy.json`)
```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "LambdaTaskInvocation",
      "Effect": "Allow",
      "Action": ["lambda:InvokeFunction"],
      "Resource": [
        "arn:aws:lambda:ap-south-1:*:function:urban-iq-s3-validator*",
        "arn:aws:lambda:ap-south-1:*:function:urban-iq-pipeline-runner*"
      ]
    },
    {
      "Sid": "CloudWatchLogsAndXRayTracing",
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogDelivery",
        "logs:GetLogDelivery",
        "logs:UpdateLogDelivery",
        "logs:DeleteLogDelivery",
        "logs:ListLogDeliveries",
        "logs:PutResourcePolicy",
        "logs:DescribeResourcePolicies",
        "logs:DescribeLogGroups",
        "xray:PutTraceSegments",
        "xray:PutTelemetryRecords",
        "xray:GetSamplingRules",
        "xray:GetSamplingTargets"
      ],
      "Resource": "*"
    }
  ]
}
```

---

## 4. Deployment Instructions

```bash
# 1. Substitute target Lambda ARNs into the Amazon States Language definition:
python -c "
from urban_heat.step_functions import render_asl_definition
rendered = render_asl_definition(
    validator_lambda_arn='arn:aws:lambda:ap-south-1:<ACCOUNT_ID>:function:urban-iq-s3-validator',
    runner_lambda_arn='arn:aws:lambda:ap-south-1:<ACCOUNT_ID>:function:urban-iq-pipeline-runner'
)
with open('step_functions/asl/state_machine.rendered.json', 'w') as f:
    f.write(rendered)
"

# 2. Deploy the State Machine via AWS CLI:
aws stepfunctions create-state-machine \
  --name "UrbanIQ-Dataset-Processing-Pipeline" \
  --definition file://step_functions/asl/state_machine.rendered.json \
  --role-arn "arn:aws:iam::<ACCOUNT_ID>:role/UrbanIQStepFunctionsExecutionRole" \
  --type STANDARD \
  --logging-configuration "level=ALL,includeExecutionData=true,destinations=[{cloudWatchLogsLogGroup={logGroupArn=\"arn:aws:logs:ap-south-1:<ACCOUNT_ID>:log-group:/aws/vendedlogs/states/urban-iq-pipeline:*\"}}]" \
  --region ap-south-1
```

---

## 5. Live Execution Verification

```bash
# Start an execution:
aws stepfunctions start-execution \
  --state-machine-arn "arn:aws:states:ap-south-1:<ACCOUNT_ID>:stateMachine:UrbanIQ-Dataset-Processing-Pipeline" \
  --name "exec-pune-landsat9-20260415-001" \
  --input file://step_functions/sample_inputs/valid_execution_input.json \
  --region ap-south-1

# Check execution progress:
aws stepfunctions describe-execution \
  --execution-arn "<EXECUTION_ARN>" \
  --region ap-south-1

# View execution step history:
aws stepfunctions get-execution-history \
  --execution-arn "<EXECUTION_ARN>" \
  --region ap-south-1
```
