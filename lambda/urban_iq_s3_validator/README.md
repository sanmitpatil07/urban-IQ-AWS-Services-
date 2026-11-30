# AWS Lambda: urban-iq-s3-validator

Lightweight Amazon S3 dataset validator and catalog registration function for the Urban-IQ satellite pipeline.

---

## 1. Architectural Role & Workflow

```
Amazon S3 Dataset Upload (e.g., .tif, .geojson, .json, .csv)
             │
             ▼
   S3:ObjectCreated Notification
             │
             ▼
    AWS Lambda (urban-iq-s3-validator)
   ┌─────────────────────────────────────────────────────────────┐
   │ 1. Validate File Extension (.tif, .geojson, .json, .csv)    │
   │ 2. Check Object Existence (HeadObject)                     │
   │ 3. Extract & Validate Metadata (city, sensor, date, etc.)  │
   │ 4. Duplicate Event Protection (ETag + version hash)        │
   │ 5. Register Dataset Catalog Entry                           │
   │ 6. Return Structured Status JSON                           │
   └─────────────────────────────────────────────────────────────┘
             │
             ▼
Downstream Processing Trigger / Registry
```

### Strict Serverless Constraints
- **Lightweight Execution:** Zero heavy geospatial C-extensions (NO GDAL, NO rasterio, NO torch, NO scikit-learn).
- **Execution Speed:** Sub-100ms execution latency with instant cold start (< 15 KB deployment package).
- **No Heavy Compute:** Large raster reprojecting, zonal statistics, and PINN model training are strictly delegated to EC2/ECS/Batch workers.

---

## 2. IAM Permission Requirements

### Lambda Execution Role Policy (`urban-iq-lambda-s3-validator-policy`)

Attach the following policy to the Lambda execution role:

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Sid": "CloudWatchLogsAccess",
      "Effect": "Allow",
      "Action": [
        "logs:CreateLogGroup",
        "logs:CreateLogStream",
        "logs:PutLogEvents"
      ],
      "Resource": "arn:aws:logs:*:*:log-group:/aws/lambda/urban-iq-s3-validator:*"
    },
    {
      "Sid": "S3ObjectReadAndRegistrationAccess",
      "Effect": "Allow",
      "Action": [
        "s3:GetObject",
        "s3:GetObjectVersion",
        "s3:GetObjectTagging",
        "s3:ListBucket"
      ],
      "Resource": [
        "arn:aws:s3:::<your-satellite-data-bucket>",
        "arn:aws:s3:::<your-satellite-data-bucket>/*"
      ]
    },
    {
      "Sid": "S3CatalogRegistryWriteAccess",
      "Effect": "Allow",
      "Action": [
        "s3:PutObject"
      ],
      "Resource": "arn:aws:s3:::<your-satellite-data-bucket>/urban-iq/registry/*"
    }
  ]
}
```

### S3 Bucket Notification Trust
Grant Amazon S3 permission to invoke the Lambda function:
```bash
aws lambda add-permission \
  --function-name urban-iq-s3-validator \
  --statement-id s3-event-trigger-permission \
  --action lambda:InvokeFunction \
  --principal s3.amazonaws.com \
  --source-arn arn:aws:s3:::<your-satellite-data-bucket>
```

---

## 3. Deployment Instructions

### Option A: Direct AWS CLI Deployment

```bash
# 1. Package handler into zip
cd lambda/urban_iq_s3_validator
zip -r function.zip handler.py

# 2. Create the Lambda Function
aws lambda create-function \
  --function-name urban-iq-s3-validator \
  --runtime python3.11 \
  --role arn:aws:iam::<ACCOUNT_ID>:role/urban-iq-lambda-execution-role \
  --handler handler.lambda_handler \
  --zip-file fileb://function.zip \
  --timeout 30 \
  --memory-size 256 \
  --environment "Variables={AWS_REGION=ap-south-1,LOG_LEVEL=INFO,URBAN_HEAT_PERSIST_REGISTRY=true}" \
  --region ap-south-1

# 3. Update existing code
aws lambda update-function-code \
  --function-name urban-iq-s3-validator \
  --zip-file fileb://function.zip \
  --region ap-south-1
```

### Option B: S3 Bucket Notification Trigger Setup

Configure S3 to publish `s3:ObjectCreated:*` notifications to the Lambda ARN:

```json
{
  "LambdaFunctionConfigurations": [
    {
      "Id": "UrbanIQS3ValidatorTrigger",
      "LambdaFunctionArn": "arn:aws:lambda:ap-south-1:<ACCOUNT_ID>:function:urban-iq-s3-validator",
      "Events": ["s3:ObjectCreated:*"],
      "Filter": {
        "Key": {
          "FilterRules": [
            {
              "Name": "prefix",
              "Value": "urban-iq/"
            }
          ]
        }
      }
    }
  ]
}
```

Apply to bucket:
```bash
aws s3api put-bucket-notification-configuration \
  --bucket <your-satellite-data-bucket> \
  --notification-configuration file://notification.json
```

---

## 4. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `AWS_REGION` | `ap-south-1` | AWS deployment region |
| `LOG_LEVEL` | `INFO` | Logger verbosity (`DEBUG`, `INFO`, `WARNING`, `ERROR`) |
| `URBAN_HEAT_PERSIST_REGISTRY` | `true` | Save registered dataset JSON entry under `urban-iq/registry/` |

---

## 5. Sample Invocations

Test locally or via AWS CLI:
```bash
aws lambda invoke \
  --function-name urban-iq-s3-validator \
  --payload file://sample_events/s3_valid_landsat_event.json \
  --cli-binary-format raw-in-base64-out \
  response.json
```
