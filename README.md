# Apple Demand Forecasting ML Demo

This project trains a machine learning model to predict apple sales demand based on weather, pricing, and promotional data. It demonstrates a complete MLOps workflow using MLflow for experiment tracking and model serving.

## System Architecture

```mermaid
graph TD
    A[Synthetic Data Generator] --> B[Feature Engineering]
    B --> C[RandomForest Training]
    C --> D[Model Evaluation]
    D --> E[MLflow Tracking]
    E --> F[Model Artifacts]
    F --> G[MLflow Serving Engine]
    G --> H[REST API :5000]
    
    I[Client Request] --> H
    H --> J[Prediction Response]
    
    subgraph "Training Pipeline"
        A
        B
        C
        D
        E
    end
    
    subgraph "MLflow Storage"
        F
    end
    
    subgraph "Inference Pipeline"
        G
        H
    end
    
    subgraph "Input Features"
        K[Temperature<br/>Rainfall<br/>Weekend Flag<br/>Holiday Flag<br/>Price per KG<br/>Promotion Flag<br/>Previous Demand]
    end
    
    K --> I
```

## What This Does

1. **Generates synthetic data** - Creates realistic apple sales data with weather, pricing, and seasonal patterns
2. **Trains a model** - Uses RandomForest to predict daily apple demand 
3. **Tracks experiments** - Logs model parameters, metrics, and artifacts with MLflow
4. **Serves predictions** - Provides a REST API for real-time demand forecasting

## Usage

### 1. Train Model
```bash
docker-compose up ml-training
```

### 2. Start Inference Server  
```bash
docker-compose up inference-server
```

### 3. Test Predictions
```bash
python test_inference.py
```

**Expected output from training:**
```
Model logged to MLflow!
Run ID: [some-run-id]
Experiment: Apple_Models
```

**Expected output from testing:**
```
Prediction: {'predictions': [998.22]}
```

This prediction means the model forecasts **998 apples will be sold** based on the input conditions (25°C temperature, 3.2mm rainfall, weekday, no holiday, $1.50/kg price, no promotion, and 1200 apples sold the previous day).

## How It Works

- **Input**: Weather data (temperature, rainfall), pricing (price_per_kg), calendar info (weekend, holiday), promotions, and previous demand
- **Output**: Predicted apple demand for the next day
- **Model**: RandomForest trained on 1000 days of synthetic data with realistic seasonal patterns

## API Usage

```bash
curl -X POST http://localhost:5000/invocations \
  -H "Content-Type: application/json" \
  -d '{
    "dataframe_split": {
      "columns": ["average_temperature", "rainfall", "weekend", "holiday", "price_per_kg", "promo", "previous_days_demand"],
      "data": [[25.0, 3.2, 0, 0, 1.5, 0, 1200.0]]
    }
  }'
```

## Project Files

```
ml_demo/
├── mlruns/                  # MLflow's local storage
├── train_model.py           # Model training script
├── test_inference.py        # API testing script  
├── docker-compose.yml       # Container orchestration
├── Dockerfile               # Container setup
└── requirements.txt         # Python dependencies
```




