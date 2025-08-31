from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
import mlflow
from mlflow import MlflowClient
from pprint import pprint

def generate_apple_sales_data_with_promo_adjustment(base_demand: int = 1000, n_rows: int = 5000):
    np.random.seed(9999)
    
    dates = [datetime.now() - timedelta(days=i) for i in range(n_rows)]
    dates.reverse()
    
    df = pd.DataFrame({
        "date": dates,
        "average_temperature": np.random.uniform(10, 35, n_rows),
        "rainfall": np.random.exponential(5, n_rows),
        "weekend": [(date.weekday() >= 5) * 1 for date in dates],
        "holiday": np.random.choice([0, 1], n_rows, p=[0.97, 0.03]),
        "price_per_kg": np.random.uniform(0.5, 3, n_rows),
        "month": [date.month for date in dates],
    })
    
    df["inflation_multiplier"] = 1 + (df["date"].dt.year - df["date"].dt.year.min()) * 0.03
    df["harvest_effect"] = np.sin(2 * np.pi * (df["month"] - 3) / 12) + np.sin(2 * np.pi * (df["month"] - 9) / 12)
    df["price_per_kg"] = df["price_per_kg"] - df["harvest_effect"] * 0.5
    
    peak_months = [4, 10]
    df["promo"] = np.where(
        df["month"].isin(peak_months),
        1,
        np.random.choice([0, 1], n_rows, p=[0.85, 0.15]),
    )
    
    base_price_effect = -df["price_per_kg"] * 50
    seasonality_effect = df["harvest_effect"] * 50
    promo_effect = df["promo"] * 200
    
    df["demand"] = (
        base_demand
        + base_price_effect
        + seasonality_effect
        + promo_effect
        + df["weekend"] * 300
        + np.random.normal(0, 50, n_rows)
    ) * df["inflation_multiplier"]
    
    df["previous_days_demand"] = df["demand"].shift(1)
    df["previous_days_demand"].bfill(inplace=True)
    
    df.drop(columns=["inflation_multiplier", "harvest_effect", "month"], inplace=True)
    
    return df

def main():
    # Initialize MLflow client and set tracking URI to local file system
    mlflow.set_tracking_uri("file:./mlruns")
    client = MlflowClient()
    
    # Search for existing experiments
    all_experiments = client.search_experiments()
    print("Existing experiments:")
    for exp in all_experiments:
        print(f"- {exp.name} (ID: {exp.experiment_id})")
    
    # Create Apple_Models experiment with tags
    experiment_description = (
        "This is the grocery forecasting project. "
        "This experiment contains the produce models for apples."
    )
    
    experiment_tags = {
        "project_name": "grocery-forecasting",
        "store_dept": "produce", 
        "team": "stores-ml",
        "project_quarter": "Q3-2023",
        "mlflow.note.content": experiment_description,
    }
    
    try:
        produce_apples_experiment = client.create_experiment(name="Apple_Models", tags=experiment_tags)
        print(f"Created new experiment: Apple_Models (ID: {produce_apples_experiment})")
    except:
        print("Experiment Apple_Models already exists")
    
    # Set the active experiment
    apple_experiment = mlflow.set_experiment("Apple_Models")
    
    # Generate synthetic data
    print("Generating synthetic apple sales data...")
    data = generate_apple_sales_data_with_promo_adjustment(base_demand=1_000, n_rows=1_000)
    print(f"Generated {len(data)} rows of data")
    print("Last 5 rows:")
    print(data.tail())
    
    # Prepare features and target
    X = data.drop(columns=["date", "demand"])
    y = data["demand"]
    
    # Split data
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Model parameters
    params = {
        "n_estimators": 100,
        "max_depth": 6,
        "min_samples_split": 10,
        "min_samples_leaf": 4,
        "bootstrap": True,
        "oob_score": False,
        "random_state": 888,
    }
    
    # Train model
    print("Training RandomForest model...")
    rf = RandomForestRegressor(**params)
    rf.fit(X_train, y_train)
    
    # Make predictions and calculate metrics
    y_pred = rf.predict(X_val)
    
    mae = mean_absolute_error(y_val, y_pred)
    mse = mean_squared_error(y_val, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_val, y_pred)
    
    metrics = {"mae": mae, "mse": mse, "rmse": rmse, "r2": r2}
    
    print("Model performance:")
    pprint(metrics)
    
    # Log to MLflow
    with mlflow.start_run(run_name="apples_rf_test") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(
            sk_model=rf, 
            input_example=X_val, 
            artifact_path="rf_apples"
        )
        
        print(f"\nModel logged to MLflow!")
        print(f"Run ID: {run.info.run_id}")
        print(f"Experiment: {apple_experiment.name}")

if __name__ == "__main__":
    main()










