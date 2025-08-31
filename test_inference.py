import requests

# MLflow's default serving format
data = {
    "dataframe_split": {
        "columns": ["average_temperature", "rainfall", "weekend", "holiday", "price_per_kg", "promo", "previous_days_demand"],
        "data": [[25.0, 3.2, 0, 0, 1.5, 0, 1200.0]]
    }
}

response = requests.post("http://localhost:5000/invocations", json=data)
print(f"Prediction: {response.json()}")