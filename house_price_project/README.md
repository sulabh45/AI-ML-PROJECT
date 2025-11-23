# House Price Prediction — Example ML Project

This project contains a simple end-to-end example for house price prediction using scikit-learn.

Structure:
- data/house_prices.csv — synthetic dataset (1000 rows)
- src/ — data loading, training and prediction scripts
- models/ — where trained model will be saved
- app/ — small Flask app to serve predictions
- notebooks/ — starter Jupyter notebook

Quickstart (run locally):
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python src/train_model.py   # trains and saves model to models/house_model.joblib
python app/app.py           # starts a Flask API at http://0.0.0.0:5000
# example prediction (curl)
curl -X POST -H "Content-Type: application/json" -d '{"lot_area":1000, "num_rooms":3, "num_bathrooms":1, "age":20, "distance_to_center":5, "has_garage_score":1, "floor_area":120, "crime_rate":0.02}' http://localhost:5000/predict
```

Notes:
- The dataset is synthetic and for learning/demo purposes only.
- Feel free to replace `data/house_prices.csv` with your real dataset (same column names).
