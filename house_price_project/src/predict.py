"""src/predict.py
Load trained model and provide a predict function.
"""
import joblib
import pandas as pd
MODEL_PATH = 'models/house_model.joblib'

def load_model(path=MODEL_PATH):
    return joblib.load(path)

def predict(model, X):
    # X: pandas DataFrame or 2D array
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame([X])
    return model.predict(X)
