"""src/train_model.py
Train a simple RandomForestRegressor and save model to models/house_model.joblib
"""
import os
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from src.data_prep import load_data, split_features_target

def train_and_save(model_path='models/house_model.joblib'):
    os.makedirs('models', exist_ok=True)
    df = load_data()
    X_train, X_test, y_train, y_test = split_features_target(df)
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    print('R2:', r2_score(y_test, preds))
    print('RMSE:', mean_squared_error(y_test, preds, squared=False))
    joblib.dump(model, model_path)
    print('Saved model to', model_path)

if __name__ == '__main__':
    train_and_save()
