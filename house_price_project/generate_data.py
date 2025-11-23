from sklearn.datasets import make_regression
import pandas as pd
import numpy as np
X, y = make_regression(n_samples=1000, n_features=8, noise=20, random_state=42)
# make some features more 'house-like'
df = pd.DataFrame(X, columns=[
    "lot_area", "num_rooms", "num_bathrooms", "age", "distance_to_center", "has_garage_score", "floor_area", "crime_rate"
])
# scale and shift to reasonable ranges
df['lot_area'] = (df['lot_area'] - df['lot_area'].min())/(df['lot_area'].max()-df['lot_area'].min())*10000 + 200
df['num_rooms'] = ((df['num_rooms'] - df['num_rooms'].min())/(df['num_rooms'].max()-df['num_rooms'].min())*6 + 1).round().astype(int)
df['num_bathrooms'] = ((df['num_bathrooms'] - df['num_bathrooms'].min())/(df['num_bathrooms'].max()-df['num_bathrooms'].min())*3 + 1).round(0).astype(int)
df['age'] = (np.abs(df['age']) % 100).astype(int)
df['distance_to_center'] = (np.abs(df['distance_to_center']) % 50)
df['has_garage_score'] = (df['has_garage_score'] > 0).astype(int)
df['floor_area'] = (df['floor_area'] - df['floor_area'].min())/(df['floor_area'].max()-df['floor_area'].min())*400 + 20
df['crime_rate'] = (np.abs(df['crime_rate']) % 100)/100.0
df['price'] = (y - y.min())/(y.max()-y.min())*500000 + 20000
df.to_csv('data/house_prices.csv', index=False)
print('Wrote data/house_prices.csv with', len(df), 'rows')