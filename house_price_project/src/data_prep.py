"""src/data_prep.py
Simple data loading and preprocessing functions.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(path='data/house_prices.csv'):
    df = pd.read_csv(path)
    return df

def split_features_target(df, target='price', test_size=0.2, random_state=42):
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

if __name__ == '__main__':
    df = load_data()
    X_train, X_test, y_train, y_test = split_features_target(df)
    print('Train size:', len(X_train), 'Test size:', len(X_test))
