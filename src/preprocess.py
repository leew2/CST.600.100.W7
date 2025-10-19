from sklearn.model_selection import train_test_split
from scipy import stats
from data_load import load_data
from model import model_handler
import numpy as np

def preprocess_data():
    X, y = load_data()
    print("Preprocessing Data Summary:")
    data_summary(X, y)

    X, y = remove_missing_values(X, y)
    X, y = remove_outliers(X, y)
    X = normalize_data(X)
    y = encode_labels(y)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print("-"*50+"\nPostprocessed Data Summary:")
    data_summary(X, y)

    eval = model_handler(x_train=X_train, y_train=y_train, x_test=X_test, y_test=y_test)
    return eval

# End of preprocess_data function -----------------------------------------------------------------------

def data_summary(x, y):
    print(f"{x}\n{y}\nData shape: {np.asarray(x).shape}, Labels shape: {np.asarray(y).shape}"+ "\n"+"-"*50)

def remove_outliers(X, y):
    z_scores = np.abs(stats.zscore(X))
    filtered_entries = (z_scores < 3).all(axis=1)
    X_filtered = X[filtered_entries]
    y_filtered = y[filtered_entries]
    print(f"Removed {len(X) - len(X_filtered)} outliers.")
    return X_filtered, y_filtered

def normalize_data(X):
    X_normalized = (X - np.mean(X, axis=0)) / np.std(X, axis=0)
    return X_normalized

def encode_labels(y):
    unique_labels = np.unique(y)
    label_mapping = {label: idx for idx, label in enumerate(unique_labels)}
    y_encoded = y.map(label_mapping)
    return y_encoded

def remove_missing_values(X, y):
    mask = ~X.isnull().any(axis=1)
    X_cleaned = X[mask]
    y_cleaned = y[mask]
    return X_cleaned, y_cleaned

def split_data(X, y, test_size=0.2):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
    return X_train, X_test, y_train, y_test


