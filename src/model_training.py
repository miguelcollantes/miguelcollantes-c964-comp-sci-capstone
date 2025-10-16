"""
model_training.py:
defines ML models and training utils
"""

# imports Radom Forest ML algorithm
from sklearn.ensemble import RandomForestClassifier
import joblib  # pipeline data for external use
import pandas as pd


"""
-- model training --
"""


# function to train model
def train_model_random_forest(X_train, y_train):
    # instantiate Random Forest model
    model = RandomForestClassifier(
        n_estimators=100, max_depth=40, random_state=964)
    model.fit(X_train, y_train)
    return model


"""
-- model and data persistence utils --
"""


# function to save random forest model to disk
def save_model_random_forest(model, path="rf_model.pkl"):
    joblib.dump(model, path)


# function to load random forest model from disk
def load_model_random_forest(path="rf_model.pkl"):
    return joblib.load(path)


# function to save data frame to csv
def save_data_frame_csv(data_frame, csv_path):
    data_frame.to_csv(csv_path, index=False)


# function to load data frame as csv
def load_data_frame_csv(csv_path):
    return pd.read_csv(csv_path)
