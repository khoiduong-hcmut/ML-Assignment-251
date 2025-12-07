import numpy as np
import pandas as pd
import os
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split
from .config import FEATURES_DIR, RANDOM_STATE

class SafeCastTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, smoothing=10, default_value=0.5):
        self.smoothing = smoothing
        self.default_value = default_value
        self.mapping_ = {}
        self.global_mean_ = 0.5
        
    def fit(self, X, y):
        df_temp = pd.DataFrame({'ids': X, 'target': y})
        exploded = df_temp.explode('ids').dropna(subset=['ids'])
        self.global_mean_ = y.mean()
        stats = exploded.groupby('ids').agg(sum_target=('target', 'sum'), count=('target', 'count'))
        stats['score'] = (stats['sum_target'] + self.smoothing * self.global_mean_) / (stats['count'] + self.smoothing)
        self.mapping_ = stats['score'].to_dict()
        return self

    def transform(self, X):
        def get_score(id_list):
            if not isinstance(id_list, list) or len(id_list) == 0: return self.global_mean_
            scores = [self.mapping_.get(i, self.global_mean_) for i in id_list]
            return np.mean(scores) if scores else self.global_mean_
        return X.apply(get_score).values.reshape(-1, 1)

def prepare_features(raw_df):
    print("--- Processing Features ---")
    X = raw_df.drop(columns=['is_successful', 'averageRating', 'numVotes', 'tconst', 'originalTitle', 'genres'])
    y = raw_df['is_successful']

    # Fix NaNs for list cols
    X['casts_nconst'] = X['casts_nconst'].apply(lambda d: d if isinstance(d, list) else [])
    X['directors_nconst'] = X['directors_nconst'].apply(lambda d: d if isinstance(d, list) else [])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
    
    # Save to Parquet
    X_train.to_parquet(os.path.join(FEATURES_DIR, 'X_train.parquet'))
    X_test.to_parquet(os.path.join(FEATURES_DIR, 'X_test.parquet'))
    
    # y is Series, convert to Frame to save as parquet usually, or save as csv. Parquet handles Series ok in newer pandas but Frame is safer.
    y_train.to_frame(name='is_successful').to_parquet(os.path.join(FEATURES_DIR, 'y_train.parquet'))
    y_test.to_frame(name='is_successful').to_parquet(os.path.join(FEATURES_DIR, 'y_test.parquet'))
    
    print(f"Features saved to {FEATURES_DIR}")
    return X_train, X_test, y_train, y_test

def load_features():
    print("--- Loading Features from Disk ---")
    try:
        X_train = pd.read_parquet(os.path.join(FEATURES_DIR, 'X_train.parquet'))
        X_test = pd.read_parquet(os.path.join(FEATURES_DIR, 'X_test.parquet'))
        y_train = pd.read_parquet(os.path.join(FEATURES_DIR, 'y_train.parquet'))['is_successful']
        y_test = pd.read_parquet(os.path.join(FEATURES_DIR, 'y_test.parquet'))['is_successful']
        return X_train, X_test, y_train, y_test
    except FileNotFoundError:
        print("Features not found. Please run pipeline from start.")
        return None, None, None, None