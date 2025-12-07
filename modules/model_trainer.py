import time
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.decomposition import PCA
from sklearn.model_selection import RandomizedSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from .feature_engineering import SafeCastTargetEncoder
from .config import RANDOM_STATE

def get_pipeline_configs(scale_pos_weight):
    numeric_features = ['startYear', 'runtimeMinutes']
    categorical_features = ['primary_genre']

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), numeric_features),
            ('cat', Pipeline([('imputer', SimpleImputer(strategy='constant', fill_value='Unknown')), 
                              ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))]), categorical_features),
            ('cast_enc', SafeCastTargetEncoder(smoothing=10), 'casts_nconst'),
            ('dir_enc', SafeCastTargetEncoder(smoothing=5), 'directors_nconst')
        ], verbose_feature_names_out=False
    )

    configs = [
        {
            'name': 'Logistic Regression',
            'pipeline': Pipeline([
                ('preprocessor', preprocessor),
                ('pca', PCA(n_components=0.95)),
                ('classifier', LogisticRegression(class_weight='balanced', max_iter=1000, random_state=RANDOM_STATE))
            ]),
            'param_grid': {'classifier__C': [0.1, 1.0, 10.0]}
        },
        {
            'name': 'Linear SVM',
            'pipeline': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', CalibratedClassifierCV(LinearSVC(class_weight='balanced', dual=False, max_iter=10000, random_state=RANDOM_STATE)))
            ]),
            'param_grid': {'classifier__estimator__C': [0.1, 1.0]}
        },
        {
            'name': 'Random Forest',
            'pipeline': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', RandomForestClassifier(class_weight='balanced', n_jobs=-1, random_state=RANDOM_STATE))
            ]),
            'param_grid': {'classifier__n_estimators': [100, 200], 'classifier__max_depth': [10, 15]}
        },
        {
            'name': 'XGBoost',
            'pipeline': Pipeline([
                ('preprocessor', preprocessor),
                ('classifier', XGBClassifier(scale_pos_weight=scale_pos_weight, eval_metric='logloss', random_state=RANDOM_STATE, n_jobs=-1))
            ]),
            'param_grid': {'classifier__n_estimators': [100, 200], 'classifier__learning_rate': [0.05, 0.1]}
        }
    ]
    return configs

def train_models(X_train, y_train):
    print("--- Starting Training & Tuning ---")
    scale_pos_weight = np.sum(y_train == 0) / np.sum(y_train == 1)
    configs = get_pipeline_configs(scale_pos_weight)
    
    trained_models = {}
    
    for config in configs:
        print(f"▶ Training {config['name']}...")
        grid = RandomizedSearchCV(config['pipeline'], config['param_grid'], cv=3, scoring='f1', n_iter=5, n_jobs=-1, random_state=RANDOM_STATE, verbose=1)
        grid.fit(X_train, y_train)
        trained_models[config['name']] = grid.best_estimator_
        print(f"  Best CV F1: {grid.best_score_:.4f}")
        
    return trained_models