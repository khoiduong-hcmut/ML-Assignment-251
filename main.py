import os
import sys
import argparse
from modules.data_loader import download_imdb_data, build_raw_dataset
from modules.eda import perform_eda
from modules.feature_engineering import prepare_features, load_features
from modules.model_trainer import train_models
from modules.evaluation import evaluate_models
from modules.config import FEATURES_DIR

def main():
    print("==========================================")
    print("   IMDB SUCCESS PREDICTION PIPELINE")
    print("==========================================\n")

    # --- CẤU HÌNH ---
    # Đặt là True nếu bạn muốn ÉP BUỘC tạo lại features dù file đã tồn tại
    FORCE_UPDATE = False 

    # Danh sách các file features bắt buộc phải có
    required_files = ['X_train.parquet', 'X_test.parquet', 'y_train.parquet', 'y_test.parquet']
    features_exist = all(os.path.exists(os.path.join(FEATURES_DIR, f)) for f in required_files)

    # Step 1: Download & Load Data
    download_imdb_data()
    raw_df = build_raw_dataset()

    # Step 2: EDA
    perform_eda(raw_df)

    # Step 3: Feature Engineering
    print("\n--- Step 3: Feature Engineering ---")
    
    if features_exist and not FORCE_UPDATE:
        print(">> Cache detected: Loading features from disk (skipping computation)...")
        try:
            X_train, X_test, y_train, y_test = load_features()
        except Exception as e:
            print(f">> Error loading cache ({e}). Fallback to creating new features.")
            X_train, X_test, y_train, y_test = prepare_features(raw_df)
    else:
        if FORCE_UPDATE:
            print(">> Force Update enabled. Re-calculating features...")
        else:
            print(">> Features not found. Calculating for the first time...")
            
        X_train, X_test, y_train, y_test = prepare_features(raw_df)
    
    # Giải phóng bộ nhớ raw_df vì không dùng nữa
    del raw_df

    # Step 4: Training
    trained_models = train_models(X_train, y_train)

    # Step 5: Evaluation & Reporting
    results = evaluate_models(trained_models, X_train, y_train, X_test, y_test)
    
    print("\nFinal Results Summary:")
    print(results)
    print("\nPipeline Completed Successfully! Check /reports folder.")

if __name__ == "__main__":
    main()