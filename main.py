"""
FaultSense: Predictive Maintenance System
Main Pipeline Script

nyoba nyoba seluruh pipeline dari data loading hingga model saving
"""

import sys
import os

# Tambahkan src ke path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from data_preprocessing import (
    load_data,
    exploratory_data_analysis,
    preprocess_data,
    split_data,
    apply_smote,
    prepare_multiclass_data
)

from train_model import (
    train_baseline_models,
    train_binary_model,
    train_multiclass_model,
    save_models,
    predict_cascade
)


def main():
    """
    Main pipeline untuk FaultSense
    """
    print("\n" + "=" * 60)
    print("🚀 FAULTSENSE: PREDICTIVE MAINTENANCE SYSTEM")
    print("=" * 60)
    print("Cascade Random Forest untuk Predictive Maintenance")
    print("=" * 60)

    # ========================================
    # FASE 1: DATA PROCESSING
    # ========================================

    # 1. Load Data
    data_path = os.path.join('data', 'ai4i2020.csv')
    df = load_data(data_path)

    # 2. Exploratory Data Analysis
    exploratory_data_analysis(df, save_plots=True)

    # 3. Preprocessing
    df_processed, scaler, label_encoder = preprocess_data(df)

    # 4. Train-Test Split
    X_train, X_test, y_train, y_test = split_data(df_processed, test_size=0.2, random_state=42)

    # 5. Apply SMOTE (hanya pada training set)
    X_train_smote, y_train_smote = apply_smote(X_train, y_train, random_state=42)

    # 6. Baseline Models (opsional - untuk perbandingan)
    print("\n" + "=" * 60)
    print("BASELINE MODELS COMPARISON")
    print("=" * 60)
    print("Melatih baseline models untuk perbandingan...")
    baseline_results = train_baseline_models(X_train_smote, X_test, y_train_smote, y_test)

    # ========================================
    # FASE 2: CASCADE MODELING
    # ========================================

    # 7. Model 1: Binary Classification (Normal vs Failure)
    print("\n" + "=" * 60)
    print("TRAINING CASCADE MODEL - STAGE 1")
    print("=" * 60)
    model_binary, metrics_binary = train_binary_model(
        X_train_smote, X_test, y_train_smote, y_test,
        use_tuning=False  # Set True untuk hyperparameter tuning
    )

    # 8. Prepare Multiclass Data (hanya failure cases)
    X_train_multi, y_train_multi = prepare_multiclass_data(df_processed, X_train, y_train)

    # Untuk test set multiclass, kita perlu filter failure cases
    failure_test_indices = y_test[y_test == 1].index
    X_test_multi = X_test.loc[failure_test_indices]

    # Buat label multiclass untuk test set
    failure_types = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    y_test_multi = []
    for idx in failure_test_indices:
        for i, ft in enumerate(failure_types):
            if df_processed.loc[idx, ft] == 1:
                y_test_multi.append(i)
                break

    import pandas as pd
    y_test_multi = pd.Series(y_test_multi, index=failure_test_indices)

    # 9. Model 2: Multiclass Classification (Failure Types)
    print("\n" + "=" * 60)
    print("TRAINING CASCADE MODEL - STAGE 2")
    print("=" * 60)
    model_multiclass, metrics_multiclass = train_multiclass_model(
        X_train_multi, y_train_multi, X_test_multi, y_test_multi,
        use_tuning=False  # Set True untuk hyperparameter tuning
    )

    # 10. Save Models
    save_models(model_binary, model_multiclass, scaler, label_encoder, save_dir='models')

    # ========================================
    # DEMO PREDICTION
    # ========================================
    print("\n" + "=" * 60)
    print("DEMO: CASCADE PREDICTION")
    print("=" * 60)

    # Contoh data input
    sample_input = {
        'Type': 'M',
        'Air temperature [K]': 300.0,
        'Process temperature [K]': 310.0,
        'Rotational speed [rpm]': 1500,
        'Torque [Nm]': 40.0,
        'Tool wear [min]': 100
    }

    print("\n📥 Input Data:")
    for key, value in sample_input.items():
        print(f"  {key}: {value}")

    # Prediksi
    prediction = predict_cascade(sample_input, model_binary, model_multiclass, scaler, label_encoder)

    print("\n📤 Prediction Result:")
    print(f"  Is Failure: {prediction['is_failure']}")
    print(f"  Failure Probability: {prediction['failure_probability']:.4f}")

    if prediction['is_failure']:
        print(f"  Failure Type: {prediction['failure_type']}")
        print(f"  Failure Type Probabilities:")
        for ft, prob in prediction['failure_type_probabilities'].items():
            print(f"    {ft}: {prob:.4f}")
    else:
        print("  Status: Normal (No Failure Detected)")

    # ========================================
    # SUMMARY
    # ========================================
    print("\n" + "=" * 60)
    print("✅ PIPELINE SELESAI")
    print("=" * 60)
    print("\n📊 Summary:")
    print(f"  Binary Model Accuracy: {metrics_binary['accuracy']:.4f}")
    print(f"  Binary Model F1 Score: {metrics_binary['f1_score']:.4f}")
    print(f"  Binary Model ROC-AUC: {metrics_binary['roc_auc']:.4f}")
    print(f"\n  Multiclass Model Accuracy: {metrics_multiclass['accuracy']:.4f}")
    print(f"  Multiclass Model F1 Macro: {metrics_multiclass['f1_macro']:.4f}")

    print("\n💾 Models disimpan di folder: models/")
    print("  - model_binary.pkl")
    print("  - model_multiclass.pkl")
    print("  - scaler.pkl")
    print("  - label_encoder.pkl")

    print("\n📊 Visualisasi disimpan di folder: assets/")
    print("  - eda_overview.png")
    print("  - correlation_heatmap.png")
    print("  - confusion_matrix_binary.png")
    print("  - confusion_matrix_multiclass.png")

    print("\n" + "=" * 60)
    print("🎉 FaultSense siap digunakan!")
    print("=" * 60)


if __name__ == "__main__":
    main()
