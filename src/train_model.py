"""
Model Training Module untuk FaultSense
Berisi fungsi untuk baseline models, cascade RF, hyperparameter tuning, dan model saving
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, roc_auc_score, ConfusionMatrixDisplay
)
from sklearn.model_selection import GridSearchCV
import matplotlib.pyplot as plt
import joblib
import os


def train_baseline_models(X_train, X_test, y_train, y_test):
    """
    Latih dan bandingkan baseline models

    Args:
        X_train, X_test: training dan test features
        y_train, y_test: training dan test target

    Returns:
        Dictionary berisi hasil evaluasi
    """
    print("\n" + "=" * 60)
    print("BASELINE MODELS")
    print("=" * 60)

    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }

    results = {}

    for name, model in models.items():
        print(f"\n🔹 Training {name}...")

        # Train model
        model.fit(X_train, y_train)

        # Prediksi
        y_pred = model.predict(X_test)

        # Evaluasi
        accuracy = accuracy_score(y_test, y_pred)
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'predictions': y_pred
        }

        print(f"  ✓ Accuracy: {accuracy:.4f}")
        print(f"\n  Classification Report:")
        print(classification_report(y_test, y_pred, target_names=['Normal', 'Failure']))

    # Tampilkan perbandingan
    print("\n" + "=" * 60)
    print("BASELINE MODELS COMPARISON")
    print("=" * 60)
    for name, result in results.items():
        print(f"{name:25s}: {result['accuracy']:.4f}")

    return results


def train_binary_model(X_train, X_test, y_train, y_test, use_tuning=False):
    """
    Latih model binary classification (Normal vs Failure)

    Args:
        X_train, X_test: training dan test features
        y_train, y_test: training dan test target
        use_tuning: apakah menggunakan hyperparameter tuning

    Returns:
        model: trained model
        metrics: dictionary berisi metrik evaluasi
    """
    print("\n" + "=" * 60)
    print("MODEL 1: BINARY CLASSIFICATION (Normal vs Failure)")
    print("=" * 60)

    if use_tuning:
        print("\n🔧 Hyperparameter Tuning dengan GridSearchCV...")

        # Parameter grid
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }

        # GridSearchCV
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train, y_train)

        model = grid_search.best_estimator_
        print(f"\n  ✓ Best parameters: {grid_search.best_params_}")
        print(f"  ✓ Best F1 score (CV): {grid_search.best_score_:.4f}")

    else:
        print("\n🌲 Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)
        print("  ✓ Model trained")

    # Prediksi
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    # Evaluasi
    print("\n📊 EVALUASI MODEL BINARY:")
    print("=" * 60)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)

    print(f"\n  Accuracy:  {accuracy:.4f}")
    print(f"  F1 Score:  {f1:.4f}")
    print(f"  ROC-AUC:   {roc_auc:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Normal', 'Failure']))

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(cm)

    # Visualisasi Confusion Matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Normal', 'Failure'])
    disp.plot(ax=ax, cmap='Blues', values_format='d')
    plt.title('Confusion Matrix - Binary Classification', fontsize=14, fontweight='bold')
    plt.tight_layout()

    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/confusion_matrix_binary.png', dpi=300, bbox_inches='tight')
    print("\n  ✓ Confusion matrix disimpan ke: assets/confusion_matrix_binary.png")
    plt.close()

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\n  Feature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"    {row['feature']:30s}: {row['importance']:.4f}")

    # Simpan metrics
    metrics = {
        'accuracy': accuracy,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }

    return model, metrics


def train_multiclass_model(X_train_multi, y_train_multi, X_test_multi, y_test_multi, use_tuning=False):
    """
    Latih model multiclass classification (Failure Types)

    Args:
        X_train_multi, X_test_multi: training dan test features (hanya failure cases)
        y_train_multi, y_test_multi: training dan test target (failure types)
        use_tuning: apakah menggunakan hyperparameter tuning

    Returns:
        model: trained model
        metrics: dictionary berisi metrik evaluasi
    """
    print("\n" + "=" * 60)
    print("MODEL 2: MULTICLASS CLASSIFICATION (Failure Types)")
    print("=" * 60)

    failure_types = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']

    if use_tuning:
        print("\n🔧 Hyperparameter Tuning dengan GridSearchCV...")

        # Parameter grid
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf': [1, 2]
        }

        # GridSearchCV
        rf = RandomForestClassifier(random_state=42)
        grid_search = GridSearchCV(
            rf, param_grid, cv=3, scoring='f1_macro', n_jobs=-1, verbose=1
        )
        grid_search.fit(X_train_multi, y_train_multi)

        model = grid_search.best_estimator_
        print(f"\n  ✓ Best parameters: {grid_search.best_params_}")
        print(f"  ✓ Best F1 Macro score (CV): {grid_search.best_score_:.4f}")

    else:
        print("\n🌲 Training Random Forest...")
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_multi, y_train_multi)
        print("  ✓ Model trained")

    # Prediksi
    y_pred_multi = model.predict(X_test_multi)

    # Evaluasi
    print("\n📊 EVALUASI MODEL MULTICLASS:")
    print("=" * 60)

    accuracy = accuracy_score(y_test_multi, y_pred_multi)
    f1_macro = f1_score(y_test_multi, y_pred_multi, average='macro')

    print(f"\n  Accuracy:   {accuracy:.4f}")
    print(f"  F1 Macro:   {f1_macro:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test_multi, y_pred_multi, target_names=failure_types))

    # Confusion Matrix
    cm = confusion_matrix(y_test_multi, y_pred_multi)
    print(f"\n  Confusion Matrix:")
    print(cm)

    # Visualisasi Confusion Matrix
    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=failure_types)
    disp.plot(ax=ax, cmap='Oranges', values_format='d')
    plt.title('Confusion Matrix - Multiclass Classification', fontsize=14, fontweight='bold')
    plt.tight_layout()

    os.makedirs('assets', exist_ok=True)
    plt.savefig('assets/confusion_matrix_multiclass.png', dpi=300, bbox_inches='tight')
    print("\n  ✓ Confusion matrix disimpan ke: assets/confusion_matrix_multiclass.png")
    plt.close()

    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X_train_multi.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print(f"\n  Feature Importance:")
    for idx, row in feature_importance.iterrows():
        print(f"    {row['feature']:30s}: {row['importance']:.4f}")

    # Simpan metrics
    metrics = {
        'accuracy': accuracy,
        'f1_macro': f1_macro,
        'confusion_matrix': cm,
        'feature_importance': feature_importance
    }

    return model, metrics


def save_models(model_binary, model_multiclass, scaler, label_encoder, save_dir='models'):
    """
    Simpan semua model dan preprocessor ke disk

    Args:
        model_binary: trained binary classification model
        model_multiclass: trained multiclass classification model
        scaler: StandardScaler object
        label_encoder: LabelEncoder object
        save_dir: direktori untuk menyimpan model
    """
    print("\n" + "=" * 60)
    print("SAVING MODELS")
    print("=" * 60)

    # Buat direktori jika belum ada
    os.makedirs(save_dir, exist_ok=True)

    # Simpan model binary
    binary_path = os.path.join(save_dir, 'model_binary.pkl')
    joblib.dump(model_binary, binary_path)
    print(f"\n  ✓ Binary model disimpan ke: {binary_path}")

    # Simpan model multiclass
    multiclass_path = os.path.join(save_dir, 'model_multiclass.pkl')
    joblib.dump(model_multiclass, multiclass_path)
    print(f"  ✓ Multiclass model disimpan ke: {multiclass_path}")

    # Simpan scaler
    scaler_path = os.path.join(save_dir, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"  ✓ Scaler disimpan ke: {scaler_path}")

    # Simpan label encoder
    encoder_path = os.path.join(save_dir, 'label_encoder.pkl')
    joblib.dump(label_encoder, encoder_path)
    print(f"  ✓ Label encoder disimpan ke: {encoder_path}")

    print("\n✅ Semua model berhasil disimpan!")


def load_models(save_dir='models'):
    """
    Load semua model dan preprocessor dari disk

    Args:
        save_dir: direktori tempat model disimpan

    Returns:
        model_binary, model_multiclass, scaler, label_encoder
    """
    print("\n" + "=" * 60)
    print("LOADING MODELS")
    print("=" * 60)

    # Load model binary
    binary_path = os.path.join(save_dir, 'model_binary.pkl')
    model_binary = joblib.load(binary_path)
    print(f"\n  ✓ Binary model loaded dari: {binary_path}")

    # Load model multiclass
    multiclass_path = os.path.join(save_dir, 'model_multiclass.pkl')
    model_multiclass = joblib.load(multiclass_path)
    print(f"  ✓ Multiclass model loaded dari: {multiclass_path}")

    # Load scaler
    scaler_path = os.path.join(save_dir, 'scaler.pkl')
    scaler = joblib.load(scaler_path)
    print(f"  ✓ Scaler loaded dari: {scaler_path}")

    # Load label encoder
    encoder_path = os.path.join(save_dir, 'label_encoder.pkl')
    label_encoder = joblib.load(encoder_path)
    print(f"  ✓ Label encoder loaded dari: {encoder_path}")

    print("\n✅ Semua model berhasil di-load!")

    return model_binary, model_multiclass, scaler, label_encoder


def predict_cascade(input_data, model_binary, model_multiclass, scaler, label_encoder):
    """
    Prediksi menggunakan cascade model

    Args:
        input_data: dictionary berisi data input
        model_binary: trained binary model
        model_multiclass: trained multiclass model
        scaler: StandardScaler object
        label_encoder: LabelEncoder object

    Returns:
        prediction: dictionary berisi hasil prediksi
    """
    # Contoh input_data:
    # {
    #     'Type': 'M',
    #     'Air temperature [K]': 298.1,
    #     'Process temperature [K]': 308.6,
    #     'Rotational speed [rpm]': 1551,
    #     'Torque [Nm]': 42.8,
    #     'Tool wear [min]': 0
    # }

    # Encode Type
    input_data['Type'] = label_encoder.transform([input_data['Type']])[0]

    # Buat DataFrame
    feature_cols = ['Type', 'Air temperature [K]', 'Process temperature [K]',
                    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    input_df = pd.DataFrame([input_data], columns=feature_cols)

    # Scale
    input_scaled = scaler.transform(input_df)

    # Prediksi binary
    binary_pred = model_binary.predict(input_scaled)[0]
    binary_proba = model_binary.predict_proba(input_scaled)[0]

    result = {
        'is_failure': bool(binary_pred),
        'failure_probability': float(binary_proba[1]),
        'failure_type': None,
        'failure_type_probabilities': None
    }

    # Jika prediksi failure, lanjut ke multiclass
    if binary_pred == 1:
        multiclass_pred = model_multiclass.predict(input_scaled)[0]
        multiclass_proba = model_multiclass.predict_proba(input_scaled)[0]

        failure_types = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
        result['failure_type'] = failure_types[multiclass_pred]
        result['failure_type_probabilities'] = {
            ft: float(prob) for ft, prob in zip(failure_types, multiclass_proba)
        }

    return result
