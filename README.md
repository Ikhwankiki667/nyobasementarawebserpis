# FaultSense: Predictive Maintenance System

Sistem prediksi maintenance menggunakan **Cascade Random Forest** untuk mendeteksi kegagalan mesin dan mengklasifikasikan tipe kegagalan.

## 📁 Struktur Proyek

```
KELOMPOK PALING FINAL INI MAH/
├── data/
│   └── ai4i2020.csv          # Dataset AI4I 2020
├── src/
│   ├── data_preprocessing.py  # Modul preprocessing data
│   └── train_model.py         # Modul training model
├── models/                    # Model hasil training
│   ├── model_binary.pkl
│   ├── model_multiclass.pkl
│   ├── scaler.pkl
│   └── label_encoder.pkl
├── assets/                    # Visualisasi hasil
│   ├── eda_overview.png
│   ├── correlation_heatmap.png
│   ├── confusion_matrix_binary.png
│   └── confusion_matrix_multiclass.png
├── main.py                    # Script utama
└── requirements.txt           # Dependencies
```

## Cara jalanin inimah euy

### 1. Install Dependenciesnya dulu

```bash
pip install -r requirements.txt
```

### 2. habistuh jalankan Pipelinenya

```bash
python main.py
```

Pipeline akan menjalankan:
-Load dan eksplorasi data
-Preprocessing (encoding, scaling, SMOTE)
-Training baseline models
-Training cascade model (binary + multiclass)
-Evaluasi dan visualisasi
-Simpan model ke folder `models/`

## Cascade Model

### Model 1: Binary Classification
- **Input**: Fitur mesin (temperature, speed, torque, dll)
- **Output**: Normal (0) atau Failure (1)
- **Algoritma**: Random Forest
- **Metrik**: Accuracy, F1 Score, ROC-AUC

### Model 2: Multiclass Classification
- **Input**: Hanya data dengan kondisi failure
- **Output**: Tipe kegagalan (TWF, HDF, PWF, OSF, RNF)
- **Algoritma**: Random Forest
- **Metrik**: F1 Macro, Classification Report

## Fitur?

- **Type**: Tipe produk (L, M, H)
- **Air temperature [K]**: Suhu udara
- **Process temperature [K]**: Suhu proses
- **Rotational speed [rpm]**: Kecepatan rotasi
- **Torque [Nm]**: Torsi
- **Tool wear [min]**: Keausan alat

## Untuk Hyperparameter Tuningnya

Untuk mengaktifkan hyperparameter tuning, ubah parameter `use_tuning=True` di `main.py`:

```python
model_binary, metrics_binary = train_binary_model(
    X_train_smote, X_test, y_train_smote, y_test,
    use_tuning=True  # Aktifkan tuning
)
```

## Contoh Penggunaan Modelnya

```python
from train_model import load_models, predict_cascade

# Load model
model_binary, model_multiclass, scaler, label_encoder = load_models('models')

# Input data
sample_input = {
    'Type': 'M',
    'Air temperature [K]': 300.0,
    'Process temperature [K]': 310.0,
    'Rotational speed [rpm]': 1500,
    'Torque [Nm]': 40.0,
    'Tool wear [min]': 100
}

# Prediksi
prediction = predict_cascade(sample_input, model_binary, model_multiclass, scaler, label_encoder)

print(f"Is Failure: {prediction['is_failure']}")
print(f"Failure Type: {prediction['failure_type']}")
```

## Dependencies yang diperlukan

- pandas
- numpy
- scikit-learn
- imbalanced-learn
- matplotlib
- seaborn
- joblib

## Target Labels

### Binary Classification
- 0: Normal
- 1: Failure

### Multiclass Classification (Failure Types)
- 0: TWF (Tool Wear Failure)
- 1: HDF (Heat Dissipation Failure)
- 2: PWF (Power Failure)
- 3: OSF (Overstrain Failure)
- 4: RNF (Random Failure)

## Datasetnya ada di folder /data

Dataset yang digunakan: **AI4I 2020 Predictive Maintenance Dataset**

---

**Dibuat untuk proyek Teknologi Web Service & MLOPS & Data Mining**
