"""
Data Preprocessing Module untuk FaultSense
Berisi fungsi untuk loading, EDA, cleaning, encoding, scaling, dan SMOTE
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import os


def load_data(filepath):
    """
    Load dataset dari file CSV

    Args:
        filepath: path ke file CSV

    Returns:
        DataFrame pandas
    """
    print("=" * 60)
    print("LOADING DATA")
    print("=" * 60)

    df = pd.read_csv(filepath)

    print(f"\n✓ Data berhasil dimuat dari: {filepath}")
    print(f"✓ Shape data: {df.shape}")
    print(f"✓ Jumlah baris: {df.shape[0]}")
    print(f"✓ Jumlah kolom: {df.shape[1]}")

    print("\n📋 Nama kolom:")
    for i, col in enumerate(df.columns, 1):
        print(f"  {i}. {col}")

    print("\n🔍 Missing values:")
    missing = df.isnull().sum()
    if missing.sum() == 0:
        print("  ✓ Tidak ada missing values")
    else:
        print(missing[missing > 0])

    print("\n📊 Info dataset:")
    print(df.info())

    return df


def exploratory_data_analysis(df, save_plots=True):
    """
    Melakukan EDA dengan visualisasi

    Args:
        df: DataFrame pandas
        save_plots: apakah menyimpan plot ke folder assets
    """
    print("\n" + "=" * 60)
    print("EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)

    # Statistik deskriptif
    print("\n📈 Statistik Deskriptif:")
    print(df.describe())

    # Analisis target - Machine failure
    print("\n🎯 Distribusi Target (Machine failure):")
    failure_counts = df['Machine failure'].value_counts()
    print(failure_counts)
    print(f"\nPersentase:")
    print(df['Machine failure'].value_counts(normalize=True) * 100)

    # Analisis failure types
    print("\n🔧 Distribusi Failure Types:")
    failure_types = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    for ft in failure_types:
        count = df[ft].sum()
        print(f"  {ft}: {count} ({count/len(df)*100:.2f}%)")

    # Visualisasi
    if save_plots:
        # Create figure dengan multiple subplots
        fig = plt.figure(figsize=(20, 12))

        # 1. Distribusi Machine Failure
        plt.subplot(3, 3, 1)
        df['Machine failure'].value_counts().plot(kind='bar', color=['green', 'red'])
        plt.title('Distribusi Machine Failure', fontsize=12, fontweight='bold')
        plt.xlabel('Status')
        plt.ylabel('Count')
        plt.xticks([0, 1], ['Normal (0)', 'Failure (1)'], rotation=0)

        # 2. Distribusi Failure Types
        plt.subplot(3, 3, 2)
        failure_counts = [df[ft].sum() for ft in failure_types]
        plt.bar(failure_types, failure_counts, color='coral')
        plt.title('Distribusi Failure Types', fontsize=12, fontweight='bold')
        plt.xlabel('Failure Type')
        plt.ylabel('Count')
        plt.xticks(rotation=45)

        # 3. Distribusi Type (L, M, H)
        plt.subplot(3, 3, 3)
        df['Type'].value_counts().plot(kind='bar', color='skyblue')
        plt.title('Distribusi Product Type', fontsize=12, fontweight='bold')
        plt.xlabel('Type')
        plt.ylabel('Count')
        plt.xticks(rotation=0)

        # 4. Air Temperature Distribution
        plt.subplot(3, 3, 4)
        plt.hist(df['Air temperature [K]'], bins=30, color='lightblue', edgecolor='black')
        plt.title('Distribusi Air Temperature', fontsize=12, fontweight='bold')
        plt.xlabel('Temperature (K)')
        plt.ylabel('Frequency')

        # 5. Process Temperature Distribution
        plt.subplot(3, 3, 5)
        plt.hist(df['Process temperature [K]'], bins=30, color='lightcoral', edgecolor='black')
        plt.title('Distribusi Process Temperature', fontsize=12, fontweight='bold')
        plt.xlabel('Temperature (K)')
        plt.ylabel('Frequency')

        # 6. Rotational Speed Distribution
        plt.subplot(3, 3, 6)
        plt.hist(df['Rotational speed [rpm]'], bins=30, color='lightgreen', edgecolor='black')
        plt.title('Distribusi Rotational Speed', fontsize=12, fontweight='bold')
        plt.xlabel('Speed (rpm)')
        plt.ylabel('Frequency')

        # 7. Torque Distribution
        plt.subplot(3, 3, 7)
        plt.hist(df['Torque [Nm]'], bins=30, color='gold', edgecolor='black')
        plt.title('Distribusi Torque', fontsize=12, fontweight='bold')
        plt.xlabel('Torque (Nm)')
        plt.ylabel('Frequency')

        # 8. Tool Wear Distribution
        plt.subplot(3, 3, 8)
        plt.hist(df['Tool wear [min]'], bins=30, color='plum', edgecolor='black')
        plt.title('Distribusi Tool Wear', fontsize=12, fontweight='bold')
        plt.xlabel('Tool Wear (min)')
        plt.ylabel('Frequency')

        # 9. Correlation dengan Machine Failure
        plt.subplot(3, 3, 9)
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        correlations = df[numeric_cols].corrwith(df['Machine failure']).sort_values(ascending=False)
        correlations.plot(kind='barh', color='teal')
        plt.title('Korelasi dengan Machine Failure', fontsize=12, fontweight='bold')
        plt.xlabel('Correlation')

        plt.tight_layout()

        # Simpan plot
        os.makedirs('assets', exist_ok=True)
        plt.savefig('assets/eda_overview.png', dpi=300, bbox_inches='tight')
        print("\n✓ Plot EDA disimpan ke: assets/eda_overview.png")
        plt.close()

        # Heatmap korelasi (plot terpisah)
        plt.figure(figsize=(12, 10))
        numeric_df = df.select_dtypes(include=[np.number])
        correlation_matrix = numeric_df.corr()
        sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm',
                    center=0, square=True, linewidths=1)
        plt.title('Heatmap Korelasi Antar Fitur', fontsize=14, fontweight='bold')
        plt.tight_layout()
        plt.savefig('assets/correlation_heatmap.png', dpi=300, bbox_inches='tight')
        print("✓ Heatmap korelasi disimpan ke: assets/correlation_heatmap.png")
        plt.close()

    # Insight
    print("\n💡 INSIGHT:")
    print("  1. Dataset sangat imbalanced - failure cases sangat sedikit")
    print("  2. Perlu menggunakan SMOTE untuk mengatasi imbalance")
    print("  3. Beberapa fitur memiliki korelasi dengan machine failure")
    print("  4. Tool wear, torque, dan rotational speed adalah fitur penting")


def preprocess_data(df):
    """
    Preprocessing data: hapus kolom tidak penting, encoding, normalisasi

    Args:
        df: DataFrame pandas

    Returns:
        df_processed: DataFrame yang sudah diproses
        scaler: StandardScaler object
        label_encoder: LabelEncoder object (jika ada)
    """
    print("\n" + "=" * 60)
    print("DATA PREPROCESSING")
    print("=" * 60)

    # Copy dataframe
    df_processed = df.copy()

    # 1. Hapus kolom yang tidak penting
    print("\n🗑️  Menghapus kolom tidak penting...")
    columns_to_drop = ['UDI', 'Product ID']
    df_processed = df_processed.drop(columns=columns_to_drop)
    print(f"  ✓ Kolom dihapus: {columns_to_drop}")

    # 2. Encoding kolom kategorikal (Type: L, M, H)
    print("\n🔤 Encoding kolom kategorikal...")
    label_encoder = LabelEncoder()
    df_processed['Type'] = label_encoder.fit_transform(df_processed['Type'])
    print(f"  ✓ Kolom 'Type' di-encode: {dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))}")

    # 3. Pisahkan fitur dan target
    print("\n✂️  Memisahkan fitur dan target...")

    # Fitur untuk model
    feature_cols = ['Type', 'Air temperature [K]', 'Process temperature [K]',
                    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']

    X = df_processed[feature_cols]
    print(f"  ✓ Fitur (X): {X.shape}")
    print(f"    Kolom: {list(X.columns)}")

    # 4. Normalisasi fitur
    print("\n📏 Normalisasi fitur menggunakan StandardScaler...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
    print("  ✓ Fitur berhasil dinormalisasi")

    # Tambahkan target kembali ke dataframe
    df_processed_scaled = X_scaled.copy()
    df_processed_scaled['Machine failure'] = df_processed['Machine failure'].values
    df_processed_scaled['TWF'] = df_processed['TWF'].values
    df_processed_scaled['HDF'] = df_processed['HDF'].values
    df_processed_scaled['PWF'] = df_processed['PWF'].values
    df_processed_scaled['OSF'] = df_processed['OSF'].values
    df_processed_scaled['RNF'] = df_processed['RNF'].values

    print(f"\n✓ Preprocessing selesai. Shape akhir: {df_processed_scaled.shape}")

    return df_processed_scaled, scaler, label_encoder


def split_data(df, test_size=0.2, random_state=42):
    """
    Split data menjadi train dan test set

    Args:
        df: DataFrame yang sudah diproses
        test_size: proporsi test set
        random_state: random seed

    Returns:
        X_train, X_test, y_train, y_test
    """
    print("\n" + "=" * 60)
    print("TRAIN-TEST SPLIT")
    print("=" * 60)

    # Fitur
    feature_cols = ['Type', 'Air temperature [K]', 'Process temperature [K]',
                    'Rotational speed [rpm]', 'Torque [Nm]', 'Tool wear [min]']
    X = df[feature_cols]
    y = df['Machine failure']

    # Split dengan stratified
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"\n✓ Data split dengan rasio {int((1-test_size)*100)}:{int(test_size*100)}")
    print(f"  Training set: {X_train.shape[0]} samples")
    print(f"  Test set: {X_test.shape[0]} samples")
    print(f"\n  Distribusi target di training set:")
    print(f"    Normal (0): {(y_train == 0).sum()} ({(y_train == 0).sum()/len(y_train)*100:.2f}%)")
    print(f"    Failure (1): {(y_train == 1).sum()} ({(y_train == 1).sum()/len(y_train)*100:.2f}%)")

    return X_train, X_test, y_train, y_test


def apply_smote(X_train, y_train, random_state=42):
    """
    Terapkan SMOTE untuk mengatasi imbalanced data

    Args:
        X_train: training features
        y_train: training target
        random_state: random seed

    Returns:
        X_train_resampled, y_train_resampled
    """
    print("\n" + "=" * 60)
    print("APPLYING SMOTE")
    print("=" * 60)

    print(f"\n📊 Distribusi sebelum SMOTE:")
    print(f"  Normal (0): {(y_train == 0).sum()}")
    print(f"  Failure (1): {(y_train == 1).sum()}")

    # Terapkan SMOTE
    smote = SMOTE(random_state=random_state)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train, y_train)

    print(f"\n📊 Distribusi setelah SMOTE:")
    print(f"  Normal (0): {(y_train_resampled == 0).sum()}")
    print(f"  Failure (1): {(y_train_resampled == 1).sum()}")
    print(f"\n✓ SMOTE berhasil diterapkan")
    print(f"  Shape sebelum: {X_train.shape}")
    print(f"  Shape setelah: {X_train_resampled.shape}")

    return X_train_resampled, y_train_resampled


def prepare_multiclass_data(df, X_train, y_train):
    """
    Siapkan data untuk multiclass classification (hanya failure cases)

    Args:
        df: DataFrame original yang sudah diproses
        X_train: training features dari binary classification
        y_train: training target dari binary classification

    Returns:
        X_train_multi, y_train_multi
    """
    print("\n" + "=" * 60)
    print("PREPARING MULTICLASS DATA")
    print("=" * 60)

    # Ambil hanya data failure dari training set
    failure_indices = y_train[y_train == 1].index

    # Ambil fitur untuk failure cases
    X_train_multi = X_train.loc[failure_indices]

    # Buat label multiclass dari failure types
    failure_types = ['TWF', 'HDF', 'PWF', 'OSF', 'RNF']
    y_train_multi = []

    for idx in failure_indices:
        for i, ft in enumerate(failure_types):
            if df.loc[idx, ft] == 1:
                y_train_multi.append(i)
                break

    y_train_multi = pd.Series(y_train_multi, index=failure_indices)

    print(f"\n✓ Data multiclass disiapkan")
    print(f"  Jumlah failure cases: {len(X_train_multi)}")
    print(f"\n  Distribusi failure types:")
    for i, ft in enumerate(failure_types):
        count = (y_train_multi == i).sum()
        print(f"    {ft} ({i}): {count} ({count/len(y_train_multi)*100:.2f}%)")

    return X_train_multi, y_train_multi
