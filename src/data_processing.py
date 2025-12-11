"""
Data preprocessing and EDA utilities.
- load_data
- clean_data
- scale_features
- train_test_split
- basic EDA plotting
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
import re
from difflib import get_close_matches


def load_data(path):
    df = pd.read_csv(path)
    return df


def clean_data(df):
    # Make a copy and normalize column names so uploads with minor differences still work
    df = df.copy()
    # normalize function: strip, lower, replace spaces/dashes with underscore, remove non-alnum/_
    def normalize(col):
        col = str(col).strip().lower()
        col = re.sub(r"[\s\-]+", "_", col)
        col = re.sub(r"[^a-z0-9_]+", "", col)
        return col

    orig_cols = list(df.columns)
    norm_map = {c: normalize(c) for c in orig_cols}
    df = df.rename(columns=norm_map)

    # required canonical columns
    required = ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']
    # try to map required names if they're not present via fuzzy matching
    present = set(df.columns)
    missing = [c for c in required if c not in present]
    if missing:
        # attempt fuzzy match from existing columns
        for req in missing[:]:
            candidates = get_close_matches(req, list(present), n=1, cutoff=0.7)
            if candidates:
                # rename candidate to requested canonical name
                cand = candidates[0]
                df = df.rename(columns={cand: req})
                present.add(req)
                missing.remove(req)

    # after attempts, if still missing, raise informative error
    if any(c not in df.columns for c in required):
        missing = [c for c in required if c not in df.columns]
        raise KeyError(f"Missing required columns in uploaded data: {missing}. Available columns: {list(df.columns)}")

    # Ensure numeric types and drop rows with NaNs in required cols
    for c in required:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df = df.dropna(subset=required).reset_index(drop=True)
    return df


def scale_features(df, feature_cols):
    scaler = StandardScaler()
    X = df[feature_cols].values
    Xs = scaler.fit_transform(X)
    return Xs, scaler


def split_data(df, feature_cols, test_size=0.2, random_state=42):
    X = df[feature_cols].values
    y = (df['label'] == 'Ransomware').astype(int).values
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    return X_train, X_test, y_train, y_test


def plot_entropy_pattern(df, output_path=None):
    plt.figure(figsize=(10, 4))
    sns.kdeplot(data=df, x='avg_file_entropy', hue='label', fill=True)
    plt.title('File Entropy Distribution by Label')
    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()


def plot_feature_distributions(df, output_path=None):
    cols = ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']
    plt.figure(figsize=(14, 8))
    for i, c in enumerate(cols, 1):
        plt.subplot(2, 3, i)
        sns.boxplot(x='label', y=c, data=df)
        plt.title(c)
    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, bbox_inches='tight')
    else:
        plt.show()
    plt.close()
