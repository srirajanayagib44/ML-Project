"""
Threshold tuning for anomaly detectors (IsolationForest and Autoencoder).
Searches thresholds on a validation split to maximize F1-score and saves results.

Usage:
python src/threshold_tuning.py --data data/synthetic_ransomware_improved.csv
"""
import argparse
import joblib
import json
import os
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, f1_score, auc, precision_score, recall_score
from sklearn.model_selection import train_test_split

FEATURE_COLS = ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']


def load_models():
    models = {}
    if os.path.exists('models/scaler.joblib'):
        models['scaler'] = joblib.load('models/scaler.joblib')
    if os.path.exists('models/isolation_forest.joblib'):
        models['iso'] = joblib.load('models/isolation_forest.joblib')
    if os.path.exists('models/autoencoder.h5'):
        from tensorflow.keras.models import load_model as keras_load
        # Load without compiling to avoid deserialization issues for legacy HDF5
        models['ae'] = keras_load('models/autoencoder.h5', compile=False)
    return models


def tune_thresholds(df, models, test_size=0.2, random_state=42, out_dir='outputs'):
    os.makedirs(out_dir, exist_ok=True)
    X = df[FEATURE_COLS].values
    y = (df['label'] == 'Ransomware').astype(int).values
    scaler = models.get('scaler')
    if scaler is not None:
        Xs = scaler.transform(X)
    else:
        Xs = X

    X_tr, X_val, y_tr, y_val = train_test_split(Xs, y, test_size=test_size, stratify=y, random_state=random_state)

    results = {}

    # IsolationForest scores
    if 'iso' in models:
        iso = models['iso']
        scores = -iso.decision_function(X_val)
        precisions, recalls, thresh = precision_recall_curve(y_val, scores)
        f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
        best_idx = np.argmax(f1s)
        best_thresh = thresh[best_idx] if best_idx < len(thresh) else thresh[-1]
        best_f1 = f1s[best_idx]
        pr_auc = auc(recalls, precisions)
        results['isolation'] = {'best_threshold': float(best_thresh), 'best_f1': float(best_f1), 'pr_auc': float(pr_auc)}
        # save PR curve to CSV for plotting
        pd.DataFrame({'precision': precisions, 'recall': recalls}).to_csv(os.path.join(out_dir, 'pr_iso.csv'), index=False)

    # Autoencoder reconstruction error
    if 'ae' in models:
        ae = models['ae']
        recon = ae.predict(X_val)
        mse = np.mean(np.square(X_val - recon), axis=1)
        precisions, recalls, thresh = precision_recall_curve(y_val, mse)
        f1s = 2 * (precisions * recalls) / (precisions + recalls + 1e-12)
        best_idx = np.argmax(f1s)
        best_thresh = thresh[best_idx] if best_idx < len(thresh) else thresh[-1]
        best_f1 = f1s[best_idx]
        pr_auc = auc(recalls, precisions)
        results['autoencoder'] = {'best_threshold': float(best_thresh), 'best_f1': float(best_f1), 'pr_auc': float(pr_auc)}
        pd.DataFrame({'precision': precisions, 'recall': recalls}).to_csv(os.path.join(out_dir, 'pr_ae.csv'), index=False)

    # Save thresholds
    with open('models/thresholds.json', 'w') as f:
        json.dump(results, f, indent=2)

    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=str, default='data/synthetic_ransomware_improved.csv')
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    models = load_models()
    res = tune_thresholds(df, models)
    print('Tuning results:')
    print(res)
    print('Saved thresholds to models/thresholds.json and PR CSVs to outputs/')
