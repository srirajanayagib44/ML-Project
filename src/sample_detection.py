"""
Sample detection helper.
Loads saved models and scaler from `models/` and runs detection on a few sample rows
or a provided CSV path. Prints results to console and saves a small output CSV.

Usage:
python src/sample_detection.py --csv data/synthetic_ransomware.csv --n 5
or
python src/sample_detection.py --single "0.1,0,4.3,40,4,0"
"""
import argparse
import pandas as pd
import numpy as np
import os
import joblib
import json

FEATURE_COLS = ['file_renames_per_min', 'encrypted_files', 'avg_file_entropy', 'read_write_freq', 'process_exec_rate', 'cpu_spike_events']


def load_models():
    models = {}
    if os.path.exists('models/scaler.joblib'):
        models['scaler'] = joblib.load('models/scaler.joblib')
    else:
        models['scaler'] = None
    if os.path.exists('models/random_forest.pkl'):
        models['rf'] = joblib.load('models/random_forest.pkl')
    if os.path.exists('models/isolation_forest.joblib'):
        models['iso'] = joblib.load('models/isolation_forest.joblib')
    if os.path.exists('models/autoencoder.h5'):
        from tensorflow.keras.models import load_model as keras_load
        # load without compile to avoid legacy HDF5 deserialization issues
        models['ae'] = keras_load('models/autoencoder.h5', compile=False)
    # load tuned thresholds if available
    if os.path.exists('models/thresholds.json'):
        try:
            with open('models/thresholds.json', 'r') as f:
                models['thresholds'] = json.load(f)
        except Exception:
            models['thresholds'] = None
    else:
        models['thresholds'] = None
    return models


def predict_row(models, row):
    # row: array-like of length 6
    x = np.array(row, dtype=float).reshape(1, -1)
    scaler = models.get('scaler')
    if scaler is not None:
        xs = scaler.transform(x)
    else:
        xs = x
    out = {}
    if 'rf' in models:
        out['rf_pred'] = int(models['rf'].predict(xs)[0])
        out['rf_score'] = float(models['rf'].predict_proba(xs)[:,1][0])
    if 'iso' in models:
        iso_scores = -models['iso'].decision_function(xs)
        out['iso_score'] = float(iso_scores[0])
        # classification using tuned threshold if available
        thresholds = models.get('thresholds')
        if thresholds and 'isolation' in thresholds:
            iso_thresh = float(thresholds['isolation']['best_threshold'])
        else:
            iso_thresh = 1.0
        out['iso_pred'] = int(out['iso_score'] >= iso_thresh)
    if 'ae' in models:
        recon = models['ae'].predict(xs)
        mse = np.mean(np.square(xs - recon), axis=1)[0]
        out['ae_recon_error'] = float(mse)
        thresholds = models.get('thresholds')
        if thresholds and 'autoencoder' in thresholds:
            ae_thresh = float(thresholds['autoencoder']['best_threshold'])
        else:
            ae_thresh = 0.5
        out['ae_pred'] = int(out['ae_recon_error'] >= ae_thresh)
    # final simple vote using available model predictions
    votes = 0
    if out.get('rf_pred', 0) == 1:
        votes += 1
    if out.get('iso_pred', 0) == 1:
        votes += 1
    if out.get('ae_pred', 0) == 1:
        votes += 1
    out['final_label'] = 'Ransomware' if votes >= 2 else 'Normal'
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, help='CSV to run detection on')
    parser.add_argument('--single', type=str, help='Single sample comma-separated values')
    parser.add_argument('--n', type=int, default=5)
    args = parser.parse_args()

    models = load_models()
    rows = []
    if args.single:
        vals = [float(x) for x in args.single.split(',')]
        rows = [vals]
    elif args.csv:
        df = pd.read_csv(args.csv)
        df = df.dropna()
        df = df.head(args.n)
        for _, r in df.iterrows():
            rows.append([r[c] for c in FEATURE_COLS])
    else:
        # fallback: take first n rows from sample data
        if os.path.exists('data/synthetic_ransomware.csv'):
            df = pd.read_csv('data/synthetic_ransomware.csv')
            df = df.head(args.n)
            for _, r in df.iterrows():
                rows.append([r[c] for c in FEATURE_COLS])
        else:
            print('No data available. Generate dataset first.')
            exit(1)

    results = []
    for row in rows:
        out = predict_row(models, row)
        print('Row:', row)
        print('->', out)
        results.append({'input': row, **out})

    # save small results
    out_df = pd.DataFrame(results)
    out_df.to_csv('outputs/sample_detection_results.csv', index=False)
    print('Saved outputs/sample_detection_results.csv')
